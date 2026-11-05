"""Agent conversation-cache replay. prepare is CPU-only; run is queue/operator-owned.

Measures engine tokens read, first nonempty SSE token, full request time (including
synchronous SAVE), and sampled server+engine RSS. Never contacts the live port.
A disk arm unsupported by the supplied engine geometry is explicitly NOT QUALIFIED.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from serve.frontend import ChatTemplate, openai_to_messages
from serve.session_persist import geometry_problem

TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a source file.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
CODE = "def apply_edit(tree, key, value):\n    old = tree.get(key)\n    tree[key] = value\n    return old\n"


def load_encoder(cfg):
    import strata_tokenizer as ST
    p = Path(cfg["tokenizer"])
    vocab = json.loads((p / "vocab.json").read_text())
    tokens = [None] * len(vocab)
    for token, i in vocab.items():
        tokens[i] = token
    tc = json.loads((p / "tokenizer.json").read_text()) if (p / "tokenizer.json").exists() else {}
    tok = ST.Tokenizer(tokens, (p / "merges.txt").read_text().split("\n"),
                       json.loads((p / "token_type.json").read_text()), tc.get("pre") or "qwen35", tc.get("special_ids"))
    tpl = p / "chat_template.jinja"
    template = ChatTemplate(tpl if tpl.exists() else ROOT / "serve/chat_template.jinja")
    def encode(req):
        messages, tools, kwargs = openai_to_messages(req)
        return tok.encode(template.render(messages, tools=tools, **kwargs), parse_special=True)
    return encode


def request(messages, model):
    return {"model": model, "messages": messages, "tools": TOOLS, "temperature": 0, "seed": 0,
            "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False},
            "stream": True, "stream_options": {"include_usage": True}}


def prepare(cfg, sizes, out, encode=None):
    encode = encode or load_encoder(cfg)
    model = cfg.get("model_name", "qwen3.8-abl-iq3_s")
    result = {"kind": "synthesized-agent-conversation", "sizes": sizes, "scenarios": []}
    for size in sizes:
        messages = [{"role": "system", "content": "Maintain this Python project. Explain edits briefly.\n" + CODE * 80},
                    {"role": "user", "content": "Read src/tree.py and fix its update semantics."}]
        frames, rows, previous = [], [], []
        def add(label, msg):
            nonlocal previous
            body = request(copy.deepcopy(msg), model)
            ids = encode(body)
            shared = 0
            for a, b in zip(previous, ids):
                if a != b:
                    break
                shared += 1
            rows.append({"label": label, "request": body, "prompt_tokens_offline": len(ids),
                         "common_prefix_previous": shared})
            previous = ids
        # Many short agent turns, not one cold read: more turn checkpoints than the six-slot budget.
        first = max(4096, len(encode(request(messages, model))) + 128)
        targets = list(range(first, size, 2048)) + [size]
        for turn, target in enumerate(targets):
            if turn:
                cid = f"read_{turn}"
                messages.extend([{"role": "assistant", "content": "", "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/tree.py"}'}}]},
                    {"role": "tool", "tool_call_id": cid, "content": CODE * 3},
                    {"role": "user", "content": f"Turn {turn}: review the preceding source and propose one edit.\n"}])
            base = messages[-1]["content"]
            need = max(0, target - len(encode(request(messages, model))))
            messages[-1]["content"] = base + " x" * need
            # Tokenizer boundary merges can move the count by a few; adjust using the actual template/tokenizer.
            for _ in range(4):
                got = len(encode(request(messages, model)))
                if abs(got - target) <= 1:
                    break
                need = max(0, need + target - got)
                messages[-1]["content"] = base + " x" * need
            frames.append(copy.deepcopy(messages))
            add(f"grow-{turn:02d}", messages)
        parent = copy.deepcopy(messages)
        for fraction in (0.75, 0.5, 0.25):
            frame = copy.deepcopy(frames[max(0, int((len(frames) - 1) * fraction))])
            frame[-1]["content"] += "\nBackward edit: use a new implementation, not the old patch."
            add(f"branch-{fraction}", frame)
            add(f"return-parent-{fraction}", parent)
        compact = copy.deepcopy(frames[max(0, len(frames) // 4)])
        compact.append({"role": "user", "content": "Summarize the work in the preceding turns for compaction."})
        add("compaction", compact)
        add("return-parent-compaction", parent)
        # Four parked slots in the live default: six distinct roots force a real RAM L1 eviction.
        for i in range(6):
            side = [{"role": "system", "content": f"Unrelated repository {i}.\n" + CODE * 16},
                    {"role": "user", "content": f"Review project {i}.\n" + CODE * 32}]
            add(f"evict-{i}", side)
        continuation = parent + [{"role": "assistant", "content": "Reviewed the patch."},
                                 {"role": "user", "content": "Continue: show the next safe edit."}]
        add("after-ram-eviction", continuation)
        # The driver restarts its OWN isolated server immediately before this row.
        add("after-server-restart", continuation)
        result["scenarios"].append({"context": size, "rows": rows})
    out.write_text(json.dumps(result), encoding="utf-8")
    return result


class RssSampler:
    """Sample summed process-tree RSS (not PSS); owned processes only, every 100 ms."""
    def __init__(self):
        self.pid, self.peak, self.done = None, 0, threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while not self.done.wait(0.1):
            todo, seen, total = [self.pid] if self.pid else [], set(), 0
            while todo:
                pid = todo.pop()
                if pid in seen:
                    continue
                seen.add(pid)
                try:
                    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                        if line.startswith("VmRSS:"):
                            total += int(line.split()[1]) * 1024
                    todo.extend(map(int, Path(f"/proc/{pid}/task/{pid}/children").read_text().split()))
                except (OSError, ValueError):
                    pass
            self.peak = max(self.peak, total)

    def close(self):
        self.done.set(); self.thread.join()


def post(base, body):
    started, first, chunks, timings, usage = time.perf_counter(), None, [], None, None
    reasoning, calls = [], {}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                break
            part = json.loads(payload)
            if part.get("error"):
                raise RuntimeError(part["error"])
            if part.get("timings"):
                timings = part["timings"]
            if part.get("usage"):
                usage = part["usage"]
            for choice in part.get("choices", []):
                delta = choice.get("delta", {})
                if any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls")):
                    if first is None:
                        first = time.perf_counter() - started
                    # Keep all semantic output, not IDs/timestamps/stream segmentation.
                    if delta.get("content"):
                        chunks.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                    for call in delta.get("tool_calls") or []:
                        fn = call.get("function") or {}
                        kept = calls.setdefault(call.get("index", 0), {"name": "", "arguments": ""})
                        for k in ("name", "arguments"):
                            kept[k] += fn.get(k) or ""
    if timings is None:
        raise RuntimeError("no engine timings: refusing to infer tokens re-read from wall time")
    return {"ttft_s": first, "wall_s": time.perf_counter() - started, "tokens_read": timings["prompt_n"],
            "tokens_reused": timings["cache_n"], "timings": timings, "usage": usage, "text": "".join(chunks),
            "reasoning": "".join(reasoning), "tool_calls": [calls[k] for k in sorted(calls)]}


def disk_problem(cfg):
    return geometry_problem(cfg)


def arm_config(source, arm, directory):
    cfg = copy.deepcopy(source)
    args = cfg["args"]
    flags = {"--prompt-cache": 1, "--prompt-cache-every": 1, "--prompt-cache-recent": 1,
             "--prompt-cache-spread": 0, "--prompt-cache-uniform": 0}
    cleaned, i = [], 0
    while i < len(args):
        n = flags.get(args[i])
        if n is None:
            cleaned.append(args[i]); i += 1
        else:
            i += 1 + n
    cfg["args"] = cleaned + ["--prompt-cache", "6", "--prompt-cache-every", "16384"]
    cfg.setdefault("env", {}).pop("STRATA_CKPT_UNIFORM", None)
    cfg["env"].pop("STRATA_CKPT_RECENT", None)
    if arm == "spread":
        cfg["args"] += ["--prompt-cache-spread"]
    if arm in ("uniform", "disk"):
        cfg["args"] += ["--prompt-cache-uniform", "--prompt-cache-recent", "1"]
    if arm != "current":
        cfg["exe"] = str(ROOT / "build-hip/strata")
    cfg["host"], cfg["log"], cfg["port"] = "127.0.0.1", str(directory / "engine.log"), 8096
    cfg["session_autosave"] = arm == "disk"
    if arm == "disk":
        cfg["slot_save_path"] = str(directory / "sessions")
        cfg["session_persist_max_gb"] = 8
    else:
        cfg.pop("slot_save_path", None)
    return cfg


class Server:
    def __init__(self, cfg, directory, python, source, port, sampler):
        self.cfg, self.directory, self.python, self.source, self.port = cfg, directory, python, source, port
        self.sampler, self.proc, self.logs = sampler, None, []
        self.base = f"http://127.0.0.1:{port}"
        self.path = directory / "cfg.json"
        self.path.write_text(json.dumps(cfg, indent=2))

    def start(self):
        # Binding here detects accidental overlap without talking to any other server.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", self.port))
        log = open(self.directory / f"server-{len(self.logs)}.out", "wb")
        self.logs.append(log)
        self.proc = subprocess.Popen([self.python, str(self.source / "serve/server.py"), "--engine", "strata",
                                      "--config", str(self.path), "--host", "127.0.0.1", "--port", str(self.port)],
                                     cwd=str(self.source), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.sampler.pid = self.proc.pid
        until = time.monotonic() + 1800
        waiter = threading.Event()
        while time.monotonic() < until:
            if self.proc.poll() is not None:
                raise RuntimeError(f"isolated server exited {self.proc.returncode}; see {log.name}")
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                pass
            waiter.wait(0.5)
        raise TimeoutError("isolated server did not become ready")

    def close(self):
        if self.proc is not None:
            pgid = self.proc.pid
            try:
                os.killpg(pgid, signal.SIGTERM)
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGKILL); self.proc.wait(timeout=30)
            except ProcessLookupError:
                pass
            # A parent may exit first; end any engine left in this OWN process group.
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.sampler.pid = None
            self.proc = None
        for f in self.logs:
            if not f.closed:
                f.close()


def replay(args):
    if os.environ.get("CONVCACHE_RUN_GPU") != "1":
        raise SystemExit("queue/operator only: CONVCACHE_RUN_GPU=1 is required; prepare does not use GPUs")
    if args.port == 8080:
        raise SystemExit("refusing the live server port")
    source = json.loads(args.config.read_text())
    corpus = json.loads(args.corpus.read_text())
    output = args.out
    output.mkdir(parents=True, exist_ok=False)
    (output / "live-config-copy.json").write_text(json.dumps(source, indent=2))
    references, failures, summaries = {}, [], []
    arms = args.arms.split(",")
    if not arms or any(a not in ("current", "off", "spread", "uniform", "disk") for a in arms):
        raise ValueError("unknown arms")
    try:
        for rep in range(args.passes):
            for arm in arms if rep % 2 == 0 else list(reversed(arms)):
                for scenario in corpus["scenarios"]:
                    name = f"{arm}-{scenario['context']}-p{rep+1}"
                    directory = output / name; directory.mkdir()
                    reason = disk_problem(source) if arm == "disk" else None
                    if reason:
                        summary = {"arm": arm, "context": scenario["context"], "pass": rep+1,
                                   "status": "NOT_QUALIFIED", "reason": reason}
                        summaries.append(summary)
                        (directory / "summary.json").write_text(json.dumps(summary, indent=2))
                        continue
                    cfg = arm_config(source, arm, directory)
                    cfg["port"] = args.port
                    sampler = RssSampler()
                    server = Server(cfg, directory, args.python, args.main if arm == "current" else ROOT,
                                    args.port, sampler)
                    rows = []
                    try:
                        server.start()
                        for row in scenario["rows"]:
                            if row["label"] == "after-server-restart":
                                server.close(); server.start()
                            got = post(server.base, row["request"])
                            got.update({k: row[k] for k in ("label", "prompt_tokens_offline", "common_prefix_previous")})
                            got["text_sha256"] = hashlib.sha256(got["text"].encode()).hexdigest()
                            key = (scenario["context"], row["label"])
                            semantic = {k: got[k] for k in ("text", "reasoning", "tool_calls")}
                            old = references.setdefault(key, semantic)
                            got["text_identical"] = got["text"] == old["text"]
                            got["continuation_identical"] = semantic == old
                            if not got["continuation_identical"]:
                                failures.append(f"continuation mismatch: {name}/{row['label']}")
                            rows.append(got)
                            with open(directory / "requests.jsonl", "a") as f:
                                f.write(json.dumps(got) + "\n")
                    except BaseException as e:
                        failures.append(f"run failed {name}: {type(e).__name__}: {e}")
                        summaries.append({"arm": arm, "context": scenario["context"], "pass": rep+1,
                                          "status": "ERROR", "error": str(e)})
                        raise
                    finally:
                        server.close(); sampler.close()
                    summary = {"arm": arm, "context": scenario["context"], "pass": rep+1, "status": "MEASURED",
                               "tokens_read": sum(r["tokens_read"] for r in rows), "peak_tree_rss_bytes": sampler.peak,
                               "rss_sampling_ms": 100, "text_identical": all(r["text_identical"] for r in rows),
                               "continuation_identical": all(r["continuation_identical"] for r in rows)}
                    summaries.append(summary)
                    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
                    print(json.dumps(summary), flush=True)
    finally:
        expected = len(arms) * args.passes * len(corpus["scenarios"])
        (output / "summary.json").write_text(json.dumps({"arms": summaries, "failures": failures,
            "reference_arm": arms[0], "expected_arms": expected,
            "qualification": "INCOMPLETE" if failures or len(summaries) != expected or
            any(s["status"] != "MEASURED" for s in summaries) else "COMPLETE"}, indent=2))
    return 1 if failures else (3 if any(s["status"] != "MEASURED" for s in summaries) else 0)


def main():
    ap = argparse.ArgumentParser(__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", default="32768,65536,131072")
    p = sub.add_parser("run")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", default="current,off,spread,uniform,disk")
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--main", type=Path, default=Path("/home/ronald_rump/Strata_donttouch"))
    p.add_argument("--python", default="/home/ronald_rump/Strata_donttouch/.venv/bin/python")
    p.add_argument("--port", type=int, default=8096)
    args = ap.parse_args()
    if args.action == "prepare":
        sizes = list(map(int, args.sizes.split(",")))
        corpus = prepare(json.loads(args.config.read_text()), sizes, args.out)
        print(json.dumps({"scenarios": [{"context": s["context"], "requests": len(s["rows"]),
              "max_prompt_tokens": max(r["prompt_tokens_offline"] for r in s["rows"])} for s in corpus["scenarios"]]}))
        return 0
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    return replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
