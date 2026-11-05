#!/usr/bin/env python3
"""Window XXS quality step: teacher-forced log-probabilities through the served engine (the 10-06 method,
bench/results/2026-10-06-hc-req8/req8_kl.py): STRATA_LOGPOS=<file> STRATA_LOGPOS_TOPK=256 and --short-read covering
every prompt, so each prompt token is read through the verify windows and scored; max_tokens 1, greedy.

    build  --agent P.json --agent-outs DIR --edit P.json --edit-outs DIR --texts DIR --out requests.json
        the forced texts: each agent / edit24 case's messages plus the live target's own pass-1 reply as an assistant
        turn (the same text for every target), and the 10-06 code / doc / prose texts as single user messages
    run    --name N --cfg CFG.json --model M --exe E --requests requests.json [--only agent,text]
        one server load: ab/N/cfg.json (the arm config + the fixed quality settings), ab/N/logpos.tsv with a
        '# end <request>' line after each request, ab/N/resp.jsonl (each reply's timings)
    selftest
        build + run against a stub server (no GPU)
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

H = Path("/home/ronald_rump/inbox/agents/claude/strata-ab")
R = Path("/home/ronald_rump/Strata_donttouch")
PORT = 8091
# fixed for every quality load (the 10-06 harness's settings plus no prompt reuse between requests)
Q_ARGS = {"--short-read": "1000000", "--prompt-cache": "0", "--conversation-cache-mib": "0", "--adapt-every": "100000"}
Q_ENV = {"STRATA_LOGPOS_TOPK": "256", "STRATA_ROUTE_TAIL_SKIP": "0"}


def build(a) -> int:
    reqs = []
    for group, pfile, odir in (("agent", a.agent, a.agent_outs), ("edit", a.edit, a.edit_outs)):
        cases = json.load(open(pfile))["cases"]
        if group == "edit" and a.edit_limit:
            cases = cases[:a.edit_limit]
        for c in cases:
            o = Path(odir) / f"out_{c['id']}.json"
            j = json.loads(o.read_text())
            reply = j["choices"][0]["message"]["content"]
            if not isinstance(reply, str) or not reply.strip():
                raise SystemExit(f"{o}: no reply text")
            t = j["timings"]
            reqs.append({"name": f"{group}/{c['id']}", "group": group,
                         "messages": c["messages"] + [{"role": "assistant", "content": reply}],
                         "prompt_n": t["prompt_n"], "reply_n": t["predicted_n"]})
    for name in ("code", "doc", "prose"):
        reqs.append({"name": f"text/{name}", "group": "text",
                     "messages": [{"role": "user", "content": (Path(a.texts) / f"{name}.txt").read_text(encoding="utf-8")}],
                     "prompt_n": None, "reply_n": 0})
    Path(a.out).write_text(json.dumps({"requests": reqs}, indent=1))
    print(f"wrote {a.out}: {len(reqs)} requests ({', '.join(f'{g} {sum(r['group'] == g for r in reqs)}' for g in ('agent', 'edit', 'text'))})")
    return 0


def set_arg(args: list, flag: str, value: str) -> None:
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args += [flag, value]


def post(body: dict, timeout: float, port: int) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def run(a) -> int:
    D = (Path(a.ab) / a.name).resolve()
    if D.exists():
        raise SystemExit(f"GATE FAIL: {D} exists")
    D.mkdir(parents=True)
    d = json.load(open(a.cfg))
    d["log"] = str(D / "engine.log")
    d["exe"] = a.exe
    d["host"] = "127.0.0.1"
    for k, v in Q_ARGS.items():
        set_arg(d["args"], k, v)
    d["env"].update(Q_ENV)
    d["env"]["STRATA_LOGPOS"] = str(D / "logpos.tsv")
    (D / "cfg.json").write_text(json.dumps(d, indent=1))
    reqs = json.load(open(a.requests))["requests"]
    only = set(a.only.split(",")) if a.only else None
    if only:
        reqs = [r for r in reqs if r["group"] in only]
    cmd = a.server_cmd.split() if a.server_cmd else [str(R / ".venv/bin/python"), "serve/server.py", "--engine", "strata"]
    out = open(D / "server.out", "w")
    sp = subprocess.Popen(cmd + ["--config", str(D / "cfg.json"), "--port", str(a.port)], cwd=str(R), stdout=out,
                          stderr=subprocess.STDOUT, start_new_session=True)
    fails = 0
    try:
        t0 = time.time()
        while True:
            if any(l.startswith("ready:") for l in open(D / "server.out", errors="replace")):
                break
            if sp.poll() is not None:
                print(f"{a.name}: server died (exit {sp.returncode})")
                return 1
            if time.time() - t0 > a.ready_s:
                print(f"{a.name}: server not ready after {a.ready_s} s")
                return 1
            time.sleep(1)
        print(f"{a.name}: ready after {time.time() - t0:.0f} s; {len(reqs)} forced requests", flush=True)
        logpos = D / "logpos.tsv"
        with open(D / "resp.jsonl", "w") as rf:
            for r in reqs:
                t1 = time.time()
                body = {"model": a.model, "messages": r["messages"], "max_tokens": 1, "temperature": 0,
                        "chat_template_kwargs": {"enable_thinking": False}}
                try:
                    j = post(body, a.timeout, a.port)
                    ok = "timings" in j
                except Exception as e:   # noqa: BLE001 - the request's failure is the record
                    j, ok = {"error": str(e)[:300]}, False
                with open(logpos, "a") as f:
                    f.write(f"# {'end' if ok else 'fail'} {r['name']}\n")
                fails += not ok
                rf.write(json.dumps({"name": r["name"], "ok": ok, "s": round(time.time() - t1, 2),
                                     "timings": j.get("timings"), "error": j.get("error")}) + "\n")
                rf.flush()
                print(f"{a.name} {r['name']:40s} {'ok' if ok else 'FAIL'} {time.time() - t1:6.1f} s "
                      f"prompt_n {(j.get('timings') or {}).get('prompt_n')}", flush=True)
    finally:
        try:
            os.killpg(sp.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            sp.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(sp.pid, signal.SIGKILL)
            sp.wait()
        out.close()
    print(f"{a.name}: {len(reqs) - fails}/{len(reqs)} requests scored")
    return 1 if fails else 0


STUB = r'''
import json, sys, http.server, random
cfg = json.load(open(sys.argv[sys.argv.index("--config") + 1])); port = int(sys.argv[sys.argv.index("--port") + 1])
lp = cfg["env"]["STRATA_LOGPOS"]; top = int(cfg["env"]["STRATA_LOGPOS_TOPK"])
class Hd(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = sum(len(m["content"]) for m in b["messages"]) // 8 + 5
        rnd = random.Random(n)
        with open(lp, "a") as f:
            for q in range(n):
                ids = rnd.sample(range(1000), top); lps = sorted((-(i + 1) * 0.1 for i in range(top)), reverse=True)
                f.write("\t".join([str(q), str(ids[0]), "-0.1", str(ids[0]), "-0.1", "1", "-9", "-0.1"] + [f"{i}:{l:.6f}" for i, l in zip(ids, lps)]) + "\n")
        out = json.dumps({"choices": [{"message": {"content": "x"}}], "timings": {"prompt_n": n, "predicted_n": 1}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
print("ready: stub", flush=True)
http.server.HTTPServer(("127.0.0.1", port), Hd).serve_forever()
'''


def free_port() -> int:
    import socket
    with socket.socket() as s:   # (never 8091: a window's server may be on it)
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def selftest(a) -> int:
    import tempfile
    base = Path(a.scratch)
    base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="qforce-selftest-", dir=base))
    cases = {"cases": [{"id": f"c{i}", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": f"u{i}" * 40}]}
                       for i in range(3)]}
    for g in ("agent", "edit"):
        (tmp / f"{g}.json").write_text(json.dumps(cases))
        (tmp / f"{g}-outs").mkdir()
        for i in range(3):
            (tmp / f"{g}-outs" / f"out_c{i}.json").write_text(json.dumps(
                {"choices": [{"message": {"content": f"reply {g} {i} " * 30}}], "timings": {"prompt_n": 20 + i, "predicted_n": 60}}))
    (tmp / "texts").mkdir()
    for n in ("code", "doc", "prose"):
        (tmp / "texts" / f"{n}.txt").write_text(n * 100)
    ns = argparse.Namespace(agent=tmp / "agent.json", agent_outs=tmp / "agent-outs", edit=tmp / "edit.json",
                            edit_outs=tmp / "edit-outs", texts=tmp / "texts", out=tmp / "requests.json", edit_limit=0)
    assert build(ns) == 0
    rq = json.loads((tmp / "requests.json").read_text())["requests"]
    assert len(rq) == 9 and rq[0]["messages"][-1]["role"] == "assistant" and rq[0]["reply_n"] == 60, rq[0]
    assert rq[-1]["name"] == "text/prose" and rq[-1]["messages"][0]["content"] == "prose" * 100
    (tmp / "cfg.json").write_text(json.dumps({"args": ["--pack", "p", "--short-read", "64"], "env": {"X": "1"}, "exe": "e"}))
    (tmp / "stub.py").write_text(STUB)
    ns = argparse.Namespace(ab=tmp / "ab", name="xq_t", cfg=tmp / "cfg.json", model="m", exe="E", requests=tmp / "requests.json",
                            only="agent,text", server_cmd=f"{sys.executable} -I {tmp / 'stub.py'}", ready_s=30, timeout=30,
                            port=free_port())
    assert run(ns) == 0
    D = tmp / "ab" / "xq_t"
    c = json.loads((D / "cfg.json").read_text())
    assert c["args"][c["args"].index("--short-read") + 1] == "1000000" and "--prompt-cache" in c["args"], c["args"]
    assert c["env"]["STRATA_LOGPOS"] == str(D / "logpos.tsv") and c["env"]["X"] == "1" and c["exe"] == "E"
    marks = [l.split()[2] for l in open(D / "logpos.tsv") if l.startswith("# end")]
    assert marks == [r["name"] for r in rq if r["group"] in ("agent", "text")], marks
    print(f"QFORCE SELFTEST OK ({tmp})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    for k in ("agent", "agent-outs", "edit", "edit-outs", "texts", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--edit-limit", type=int, default=0, help="only the first N edit24 cases (0: all)")
    p = sub.add_parser("run")
    p.add_argument("--ab", default=str(H / "ab"))
    for k in ("name", "cfg", "model", "exe", "requests"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--only")
    p.add_argument("--server-cmd")
    p.add_argument("--ready-s", type=float, default=1500)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--port", type=int, default=PORT)
    p = sub.add_parser("selftest")
    p.add_argument("--scratch", default="/home/ronald_rump/inbox/agents/claude/mtpq/xxs-selftest")
    a = ap.parse_args()
    return {"build": build, "run": run, "selftest": selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
