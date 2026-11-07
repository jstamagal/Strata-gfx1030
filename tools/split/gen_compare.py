#!/usr/bin/env python3
"""Greedy text of an engine process over Strata's line protocol (GEN <max_new> <ids>), for engine-vs-engine agreement.

  gen_compare.py run  --tok TOKENIZER_DIR --prompts PROMPTS.txt --max-new N --out OUT.json [--tf REF.json|self --tf-n M] -- EXE ARGS...
  gen_compare.py diff A.json B.json
  gen_compare.py kl   A.json B.json        (both runs made with --tf on the same reference and a first-logits dump)
  gen_compare.py split-logs RUN.json LOGS.bin PREFIX   (the main engine's STRATA_LOGITS_DUMP as one first-logits file a request)

--tf: after the greedy runs, teacher-forced requests (GEN 1) of each prompt plus the first i tokens of REF's greedy
continuation (or this run's own, "self"), i = 0 .. M-1. Run the engine with its first-logits dump on (main engine
STRATA_DUMP_FIRST_LOGITS=PATH, sFNX FNX_DUMP_FIRST_LOGITS=PATH): request n's logits land in PATH.n, and the JSON records
which request is which (prompt, position). kl: per position KL(A || B) over the full vocabulary and top-1 agreement.

run: starts EXE ARGS (env from the caller), waits for READY, sends one GEN per prompt (a chat turn, thinking off),
records the generated token ids, the DONE line's prompt/decode ms and wall time, then closes stdin.
diff: per prompt the common prefix of the two greedy runs and the share of positions that agree.
PROMPTS.txt: one prompt per paragraph (blank line between).
"""
import json
import os
import subprocess
import sys
import threading
import time


def load_tok(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(path, "tokenizer.json"))


def chat(text):
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def run(args):
    tok = load_tok(args["tok"])
    prompts = [p.strip() for p in open(args["prompts"]).read().split("\n\n") if p.strip()]
    max_new = int(args["max_new"])
    cmd = args["cmd"]
    log = open(args["out"] + ".stderr", "w")
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    lines = []

    def read():
        for ln in p.stdout:
            lines.append(ln.rstrip("\n"))
        lines.append(None)

    th = threading.Thread(target=read, daemon=True)
    th.start()

    def nxt(timeout=3600):
        t0 = time.time()
        while True:
            if lines:
                return lines.pop(0)
            if time.time() - t0 > timeout:
                raise TimeoutError("engine silent")
            time.sleep(0.002)

    t_load = time.time()
    info = []
    while True:
        ln = nxt()
        if ln is None:
            raise RuntimeError("engine exited before READY (see " + args["out"] + ".stderr)")
        info.append(ln)
        if ln.startswith("READY"):
            break
    load_s = time.time() - t_load
    res = {"cmd": cmd, "load_s": load_s, "info": info, "runs": [],
           "dump": os.environ.get("FNX_DUMP_FIRST_LOGITS") or os.environ.get("STRATA_DUMP_FIRST_LOGITS")}
    for text in prompts:
        ids = tok.encode(chat(text), add_special_tokens=False).ids
        t0 = time.time()
        p.stdin.write(f"GEN {max_new} " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        out, done, t_first = [], None, None
        while True:
            ln = nxt()
            if ln is None:
                raise RuntimeError("engine exited mid-request")
            if ln.startswith("T "):
                if t_first is None:
                    t_first = time.time()
                out.append(int(ln.split()[1]))
            elif ln.startswith("DONE"):
                done = ln
                break
            elif ln.startswith("ERR"):
                done = ln
                break
        t1 = time.time()
        res["runs"].append({"prompt": text, "n_prompt": len(ids), "tokens": out, "text": tok.decode(out), "done": done,
                            "wall_s": t1 - t0, "ttft_s": (t_first - t0) if t_first else None,
                            "decode_tok_s": (len(out) - 1) / (t1 - t_first) if t_first and len(out) > 1 and t1 > t_first else None})
        print(f"[{len(res['runs'])}/{len(prompts)}] {len(out)} tok, {done}", file=sys.stderr)
    req = len(prompts)   # requests so far: the dump index of the next one
    if args.get("tf"):
        ref = res if args["tf"] == "self" else json.load(open(args["tf"]))
        M = int(args.get("tf_n", 32))
        res["tf_map"] = [{"req": i, "prompt": i, "pos": 0} for i in range(len(prompts))]   # the greedy runs' first logits
        for pi, text in enumerate(prompts):
            ids = tok.encode(chat(text), add_special_tokens=False).ids
            cont = ref["runs"][pi]["tokens"]
            for i in range(1, min(M, len(cont))):
                p.stdin.write("GEN 1 " + ",".join(map(str, ids + cont[:i])) + "\n")
                p.stdin.flush()
                got = None
                while True:
                    ln = nxt()
                    if ln is None:
                        raise RuntimeError("engine exited mid-request")
                    if ln.startswith("T "):
                        got = int(ln.split()[1])
                    elif ln.startswith("DONE") or ln.startswith("ERR"):
                        break
                res["tf_map"].append({"req": req, "prompt": pi, "pos": i, "ref_tok": cont[i], "got": got})
                req += 1
            print(f"tf prompt {pi}: done", file=sys.stderr)
    p.stdin.close()
    try:
        p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        p.terminate()
        p.wait(timeout=30)
    res["exit"] = p.returncode
    json.dump(res, open(args["out"], "w"), indent=1)


def diff(a_path, b_path):
    a, b = json.load(open(a_path)), json.load(open(b_path))
    tot_pref, tot_n = 0, 0
    for i, (ra, rb) in enumerate(zip(a["runs"], b["runs"])):
        ta, tb = ra["tokens"], rb["tokens"]
        n = min(len(ta), len(tb))
        pref = 0
        while pref < n and ta[pref] == tb[pref]:
            pref += 1
        tot_pref += pref
        tot_n += n
        print(f"prompt {i}: common prefix {pref}/{n}  A {ra.get('decode_tok_s') or 0:.1f} tok/s  B {rb.get('decode_tok_s') or 0:.1f} tok/s")
        if pref < n:
            print(f"   A: ...{ra['text'][-200:]!r}")
            print(f"   B: ...{rb['text'][-200:]!r}")
    print(f"all: common prefix {tot_pref}/{tot_n} ({100.0 * tot_pref / max(tot_n, 1):.1f}%)")


def split_logs(run_path, logs_path, out_prefix):
    """The main engine's STRATA_LOGITS_DUMP (every window: {magic, T, n_vocab, record, int64 pos0} then T rows) as one first-logits
    file a request (out_prefix.<n>, as FNX_DUMP_FIRST_LOGITS writes them): request n's is row 0 of the first window after its
    request began whose pos0 is the request's prompt length - 1 (its last prompt row's window). Sets the run's "dump"."""
    import struct
    import numpy as np
    res = json.load(open(run_path))
    tok_lens, emitted = [], []   # each request's prompt length and first emitted token, in request order (greedy, then teacher-forced)
    for r in res["runs"]:
        tok_lens.append(r["n_prompt"])
        emitted.append(r["tokens"][0] if r["tokens"] else None)
    for m in res.get("tf_map", [])[len(res["runs"]):]:
        tok_lens.append(res["runs"][m["prompt"]]["n_prompt"] + m["pos"])
        emitted.append(m.get("got"))
    f = open(logs_path, "rb")
    n, bad = 0, 0
    while n < len(tok_lens):
        hdr = f.read(24)
        if len(hdr) < 24:
            break
        magic, T, nv, rec, pos0 = struct.unpack("<iiiiq", hdr)
        if magic != 0x53474F4C:
            raise SystemExit(f"{logs_path}: bad record magic at record {rec}")
        rows = np.frombuffer(f.read(4 * T * nv), dtype=np.float32)
        if pos0 == tok_lens[n] - 1:
            rows[:nv].tofile(f"{out_prefix}.{n}")
            bad += emitted[n] is not None and int(rows[:nv].argmax()) != emitted[n]
            n += 1
    if n != len(tok_lens):
        raise SystemExit(f"{logs_path}: found {n} of {len(tok_lens)} requests' windows")
    res["dump"] = out_prefix
    json.dump(res, open(run_path, "w"), indent=1)
    # the check that each file is its request's window: the row's argmax is the token the engine sent for it
    print(f"{n} requests' first logits written to {out_prefix}.*; argmax != emitted token in {bad}")


def kl(a_path, b_path):
    import numpy as np
    a, b = json.load(open(a_path)), json.load(open(b_path))
    da, db = a["dump"], b["dump"]
    ka = {(m["prompt"], m["pos"]): m["req"] for m in a["tf_map"]}
    kb = {(m["prompt"], m["pos"]): m["req"] for m in b["tf_map"]}
    kls, top1, n = [], 0, 0
    per = {}
    for key in sorted(set(ka) & set(kb)):
        la = np.fromfile(f"{da}.{ka[key]}", dtype=np.float32).astype(np.float64)
        lb = np.fromfile(f"{db}.{kb[key]}", dtype=np.float32).astype(np.float64)
        if la.size != lb.size or la.size == 0:
            continue
        pa = la - la.max(); pa = pa - np.log(np.exp(pa).sum())
        pb = lb - lb.max(); pb = pb - np.log(np.exp(pb).sum())
        k = float((np.exp(pa) * (pa - pb)).sum())
        kls.append(k)
        t1 = int(la.argmax() == lb.argmax())
        top1 += t1
        n += 1
        per.setdefault(key[0], []).append((k, t1))
    for pi, v in sorted(per.items()):
        print(f"prompt {pi}: {len(v)} positions, mean KL {sum(x for x, _ in v) / len(v):.3e}, top-1 {sum(t for _, t in v)}/{len(v)}")
    kls.sort()
    if n:
        print(f"all: {n} positions, KL mean {sum(kls) / n:.3e} median {kls[n // 2]:.3e} p99 {kls[min(n - 1, int(0.99 * n))]:.3e} max {kls[-1]:.3e}, "
              f"top-1 agreement {top1}/{n} ({100.0 * top1 / n:.1f}%)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "kl":
        kl(sys.argv[2], sys.argv[3])
        sys.exit(0)
    if sys.argv[1] == "split-logs":
        split_logs(sys.argv[2], sys.argv[3], sys.argv[4])
        sys.exit(0)
    if sys.argv[1] == "diff":
        diff(sys.argv[2], sys.argv[3])
        sys.exit(0)
    if sys.argv[1] != "run" or "--" not in sys.argv:
        sys.exit(__doc__)
    k = sys.argv.index("--")
    opts, cmd = sys.argv[2:k], sys.argv[k + 1:]
    a = {"cmd": cmd}
    for i in range(0, len(opts), 2):
        a[opts[i].lstrip("-").replace("-", "_")] = opts[i + 1]
    run(a)
