#!/usr/bin/env python3
"""Greedy text of an engine process over Strata's line protocol (GEN <max_new> <ids>), for engine-vs-engine agreement.

  gen_compare.py run  --tok TOKENIZER_DIR --prompts PROMPTS.txt --max-new N --out OUT.json -- EXE ARGS...
  gen_compare.py diff A.json B.json [--tok TOKENIZER_DIR]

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
    res = {"cmd": cmd, "load_s": load_s, "info": info, "runs": []}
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


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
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
