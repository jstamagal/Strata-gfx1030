#!/usr/bin/env python3
"""llama.cpp's greedy text and top-K probabilities as the split engine's reference (a running llama-server).

  llama_ref.py run --url http://127.0.0.1:PORT --tok TOKENIZER_DIR --prompts PROMPTS.txt --max-new N --out OUT.json [--n-probs 40]
  llama_ref.py kl  LLAMA.json ENGINE.json      (ENGINE.json: gen_compare.py run --tf LLAMA.json with a first-logits dump)

run: one /completion a prompt (the chat turn gen_compare.py makes, as token ids), greedy, n_probs top tokens at every generated
position: llama's distribution after prompt + its own first i tokens, the positions the engine is teacher-forced at.
kl: per position, KL(llama || engine) over llama's top K (llama's probabilities renormalized over them, the engine's full softmax
restricted to the same tokens and renormalized: an approximation that drops the tail both carry), and top-1 agreement.
The JSON has the same "runs" as gen_compare.py's (tokens, text, decode_tok_s), so gen_compare.py diff reads it too.
"""
import json
import math
import sys
import time
import urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from gen_compare import chat, load_tok  # noqa: E402


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def run(a):
    tok = load_tok(a["tok"])
    prompts = [p.strip() for p in open(a["prompts"]).read().split("\n\n") if p.strip()]
    res = {"url": a["url"], "runs": []}
    for text in prompts:
        ids = tok.encode(chat(text), add_special_tokens=False).ids
        t0 = time.time()
        r = post(a["url"] + "/completion", {"prompt": ids, "n_predict": int(a["max_new"]), "temperature": 0, "top_k": 1, "samplers": ["top_k"],
                                            "n_probs": int(a.get("n_probs", 40)), "cache_prompt": False, "return_tokens": True,
                                            "stop": [], "ignore_eos": False, "post_sampling_probs": False})
        wall = time.time() - t0
        toks = r.get("tokens") or []
        probs = []
        for cp in r.get("completion_probabilities", []):
            probs.append([(t["id"], t["logprob"]) for t in cp.get("top_logprobs", cp.get("probs", []))])
        tm = r.get("timings", {})
        res["runs"].append({"prompt": text, "n_prompt": len(ids), "tokens": toks, "text": tok.decode(toks), "top": probs, "wall_s": wall,
                            "decode_tok_s": tm.get("predicted_per_second"), "prompt_tok_s": tm.get("prompt_per_second")})
        print(f"[{len(res['runs'])}/{len(prompts)}] {len(toks)} tok, {tm.get('predicted_per_second', 0):.1f} tok/s", file=sys.stderr)
    json.dump(res, open(a["out"], "w"), indent=1)


def kl(l_path, e_path):
    import numpy as np
    L, E = json.load(open(l_path)), json.load(open(e_path))
    emap = {(m["prompt"], m["pos"]): m["req"] for m in E["tf_map"]}
    kls, top1, n = [], 0, 0
    for pi, run_ in enumerate(L["runs"]):
        pk, pt, pn = 0.0, 0, 0
        for pos, top in enumerate(run_["top"]):
            if (pi, pos) not in emap or not top:
                continue
            lg = np.fromfile(f"{E['dump']}.{emap[(pi, pos)]}", dtype=np.float32).astype(np.float64)
            ids = [t for t, _ in top]
            lp = np.array([v for _, v in top])
            p = np.exp(lp - lp.max()); p /= p.sum()
            q = lg[ids] - lg[ids].max(); q = np.exp(q); q /= q.sum()
            k = float((p * (np.log(p + 1e-30) - np.log(q + 1e-30))).sum())
            t1 = int(int(lg.argmax()) == int(ids[int(np.argmax(lp))]))
            kls.append(k); top1 += t1; n += 1
            pk += k; pt += t1; pn += 1
        if pn:
            print(f"prompt {pi}: {pn} positions, mean KL(top-K) {pk / pn:.3e}, top-1 {pt}/{pn}")
    kls.sort()
    if n:
        print(f"all: {n} positions, KL(top-K) mean {sum(kls) / n:.3e} median {kls[n // 2]:.3e} max {kls[-1]:.3e}, top-1 {top1}/{n} ({100.0 * top1 / n:.1f}%)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "kl":
        kl(sys.argv[2], sys.argv[3])
        sys.exit(0)
    opts = sys.argv[2:]
    a = {}
    for i in range(0, len(opts), 2):
        a[opts[i].lstrip("-").replace("-", "_")] = opts[i + 1]
    run(a)
