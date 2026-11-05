#!/usr/bin/env python3
"""Per-card bytes for a target (tables.json set): dense quantized per token (read every window), routed experts per token
(10 of 512) and resident (all 512); card 0 = layers 0..24, card 1 = 25..47 + output head."""
import json, re, sys
tab = json.load(open("tables.json"))
SPLIT, K, NE = 25, 10, 512
FLOATS = {"F32", "F16", "BF16"}
def card_of(n):
    m = re.match(r"blk\.(\d+)\.", n)
    if m: return 0 if int(m.group(1)) < SPLIT else 1
    return 1 if n.startswith("output") else None   # token_embd: a lookup, not read per token
def acc(s):
    r = {c: {"dense": 0, "dense_f": 0, "exp_tok": 0, "exp_res": 0} for c in (0, 1)}
    for n, v in tab[s].items():
        c = card_of(n)
        if c is None or n == "per_layer_token_embd.weight": continue
        if "_exps" in n:
            r[c]["exp_tok"] += v["bytes"] * K / NE; r[c]["exp_res"] += v["bytes"]
        elif v["type"] in FLOATS: r[c]["dense_f"] += v["bytes"]
        else: r[c]["dense"] += v["bytes"]
    return r
for s in sys.argv[1:]:
    r = acc(s)
    print(s, " | ".join(f"card{c}: dense q {r[c]['dense']/1e9:.3f} f {r[c]['dense_f']/1e9:.3f} GB, experts/token {r[c]['exp_tok']/1e9:.3f} GB, "
                         f"T1 read {(r[c]['dense']+r[c]['dense_f']+r[c]['exp_tok'])/1e9:.3f} GB, experts resident {r[c]['exp_res']/1e9:.2f} GB" for c in (0, 1)))
