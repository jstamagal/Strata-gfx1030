#!/usr/bin/env python3
"""bytes per tensor family per RCO tier (from the allocation files and the live file's shapes), total and per decoded
token (dense: all; routed experts: 10 of 512)"""
import json, re, sys, collections
sys.path.insert(0, "/home/ronald_rump/Strata_donttouch/tools")
import gguf_reader as G
tab = json.load(open("tables.json"))["qiq3s"]
def alloc(t):
    d = {}
    for l in open(f"alloc/qwen-{t}.txt"):
        if l.startswith("#") or ":" not in l: continue
        n, ty = l.strip().rsplit(":", 1); d[n] = ty.strip()
    return d
def nbytes(shape, ty):
    be, bb = G.BLOCK_GEOMETRY[ty]; n = 1
    for s in shape: n *= s
    return n // be * bb
tiers = ["Q2_0", "IQ2_XS", "IQ3_XXS", "IQ3_S"]
A = {t: alloc(t) for t in tiers}
fam = lambda n: re.sub(r"blk\.\d+\.", "", n)
tot = {t: collections.Counter() for t in tiers}
for t in tiers:
    for n, ty in A[t].items():
        if n not in tab: continue
        if ty in ("BF16", "F32", "F16"): continue
        tot[t][fam(n)] += nbytes(tab[n]["shape"], ty)
fams = sorted(set().union(*[set(v) for v in tot.values()]))
print(f"{'family':26s}" + "".join(f"{t:>10s}" for t in tiers) + "   (GB, quantized tensors in shard 1 only)")
for f in fams:
    print(f"{f:26s}" + "".join(f"{tot[t][f]/1e9:10.3f}" for t in tiers))
def split(t):
    e = sum(v for f, v in tot[t].items() if f.endswith("_exps.weight"))
    d = sum(v for f, v in tot[t].items() if not f.endswith("_exps.weight") and f not in ("token_embd.weight",))
    return e, d
print()
for t in tiers:
    e, d = split(t)
    print(f"{t:8s} experts {e/1e9:7.2f} GB  dense+shared+head {d/1e9:5.2f} GB  per token: experts {e*10/512/1e9:5.3f} + dense {d/1e9:5.3f} = {(e*10/512+d)/1e9:5.3f} GB")
