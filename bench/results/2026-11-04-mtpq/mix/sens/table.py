#!/usr/bin/env python3
"""sens.jsonl -> per tensor and tier: the variant's type, bytes, rel_w (dedup resolved through tables.json)"""
import json, re, sys
tab = json.load(open("../tables.json"))
HK = {"iq2xs": "qiq2xs", "iq3xxs": "qiq3xxs", "iq3s": "qiq3s"}
def load():
    out = {}
    for l in open("sens.jsonl"):
        r = json.loads(l); n = r["name"]
        lab = {}
        for t, k in HK.items():
            key = (tab[k][n]["type"], tab[k][n]["hash"])
            for u in r["variants"]:
                if (tab[HK[u]][n]["type"], tab[HK[u]][n]["hash"]) == key: lab[t] = r["variants"][u]; break
        out[n] = lab
    return out
if __name__ == "__main__":
    S = load()
    fam = lambda n: re.sub(r"blk\.\d+\.", "", n)
    F = {}
    for n, v in S.items(): F.setdefault(fam(n), []).append(v)
    print(f"{'family':24s} {'n':>3s} " + " ".join(f"{t:>22s}" for t in HK))
    for f, vs in sorted(F.items()):
        print(f"{f:24s} {len(vs):3d} " + " ".join(f"{sum(v[t]['rel_w'] for v in vs)/len(vs):9.5f} {sum(v[t]['bytes'] for v in vs)/1e9:7.3f} GB " for t in HK))
    print("\nper layer: routed experts rel_w (type) iq2xs -> iq3xxs -> iq3s; card = layer < 25 ? 0 : 1")
    for l in range(48):
        row = [f"L{l:02d} c{0 if l < 25 else 1}"]
        for r in ("gate", "up", "down"):
            v = S[f"blk.{l}.ffn_{r}_exps.weight"]
            row.append(f"{r:4s} " + " ".join(f"{v[t]['type']:>7s} {v[t]['rel_w']:.4f}" for t in HK))
        print(" | ".join(row))
