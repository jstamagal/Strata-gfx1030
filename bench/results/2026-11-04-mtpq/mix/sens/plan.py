#!/usr/bin/env python3
"""The mixes of Window MIX: per layer the tier of gate+up and of down (plan.json), and their per-card costs.
  A  'down'    : IQ2_XS everywhere, ffn_down_exps IQ4_NL on every layer any tier has it (40 of 48), and IQ2_XS's
               three IQ1_M gate/up layers (8, 13, 37) lifted to another tier's IQ2_S where one has it, else the cheapest (IQ3_XXS)
  P  36K prompt only: IQ2_XS with only that IQ1_M lift (does it recover IQ2_XS's prompt loss?)
  B  'experts' : IQ2_XS dense + head; per layer the lowest-error gate+up of the three tiers, down as A
  C  = B + the IQ3_S head (output.weight Q6_K, --native-head-gguf; same pack as B)
  D  'dense'   : quality-only attribution: IQ3_S dense + head (--native IQ3_S) with IQ2_XS experts
Ties (byte-identical variants) go to the tier already used in the layer, then iq3s, so each layer names few files."""
import json, sys
sys.path.insert(0, ".")
from table import load
S = load()
T = ("iq2xs", "iq3xxs", "iq3s")
PREF = {"iq3s": 0, "iq3xxs": 1, "iq2xs": 2}
SPLIT = 25
def v(l, r, t): return S[f"blk.{l}.ffn_{r}_exps.weight"][t]
def gu_err(l, t): return v(l, "gate", t)["rel_w"] + v(l, "up", t)["rel_w"]
def best_gu(l):
    m = min(gu_err(l, t) for t in T)
    return min((t for t in T if gu_err(l, t) <= m * (1 + 1e-9)), key=lambda t: PREF[t])
def nl_down(l, prefer):
    c = [t for t in T if v(l, "down", t)["type"] == "IQ4_NL"]
    if not c: return None
    m = min(v(l, "down", t)["rel_w"] for t in c)
    c = [t for t in c if v(l, "down", t)["rel_w"] <= m * (1 + 1e-9)]
    return prefer if prefer in c else min(c, key=lambda t: PREF[t])
def mk(gu, down_fallback_same=True):
    out = {}
    for l in range(48):
        g = gu(l)
        d = nl_down(l, g) or (g if down_fallback_same else "iq2xs")
        out[str(l)] = {"gu": g, "down": d}
    return out
def no_iq1m(l):   # IQ2_XS's gate/up, except an IQ1_M layer: the cheapest variant of another tier (IQ1_M has no
    # MMQ or Strata prompt tile on HIP: those layers take the prompt's FP16 path)
    if v(l, "gate", "iq2xs")["type"] != "IQ1_M": return "iq2xs"
    c = [t for t in T if v(l, "gate", t)["type"] != "IQ1_M"]
    # IQ2_S where a tier has it (Strata's prompt tile, the IQ2_XS tier's own main type), else the cheapest
    return min(c, key=lambda t: (v(l, "gate", t)["type"] != "IQ2_S", v(l, "gate", t)["bytes"], PREF[t]))
def mk_p():
    return {str(l): {"gu": no_iq1m(l), "down": "iq2xs"} for l in range(48)}
M = {
    "A": mk(no_iq1m),
    "P": mk_p(),
    "B": mk(best_gu),
    "D": {str(l): {"gu": "iq2xs", "down": "iq2xs"} for l in range(48)},
    "live": {str(l): {"gu": "iq3s", "down": "iq3s"} for l in range(48)},
    "iq2xs": {str(l): {"gu": "iq2xs", "down": "iq2xs"} for l in range(48)},
    "iq3xxs": {str(l): {"gu": "iq3xxs", "down": "iq3xxs"} for l in range(48)},
}
def cost(m):
    res = [0, 0]; err = [0.0, 0.0]
    for l, s in m.items():
        l = int(l); c = 0 if l < SPLIT else 1
        res[c] += v(l, "gate", s["gu"])["bytes"] + v(l, "up", s["gu"])["bytes"] + v(l, "down", s["down"])["bytes"]
        err[c] += gu_err(l, s["gu"]) / 2 + v(l, "down", s["down"])["rel_w"]
    return res, err
L = cost(M["live"])
for k, m in M.items():
    res, err = cost(m)
    print(f"{k:6s} experts c0 {res[0]/2**30:6.2f} GiB ({(res[0]-L[0][0])/2**30:+5.2f} vs live) c1 {res[1]/2**30:6.2f} GiB ({(res[1]-L[0][1])/2**30:+5.2f})"
          f" | per token c0 {res[0]*10/512/1e6:4.0f} MB c1 {res[1]*10/512/1e6:4.0f} MB | sum rel_w c0 {err[0]:.3f} c1 {err[1]:.3f}")
json.dump({k: M[k] for k in ("A", "B", "D", "P")}, open("plan.json", "w"), indent=0)
for k in ("A", "B", "P"):
    print(k, " ".join(f"{l}:{s['gu'][2:]}/{s['down'][2:]}" for l, s in M[k].items()))
