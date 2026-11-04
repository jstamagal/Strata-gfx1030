"""hi-expert lists for a mixed table from mtp_score.py rank output: experts ordered by the route-weighted output error
the candidate removes per route (the knapsack order when an upgrade's cost scales with its routes), cut at route-share
budgets.  usage: select_hi.py rank.json out_prefix share[,share...]"""
import json
import sys

import numpy as np

r = json.load(open(sys.argv[1]))["experts"]
tot_routes = sum(x["routes"] for x in r)
tot_err = sum(x["err_base"] for x in r)
for x in r:
    x["gain"] = x["err_base"] - x["err_cand"]
    x["per_route"] = x["gain"] / max(x["routes"], 1)
by_rate = sorted(r, key=lambda x: -x["per_route"])
by_gain = sorted(r, key=lambda x: -x["gain"])
g = np.array([x["per_route"] for x in r])
print(f"{len(r)} routed experts, {tot_routes} routes; gain per route: median {np.median(g):.3e}, p10 {np.percentile(g, 10):.3e}, "
      f"p90 {np.percentile(g, 90):.3e}; total base error {tot_err:.3e}, all upgraded removes {sum(x['gain'] for x in r) / tot_err:.3f}")
for share in (float(s) for s in sys.argv[3].split(",")):
    for name, order in (("rate", by_rate), ("gain", by_gain)):
        pick, routes, gain = [], 0, 0.0
        for x in order:
            if routes + x["routes"] > share * tot_routes:
                continue
            pick.append(x["expert"]); routes += x["routes"]; gain += x["gain"]
        out = f"{sys.argv[2]}-{name}{int(share * 100)}.txt"
        open(out, "w").write(" ".join(str(e) for e in sorted(pick)) + "\n")
        print(f"  {name:4s} share {share:.2f}: {len(pick):3d} experts, {routes / tot_routes:.3f} of routes, removes "
              f"{gain / tot_err:.3f} of the base error -> {out}")
