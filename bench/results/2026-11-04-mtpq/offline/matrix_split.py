"""which matrices carry the upgrade: per expert, route-weighted output error vs BF16 on held-out steps for
S2-GPTQ everywhere / Q4_0-GPTQ gate+up only / Q4_0-GPTQ down only / Q4_0-GPTQ everywhere.
usage: matrix_split.py CAP S2_RT Q4_RT HI_FILE"""
import sys
sys.path.insert(0, "/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/tools")
from pathlib import Path
import numpy as np
import mtp_quant as mq
import mtp_score as ms
cap = ms.Cap([sys.argv[1]])
src = mq.Src(Path.home() / "Strata-data/mtp")
gg = mq.Ggml(mq.default_ggml_lib())
lo, hi = ms.Variant("rt:" + sys.argv[2], src, gg), ms.Variant("rt:" + sys.argv[3], src, gg)
pick = [int(v) for v in open(sys.argv[4]).read().split()]
n = len(cap); idx = np.arange(n)
ids, w = cap.field(idx, "ids"), cap.field(idx, "w")
err = {k: 0.0 for k in ("s2", "gu", "down", "all")}; ref2 = 0.0
for e in pick:
    rr, kk = np.nonzero(ids == e)
    if len(rr) == 0:
        continue
    if len(rr) > 400:
        s = np.random.default_rng(e).choice(len(rr), 400, replace=False); rr, kk = rr[s], kk[s]
    x = cap.field(rr, "mixed"); wt = w[rr, kk][:, None]
    g, u, d = src.expert(e); gl, ul, dl = lo.expert(e); gh, uh, dh = hi.expert(e)
    f = lambda G, U, D: wt * ((ms.silu(x @ G.T) * (x @ U.T)) @ D.T)
    ref = f(g, u, d); ref2 += float((ref ** 2).sum())
    for k, (G, U, D) in {"s2": (gl, ul, dl), "gu": (gh, uh, dl), "down": (gl, ul, dh), "all": (gh, uh, dh)}.items():
        err[k] += float(((f(G, U, D) - ref) ** 2).sum())
print(f"{len(pick)} experts of {sys.argv[4]} on {sys.argv[1]}: route-weighted output rel err vs BF16")
for k, v in err.items():
    print(f"  {k:5s} {np.sqrt(v / ref2):.4f}  (error removed vs S2-GPTQ: {1 - v / err['s2']:.3f})")
