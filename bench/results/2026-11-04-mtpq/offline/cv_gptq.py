"""held-out route-weighted expert output error, per quantizer setting, on a sample of experts:
calibrate on CAL capture dirs, measure on HO capture dirs.
usage: cv_gptq.py CAL[,CAL] HO[,HO] [n_experts] [types]"""
import sys
import time

sys.path.insert(0, "/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/tools")
from pathlib import Path

import numpy as np

import mtp_gptq as G
import mtp_quant as mq
from gguf_dq import dequant

cal = G.Routes(sys.argv[1].split(","))
ho = G.Routes(sys.argv[2].split(","))
ne = int(sys.argv[3]) if len(sys.argv) > 3 else 24
types = [int(t) for t in sys.argv[4].split(",")] if len(sys.argv) > 4 else [42, 2]
src = mq.Src(Path.home() / "Strata-data/mtp")
gg = mq.Ggml(mq.default_ggml_lib())
nc = np.array([len(cal.by_e[e][0]) for e in range(512)])
nh = np.array([len(ho.by_e[e][0]) for e in range(512)])
print(f"cal {len(cal.x)} steps, ho {len(ho.x)} steps; routes per expert cal median {np.median(nc):.0f} "
      f"(p10 {np.percentile(nc, 10):.0f}, p90 {np.percentile(nc, 90):.0f}), unused cal {int((nc == 0).sum())} ho {int((nh == 0).sum())}")
# a sample spread over the calibration routing ranks, every expert with held-out routes
order = [e for e in np.argsort(-nc) if nh[e] >= 8]
pick = [order[int(i)] for i in np.linspace(0, len(order) - 1, ne)]
print("experts", pick, "cal routes", [int(nc[e]) for e in pick], "ho routes", [int(nh[e]) for e in pick])


def out(g, u, d, X, w):
    return ((G.silu(X @ g.T) * (X @ u.T)) @ d.T) * w[:, None]


settings = [("rtn", None), ("rtn-imat", None), ("gptq s.1", (0.1, 0.0, False)), ("gptq s.3", (0.3, 0.0, False)),
            ("gptq s.3 b.1", (0.3, 0.1, False)), ("gptq s.3 ao", (0.3, 0.0, True)), ("gptq s.5 b.1 ao", (0.5, 0.1, True)),
            ("gptq s.3 b.1 ao", (0.3, 0.1, True))]
for t in types:
    err = {s: 0.0 for s, _ in settings}
    errc = {s: 0.0 for s, _ in settings}
    ref2 = ref2c = 0.0
    t0 = time.time()
    for e in pick:
        g, u, d = src.expert(e)
        Xc, wc = cal.of(e)
        Xh, wh = ho.of(e)
        ref = out(g, u, d, Xh, wh)
        refc = out(g, u, d, Xc, wc)
        ref2 += float((ref ** 2).sum()); ref2c += float((refc ** 2).sum())
        imp = ((Xc * wc[:, None]) ** 2).sum(0)
        imp = 0.95 * imp / max(imp.mean(), 1e-30) + 0.05
        h = G.silu(Xc @ g.T) * (Xc @ u.T)
        impd = ((h * wc[:, None]) ** 2).sum(0)
        impd = 0.95 * impd / max(impd.mean(), 1e-30) + 0.05
        for s, cfg in settings:
            if cfg is None:
                im, imd = (None, None) if s == "rtn" else (imp, impd)
                q = (lambda W, i, n: mq.dq_q2_0(mq.q2_0(W, i), n)) if t == 42 else (lambda W, i, n: dequant(t, gg.quantize(t, W, i), n))
                gq, uq, dq = q(g, im, 2560), q(u, im, 2560), q(d, imd, 640)
            else:
                sh, beta, ao = cfg
                pg, pu, pd, _ = G.expert(g, u, d, Xc, wc, t, t, sh, cal.glob, beta, 0.01, ao)
                gq, uq, dq = dequant(t, pg, 2560), dequant(t, pu, 2560), dequant(t, pd, 640)
            err[s] += float(((out(gq, uq, dq, Xh, wh) - ref) ** 2).sum())
            errc[s] += float(((out(gq, uq, dq, Xc, wc) - refc) ** 2).sum())
    print(f"\ntype {mq.NAMES.get(t, t)} over {len(pick)} experts ({time.time() - t0:.0f} s): route-weighted output rel err")
    for s, _ in settings:
        print(f"  {s:18s} held-out {np.sqrt(err[s] / ref2):.4f}   calibration {np.sqrt(errc[s] / ref2c):.4f}")
