"""block-OBS GPTQ for IQ2_XXS gate/up vs importance-weighted RTN, on a few hot experts: output error on the
calibration routes (agent A) and on held-out routes (agent B)"""
import sys, time
sys.path.insert(0, "/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/tools")
from pathlib import Path
import numpy as np
import mtp_quant as mq, mtp_gptq as gp
from gguf_dq import dequant
src = mq.Src(Path.home() / "Strata-data/mtp"); gg = mq.Ggml(mq.default_ggml_lib())
im = dict(np.load("res/imat-agentA.npz"))
A = gp.Routes(["cap/agentA"]); Bv = gp.Routes(["cap/agentB"])
FF, H = 640, 2560
def imp(key, e, floor=0.05):
    allm = im[key].mean(axis=0); own = im[key][e]
    own = own / max(float(own.mean()), 1e-30) * float(allm.mean()) if own.sum() > 0 else allm
    return ((1 - floor) * own + floor * allm).astype(np.float32)
def qb(Wb, impb):
    p = gg.quantize(16, Wb, impb)
    return p, dequant(16, p, Wb.shape[1])
def out_err(g, u, d, Qg, Qu, Qd, X, w):
    ref = ((gp.silu(X @ g.T) * (X @ u.T)) @ d.T) * w[:, None]
    got = ((gp.silu(X @ Qg.T) * (X @ Qu.T)) @ Qd.T) * w[:, None]
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
cnt = sorted(((len(A.by_e[e][0]), e) for e in A.by_e), reverse=True)
for n_r, e in cnt[:3] + cnt[150:152]:
    g, u, d = src.expert(e); X, w = A.of(e)
    if e not in Bv.by_e: continue
    Xb, wb = Bv.of(e)
    t0 = time.time()
    ig = imp("gu", e)
    gq, uq = mq.quant_rows(gg, 16, g, ig), mq.quant_rows(gg, 16, u, ig)
    Qg, Qu = dequant(16, gq, H), dequant(16, uq, H)
    dq, _ = gp.expert_down(g, u, d, Qg, Qu, X, w, 42, 0.5, 0.01, True)
    Qd = dequant(42, dq, FF)
    r_rtn = (out_err(g, u, d, Qg, Qu, Qd, X, w), out_err(g, u, d, Qg, Qu, Qd, Xb, wb))
    t1 = time.time()
    pg, pu, pd, _ = gp.expert_vq(g, u, d, X, w, qb, 42, 0.5, A.glob, 0.1, 0.01, True)
    Qg2, Qu2, Qd2 = dequant(16, pg, H), dequant(16, pu, H), dequant(42, pd, FF)
    r_vq = (out_err(g, u, d, Qg2, Qu2, Qd2, X, w), out_err(g, u, d, Qg2, Qu2, Qd2, Xb, wb))
    print(f"expert {e:3d} routes A {n_r:5d} B {len(Xb):5d}: RTN-iq2 calib {r_rtn[0]:.3f} held-out {r_rtn[1]:.3f} ({t1-t0:.1f} s) | "
          f"GPTQ-vq calib {r_vq[0]:.3f} held-out {r_vq[1]:.3f} ({time.time()-t1:.1f} s)", flush=True)
