"""feasibility probe for the training tier: a low-rank residual correction on the drafter's head input
(s' = s + U V^T s, plus a logit bias over the draft vocabulary), trained on captured steps against the verifier's
emitted tokens, the main model and its head frozen.  Train on CAP_TRAIN, report held-out CAP_TEST.
usage: head_adapter.py CAP_TRAIN CAP_TEST [rank] [epochs] [lr] [wd]"""
import sys
import time

sys.path.insert(0, "/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/tools")
from pathlib import Path

import numpy as np

import mtp_quant as mq
import mtp_score as ms

H = 2560
tr_dir, te_dir = sys.argv[1], sys.argv[2]
rank = int(sys.argv[3]) if len(sys.argv) > 3 else 8
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 6
lr = float(sys.argv[5]) if len(sys.argv) > 5 else 2e-3
wd = float(sys.argv[6]) if len(sys.argv) > 6 else 1e-4
src = mq.Src(Path.home() / "Strata-data/mtp")
fx = ms.Fixed(src, Path.home() / "Strata-data/mtp/rt", Path(ms.__file__).resolve().parents[1] / "data/draft_vocab_en.bin",
              Path.home() / "Strata-data/models/swift-abl-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf",
              str(Path.home() / "inbox/agents/claude/mtpq/cache"))
head = np.asarray(fx.head, dtype=np.float32)   # [V, H]
pos = {int(t): i for i, t in enumerate(fx.vocab)}


def load(d):
    cap = ms.Cap([d])
    ok = (cap.target >= 0)
    ti = np.array([pos.get(int(t), -1) for t in cap.target])
    sel = np.nonzero(ok & cap.pc & (ti >= 0))[0]
    S = cap.field(sel, "sample")
    return cap, sel, S, ti[sel], cap.depth[sel]


def forward(S, U, V, b):
    Z = S @ V
    S2 = S + Z @ U.T
    L = S2 @ head.T + b
    return Z, S2, L


def evaluate(S, t, dep, U, V, b, min_p=0.7):
    hit = np.zeros(len(t), bool); ghit = np.zeros(len(t), bool)
    for i in range(0, len(t), 512):
        _, _, L = forward(S[i: i + 512], U, V, b)
        m = L.max(axis=1, keepdims=True); p = np.exp(L - m); z = p.sum(axis=1)
        top = L.argmax(axis=1)
        hit[i: i + 512] = top == t[i: i + 512]
        ghit[i: i + 512] = hit[i: i + 512] & (1.0 / z >= min_p)
    md = int(dep.max()) + 1
    a = [hit[dep == k].mean() if (dep == k).any() else 0 for k in range(md)]
    g = [ghit[dep == k].mean() if (dep == k).any() else 0 for k in range(md)]
    return hit.mean(), ghit.mean(), float(np.sum(np.cumprod(a))), float(np.sum(np.cumprod(g)))


_, _, Str, ttr, dtr = load(tr_dir)
_, _, Ste, tte, dte = load(te_dir)
print(f"train {len(ttr)} prefix-correct steps, test {len(tte)}; rank {rank}, epochs {epochs}, lr {lr}, wd {wd}", flush=True)
rng = np.random.default_rng(0)
U = np.zeros((H, rank), np.float32)
V = (rng.standard_normal((H, rank)) / np.sqrt(H)).astype(np.float32)
b = np.zeros(head.shape[0], np.float32)
P = [U, V, b]
mom = [np.zeros_like(x) for x in P]; vel = [np.zeros_like(x) for x in P]
r0 = evaluate(Ste, tte, dte, U, V, b)
print(f"before: test acc {r0[0]:.4f} gated {r0[1]:.4f} E[L] {r0[2]:.3f} gated E[L] {r0[3]:.3f}", flush=True)
step = 0
t0 = time.time()
for ep in range(epochs):
    order = rng.permutation(len(ttr))
    tot = 0.0
    for i in range(0, len(order), 128):
        idx = order[i: i + 128]
        S, t = Str[idx], ttr[idx]
        Z, S2, L = forward(S, U, V, b)
        L -= L.max(axis=1, keepdims=True)
        p = np.exp(L); p /= p.sum(axis=1, keepdims=True)
        tot += float(-np.log(p[np.arange(len(t)), t] + 1e-30).sum())
        G = p; G[np.arange(len(t)), t] -= 1.0; G /= len(t)
        dS2 = G @ head
        grads = [dS2.T @ Z, S.T @ (dS2 @ U), G.sum(axis=0)]
        step += 1
        for k, (x, g) in enumerate(zip(P, grads)):
            mom[k] = 0.9 * mom[k] + 0.1 * g; vel[k] = 0.999 * vel[k] + 0.001 * g * g
            mh = mom[k] / (1 - 0.9 ** step); vh = vel[k] / (1 - 0.999 ** step)
            x -= lr * (mh / (np.sqrt(vh) + 1e-8) + wd * x)
    r = evaluate(Ste, tte, dte, U, V, b)
    rt = evaluate(Str[:2000], ttr[:2000], dtr[:2000], U, V, b)
    print(f"epoch {ep + 1}: train CE {tot / len(ttr):.4f} train acc {rt[0]:.4f} | test acc {r[0]:.4f} gated {r[1]:.4f} "
          f"E[L] {r[2]:.3f} gated E[L] {r[3]:.3f} ({time.time() - t0:.0f} s)", flush=True)
