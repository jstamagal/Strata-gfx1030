"""verify-tree probe: where the drafter's top-1 is rejected (prefix-correct steps), how often its top-2 is the
verifier's token, per chain depth and per top-1 probability bucket, for the live S2 drafter and BF16 experts.
usage: top2.py CAP[,CAP] [variant,...]"""
import sys
sys.path.insert(0, "/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/tools")
from pathlib import Path

import numpy as np

import mtp_quant as mq
import mtp_score as ms

caps = sys.argv[1].split(",")
names = sys.argv[2].split(",") if len(sys.argv) > 2 else ["rt:" + str(Path.home() / "Strata-data/mtp/rt"), "bf16"]
src = mq.Src(Path.home() / "Strata-data/mtp")
cap = ms.Cap(caps)
fx = ms.Fixed(src, Path.home() / "Strata-data/mtp/rt", Path(ms.__file__).resolve().parents[1] / "data/draft_vocab_en.bin",
              Path.home() / "Strata-data/models/swift-abl-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf",
              str(Path.home() / "inbox/agents/claude/mtpq/cache"))
gg = mq.Ggml(mq.default_ggml_lib())
variants = [ms.Variant(v, src, gg) for v in names]
n = len(cap); idx = np.arange(n)
mixed, ids, w = cap.field(idx, "mixed"), cap.field(idx, "ids"), cap.field(idx, "w")
ys = ms.moe(cap, idx, variants, mixed, ids, w, progress=False)
sh = fx.shared(mixed)
pos = {int(t): i for i, t in enumerate(fx.vocab)}
tgt = cap.target
ti = np.array([pos.get(int(t), -1) for t in tgt])
sel_base = cap.pc & (tgt >= 0)
for vi, v in enumerate(names):
    t1 = np.zeros(n, np.int64); t2 = np.zeros(n, np.int64); p1 = np.zeros(n); p2 = np.zeros(n)
    for s0 in range(0, n, 256):
        ii = idx[s0: s0 + 256]
        R, inj = cap.field(ii, "R"), cap.field(ii, "inj")
        _, _, lg, m, lz, _ = ms.draft_of(fx, R, inj, ys[vi, ii] + sh[ii])
        top2 = np.argpartition(-lg, 2, axis=1)[:, :2]
        a, b = top2[:, 0], top2[:, 1]
        la, lb = lg[np.arange(len(ii)), a], lg[np.arange(len(ii)), b]
        swap = lb > la
        a2 = np.where(swap, b, a); b2 = np.where(swap, a, b)
        t1[ii], t2[ii] = a2, b2
        p1[ii] = np.exp(np.maximum(la, lb) - m - lz); p2[ii] = np.exp(np.minimum(la, lb) - m - lz)
    rej = sel_base & (t1 != ti)
    hit2 = rej & (t2 == ti)
    print(f"\n{v} on {sys.argv[1]}: prefix-correct steps {int(sel_base.sum())}, top-1 accepted {int((sel_base & (t1 == ti)).sum())}, "
          f"rejected {int(rej.sum())} (of which the target is outside the draft vocabulary: {int((rej & (ti < 0)).sum())})")
    print(f"  all depths: P(top-2 == target | top-1 rejected) = {hit2.sum() / max(rej.sum(), 1):.3f}, mean top-2 prob on those "
          f"steps {p2[rej].mean():.3f}, mean top-1 prob {p1[rej].mean():.3f}")
    for d in range(int(cap.depth.max()) + 1):
        r = rej & (cap.depth == d)
        if r.sum() == 0:
            continue
        print(f"  depth {d}: rejected {int(r.sum()):4d}  P(top-2 hit) {hit2[r].sum() / r.sum():.3f}  mean p2 {p2[r].mean():.3f}")
    for lo, hi in ((0, 0.4), (0.4, 0.7), (0.7, 1.01)):
        r = rej & (p1 >= lo) & (p1 < hi)
        if r.sum() == 0:
            continue
        print(f"  top-1 prob [{lo:.1f}, {min(hi, 1):.1f}): rejected {int(r.sum()):4d}  P(top-2 hit) {hit2[r].sum() / r.sum():.3f}  "
              f"mean p2 {p2[r].mean():.3f}")
