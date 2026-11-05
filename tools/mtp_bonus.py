"""tools/mtp_bonus.py - the pipelined loop's bonus guess (B's row 0) on recorded drafter chains: how often the
drafter's runner-ups hold the token its top-1 missed, and what a second row-0 candidate would net.

The pipelined loop sizes A from the chain's outputs (t_rule: drafts while p >= --spec-min-p, up to the cap) and takes
B's row 0 from the next output, oc[A.T-1], whatever its probability (make_b).  A "bonus-root miss" is A accepted whole
(every one of A's drafts right) and that guess wrong.  On a capture (STRATA_MTP_CAPTURE) every chain is a run of
records with consecutive cells; the bonus step of a chain is its first output under the threshold (or the one at the
cap), counted when every earlier output was right.  Top-1 and its probability are the GPU's own (the record header);
the runner-ups come from the exact draft head over the record's final hidden state (`sample`), which is what the
proxy pick's exact rescore holds for every row within 5 logits of the best.

    python tools/mtp_bonus.py --cap DIR[,DIR] [--min-p 0.7] [--cap-a 8] [--max-steps 0] [--miss-ms 8.4]
        [--row-ms 0.85] [--out JSON]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_quant as mq  # noqa: E402
import mtp_score as ms  # noqa: E402

BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def bonus_steps(c, min_p, cap_a):
    """indices of chain bonus steps (A accepted whole before them) and their depth"""
    out, dep = [], []
    n = len(c)
    i = 0
    while i < n:
        j = i + 1
        while j < n and c.depth[j] == c.depth[j - 1] + 1:
            j += 1
        pr = c.gpu_prob[i:j]
        avail = j - i
        T = 1
        while T < cap_a and T - 1 < avail and pr[T - 1] >= min_p:
            T += 1
        T = max(1, min(T, 1 + avail))
        base = T - 1
        if base < avail:
            k = i + base
            ok = c.target[k] >= 0 and all(c.gpu_out[i + m] == c.target[i + m] for m in range(base))
            if ok:
                out.append(k); dep.append(base)
        i = j
    return np.array(out, np.int64), np.array(dep, np.int64)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap", required=True)
    ap.add_argument("--min-p", type=float, default=0.7)
    ap.add_argument("--cap-a", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--miss-ms", type=float, default=8.4, help="a bonus-root miss's lost overlap (cycle after a miss - after a hit)")
    ap.add_argument("--row-ms", default="0.85,1.65", help="an extra verify row's cost(s) in ms (one stage, both stages)")
    ap.add_argument("--src", default=str(Path.home() / "Strata-data/mtp"))
    ap.add_argument("--rt", default=str(Path.home() / "Strata-data/mtp/rt"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    row_ms = [float(x) for x in a.row_ms.split(",")]
    vocab_path = Path(ms.__file__).resolve().parents[1] / "data/draft_vocab_en.bin"
    head_gguf = Path.home() / "Strata-data/models/swift-abl-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf"
    with contextlib.redirect_stdout(io.StringIO()):
        fx = ms.Fixed(mq.Src(Path(a.src)), Path(a.rt), vocab_path, head_gguf, str(Path.home() / "inbox/agents/claude/mtpq/cache"))
    head = np.asarray(fx.head, np.float32)
    vocab = fx.vocab.astype(np.int64)
    res = {}
    for d in a.cap.split(","):
        with contextlib.redirect_stdout(io.StringIO()):
            c = ms.Cap([d], off=2, max_steps=a.max_steps)
        idx, dep = bonus_steps(c, a.min_p, a.cap_a)
        tgt, top1, p1 = c.target[idx], c.gpu_out[idx], c.gpu_prob[idx]
        # runner-ups from the exact head over the recorded final hidden state
        topk = np.empty((len(idx), 4), np.int64); pk = np.empty((len(idx), 4), np.float32)
        for s in range(0, len(idx), 512):
            sm = c.field(idx[s: s + 512], "sample")
            lg = sm @ head.T
            m = lg.max(axis=1, keepdims=True); e = np.exp(lg - m); e /= e.sum(axis=1, keepdims=True)
            o = np.argsort(-lg, axis=1)[:, :4]
            topk[s: s + 512] = vocab[o]; pk[s: s + 512] = np.take_along_axis(e, o, axis=1)
        # the GPU's top-1 is the exact head's top-1 on ~99.7% of steps; where they differ, runner-up = exact top-1
        r2 = np.where(topk[:, 0] == top1, topk[:, 1], topk[:, 0])
        r3 = np.where(topk[:, 0] == top1, topk[:, 2], topk[:, 1])
        r4 = np.where(topk[:, 0] == top1, topk[:, 3], topk[:, 2])
        p2 = np.where(topk[:, 0] == top1, pk[:, 1], pk[:, 0])
        hit = top1 == tgt
        miss = ~hit
        in2 = miss & (r2 == tgt); in3 = miss & (r3 == tgt); in4 = miss & (r4 == tgt)
        name = Path(d).name
        N = len(idx)
        print(f"\n== {name}: {len(c)} records, {N} bonus steps (A whole before them), top-1 wrong on {int(miss.sum())} "
              f"({miss.mean():.3f}); of the misses the true token is runner-up 2: {in2.sum() / max(miss.sum(), 1):.3f}, "
              f"in top-3: {(in2 | in3).sum() / max(miss.sum(), 1):.3f}, in top-4: {(in2 | in3 | in4).sum() / max(miss.sum(), 1):.3f}")
        print(f"   bonus step depth (A.T-1) histogram: {np.bincount(dep, minlength=8).tolist()}; exact head top-1 == GPU top-1 on {np.mean(topk[:, 0] == top1):.4f}")
        print(f"   {'p1 bin':12s} {'steps':>6s} {'miss':>6s} {'miss%':>6s} {'@2|miss':>8s} {'@<=3|miss':>9s} {'@<=4|miss':>9s}  mean p2")
        bins = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            sel = (p1 >= lo) & (p1 < hi)
            mm = miss & sel
            b = {"lo": lo, "hi": min(hi, 1.0), "steps": int(sel.sum()), "miss": int(mm.sum()), "in2": int((in2 & sel).sum()),
                 "in3": int(((in2 | in3) & sel).sum()), "in4": int(((in2 | in3 | in4) & sel).sum())}
            bins.append(b)
            print(f"   [{lo:.1f},{min(hi, 1.0):.1f}) {b['steps']:6d} {b['miss']:6d} {b['miss'] / max(b['steps'], 1):6.3f} "
                  f"{b['in2'] / max(b['miss'], 1):8.3f} {b['in3'] / max(b['miss'], 1):9.3f} {b['in4'] / max(b['miss'], 1):9.3f}  "
                  f"{float(p2[sel].mean()) if sel.any() else 0:.3f}")
        print(f"   rule 'carry runner-up 2 as a second row-0 candidate when p1 < x' (no hit is spoiled: an added row);"
              f" net ms per 1000 bonus steps = {a.miss_ms} x corrections - row cost x carried")
        print(f"   also 'swap to runner-up 2 when p1 < x' (no extra row): net = {a.miss_ms} x (corrections - spoiled hits)")
        rules = []
        for x in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01):
            sel = p1 < x
            carried, corr, spoil = int(sel.sum()), int((in2 & sel).sum()), int((hit & sel & False).sum())
            swap_spoil = int((hit & sel).sum())
            nets = {f"{r}": (a.miss_ms * corr - r * carried) / max(N, 1) * 1000 for r in row_ms}
            swap = a.miss_ms * (corr - swap_spoil) / max(N, 1) * 1000
            rules.append({"x": x, "carried": carried, "corrections": corr, "corrections_of_misses": corr / max(int(miss.sum()), 1),
                          "net_ms_per_1000": nets, "swap_net_ms_per_1000": swap, "swap_spoiled": swap_spoil})
            print(f"   p1 < {min(x, 1.0):.1f}: carried {carried / max(N, 1):.3f} of bonus steps, corrects {corr} "
                  f"({corr / max(int(miss.sum()), 1):.3f} of misses); net " + ", ".join(f"{v:+.0f} ms @ {k} ms/row" for k, v in nets.items())
                  + f";  swap: spoils {swap_spoil}, net {swap:+.0f} ms")
        # the margin rule: carry when the runner-up is itself likely
        for y in (0.05, 0.1, 0.2, 0.3):
            sel = p2 >= y
            carried, corr = int(sel.sum()), int((in2 & sel).sum())
            nets = ", ".join(f"{(a.miss_ms * corr - r * carried) / max(N, 1) * 1000:+.0f} ms @ {r} ms/row" for r in row_ms)
            print(f"   p2 >= {y:.2f}: carried {carried / max(N, 1):.3f}, corrects {corr} ({corr / max(int(miss.sum()), 1):.3f} of misses); net {nets}")
        res[name] = {"records": len(c), "bonus_steps": N, "miss": int(miss.sum()), "in2": int(in2.sum()),
                     "in3": int((in2 | in3).sum()), "in4": int((in2 | in3 | in4).sum()), "bins": bins, "rules": rules,
                     "depth_hist": np.bincount(dep, minlength=8).tolist()}
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
