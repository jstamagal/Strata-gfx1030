"""tools/mtp_adapt_probe.py - can a change on the MoE side of the MTP drafter move its acceptance against THIS target?

A CPU feasibility probe before any GPU training: an adapter dy = f(mixed) is added to the drafter's MoE + shared output
y (recorded, STRATA_MTP_CAPTURE), and trained with cross-entropy on the token the target engine emitted, through the
fixed rest of the step (residual write, final mixer, draft head; tools/mtp_qat.py's Replay).  f is a low-rank linear
map (--rank) or a small SiLU MLP (--mlp); the last layer starts at zero, so epoch 0 is the recorded drafter.
Everything upstream of the MoE input (attention, projections) stays as recorded: whatever the adapter cannot fix from
there, LoRA on the routed experts cannot fix either, except for its routing-dependence.

Data discipline: --train must not share capture dirs or requests with --eval (request signatures, as mtp_qat.py);
every --val-every'th train request is validation (picks the epoch); --eval is scored once per epoch for the report
only, never for selection.  --insample trains on the eval caps themselves (a capacity bound, not a result).

    python tools/mtp_adapt_probe.py --train CAP[,CAP] --eval CAP[,CAP] [--rank 64 | --mlp 1024] [--epochs 4]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_quant as mq  # noqa: E402
import mtp_score as ms  # noqa: E402
from mtp_qat import Replay  # noqa: E402

H, HC = 2560, 4


def load(cap_dir: str, dmap: np.ndarray, max_steps: int, seed: int):
    with contextlib.redirect_stdout(io.StringIO()):
        c = ms.Cap([cap_dir], off=2)
    n = len(c)
    rows = np.arange(n)
    if max_steps and n > max_steps:
        rows = np.sort(np.random.default_rng(seed).choice(n, max_steps, replace=False))
    tgt = np.where(c.target[rows] >= 0, dmap[np.clip(c.target[rows], 0, None)], -1)
    req = np.array([c.rows[i][6] for i in rows])
    f = {k: torch.from_numpy(c.field(rows, k)) for k in ("mixed", "R", "inj", "y")}
    return {"f": f, "tgt": torch.from_numpy(tgt.astype(np.int64)), "tid": c.target[rows], "depth": c.depth[rows],
            "pc": c.pc[rows], "req": req, "n": len(rows), "name": Path(cap_dir).name}


class Adapter(torch.nn.Module):
    def __init__(self, rank: int, mlp: int):
        super().__init__()
        if mlp:
            self.a, self.b = torch.nn.Linear(H, mlp), torch.nn.Linear(mlp, H)
            self.act = torch.nn.SiLU()
        else:
            self.a, self.b = torch.nn.Linear(H, rank, bias=False), torch.nn.Linear(rank, H, bias=False)
            self.act = torch.nn.Identity()
        torch.nn.init.zeros_(self.b.weight)
        if self.b.bias is not None:
            torch.nn.init.zeros_(self.b.bias)

    def forward(self, x):
        xn = x / torch.sqrt((x * x).mean(dim=1, keepdim=True) + 1e-6)
        return self.b(self.act(self.a(xn)))


def step_logp(rp, ad, f, idx):
    y = f["y"][idx]
    if ad is not None:
        y = y + ad(f["mixed"][idx])
    return rp.logp(f["R"][idx], f["inj"][idx], y)


@torch.no_grad()
def evaluate(rp, ad, d, vocab, gates=(0.4, 0.5, 0.7), max_chain=8, bs=512):
    top = np.empty(d["n"], np.int64); conf = np.empty(d["n"], np.float32); nll = []
    for s in range(0, d["n"], bs):
        idx = torch.arange(s, min(s + bs, d["n"]))
        lp = step_logp(rp, ad, d["f"], idx)
        m, t = lp.max(dim=1)
        top[s: s + len(idx)] = vocab[t.numpy()]; conf[s: s + len(idx)] = m.exp().numpy()
        ok = d["tgt"][idx] >= 0
        if ok.any():
            nll.append(-lp[ok].gather(1, d["tgt"][idx][ok][:, None]).sum().item())
    hit = top == d["tid"]
    okm = d["tid"] >= 0
    out = {"accept": float(hit[okm].mean()), "nll": sum(nll) / max(int((d["tgt"] >= 0).sum()), 1)}
    for g in gates:
        ak = []
        for k in range(max_chain):
            sel = (d["depth"] == k) & d["pc"] & okm
            if not sel.any():
                break
            ak.append(float((hit[sel] & (conf[sel] >= g)).mean()))
        out[f"EL@{g}"] = float(np.sum(np.cumprod(ak)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--mlp", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--max-train", type=int, default=40000)
    ap.add_argument("--max-eval", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--loss", default="ce", choices=["ce", "fix"],
                    help="ce: cross-entropy on every step; fix: cross-entropy only where the target is in the recorded "
                         "drafter's top --fix-k (the fixable misses and the hits), the rest held by --kl")
    ap.add_argument("--fix-k", type=int, default=5)
    ap.add_argument("--kl", type=float, default=0.0, help="weight of KL(p_recorded || p_new) on every step (holds calibration)")
    ap.add_argument("--insample", action="store_true", help="train on the eval caps (capacity bound; skips disjointness)")
    ap.add_argument("--src", default=str(Path.home() / "Strata-data/mtp"))
    ap.add_argument("--rt", default=str(Path.home() / "Strata-data/mtp/rt"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    t0 = time.time()
    train_dirs = [Path(p) for p in a.train.split(",")]
    eval_dirs = [Path(p) for p in a.eval.split(",")]
    if not a.insample:
        ms.check_disjoint(train_dirs, {"--eval": eval_dirs})
    src = mq.Src(Path(a.src))
    vocab_path = Path(ms.__file__).resolve().parents[1] / "data/draft_vocab_en.bin"
    head_gguf = Path.home() / "Strata-data/models/swift-abl-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf"
    with contextlib.redirect_stdout(io.StringIO()):
        fx = ms.Fixed(src, Path(a.rt), vocab_path, head_gguf, str(Path.home() / "inbox/agents/claude/mtpq/cache"))
    rp = Replay(fx, torch.device("cpu"))
    vocab = fx.vocab.astype(np.int64)
    dmap = np.full(1 << 20, -1, np.int64)   # token id -> draft-vocab row (-1: not draftable)
    dmap[vocab] = np.arange(len(vocab))
    evs = [load(str(d), dmap, a.max_eval, 1) for d in eval_dirs]
    trs = evs if a.insample else [load(str(d), dmap, a.max_train // len(train_dirs), 2) for d in train_dirs]
    # train / validation by request
    tr_f = {k: torch.cat([d["f"][k] for d in trs]) for k in ("mixed", "R", "inj", "y")}
    tr_t = torch.cat([d["tgt"] for d in trs])
    req = np.concatenate([d["req"] + 100000 * i for i, d in enumerate(trs)])
    ureq = np.unique(req)
    vreq = set(ureq[::a.val_every]) if not a.insample else set()
    isval = np.array([r in vreq for r in req])
    tr_idx = np.where(~isval & (tr_t.numpy() >= 0))[0]
    va_idx = np.where(isval & (tr_t.numpy() >= 0))[0]
    print(f"train {len(tr_idx)} steps, val {len(va_idx)} ({len(vreq)} of {len(ureq)} requests), eval "
          + ", ".join(f"{d['name']} {d['n']}" for d in evs) + f" ({time.time() - t0:.0f} s)", flush=True)
    ad = Adapter(a.rank, a.mlp)
    npar = sum(p.numel() for p in ad.parameters())
    print(f"adapter: {'mlp ' + str(a.mlp) if a.mlp else 'rank ' + str(a.rank)}, {npar / 1e6:.2f} M parameters", flush=True)
    opt = torch.optim.AdamW(ad.parameters(), lr=a.lr, weight_decay=a.wd)

    tr_tid = np.concatenate([d["tid"] for d in trs])
    fixable = torch.ones(len(tr_t), dtype=torch.bool)
    if a.loss == "fix":   # the recorded drafter's top-k membership of the target, once
        with torch.no_grad():
            for s0 in range(0, len(tr_t), 512):
                idx = torch.arange(s0, min(s0 + 512, len(tr_t)))
                lp0 = step_logp(rp, None, tr_f, idx)
                tk = lp0.topk(a.fix_k, dim=1).indices
                fixable[idx] = (tk == tr_t[idx].clamp(min=0)[:, None]).any(dim=1) & (tr_t[idx] >= 0)
        print(f"fixable (target in the recorded top {a.fix_k}): {float(fixable[torch.from_numpy(tr_idx)].float().mean()):.3f} of train steps", flush=True)

    def val_gated(g=0.7):
        with torch.no_grad():
            hit = 0
            for s0 in range(0, len(va_idx), 512):
                idx = torch.from_numpy(va_idx[s0: s0 + 512])
                m, t = step_logp(rp, ad, tr_f, idx).max(dim=1)
                hit += int(((t == tr_t[idx]) & (m.exp() >= g)).sum())
            return hit / max(len(va_idx), 1)

    def val_nll():
        with torch.no_grad():
            tot = 0.0
            for s in range(0, len(va_idx), 512):
                idx = torch.from_numpy(va_idx[s: s + 512])
                tot += torch.nn.functional.nll_loss(step_logp(rp, ad, tr_f, idx), tr_t[idx], reduction="sum").item()
            return tot / max(len(va_idx), 1)

    def report(ep):
        line = [f"epoch {ep}: val nll {val_nll():.4f} gated hits@0.7 {val_gated():.4f}" if len(va_idx) else f"epoch {ep}:"]
        res = {}
        for d in evs:
            r = evaluate(rp, ad, d, vocab)
            res[d["name"]] = r
            line.append(f"{d['name']} accept {r['accept']:.4f} nll {r['nll']:.3f} E[L] @0.4 {r['EL@0.4']:.3f} @0.5 {r['EL@0.5']:.3f} @0.7 {r['EL@0.7']:.3f}")
        print(" | ".join(line) + f" ({time.time() - t0:.0f} s)", flush=True)
        return res

    base = report(0)
    best = (-val_gated() if len(va_idx) else 0.0, 0, base)
    for ep in range(1, a.epochs + 1):
        perm = np.random.default_rng(ep).permutation(tr_idx)
        tl, nb = 0.0, 0
        for s in range(0, len(perm), a.batch):
            idx = torch.from_numpy(perm[s: s + a.batch])
            lp = step_logp(rp, ad, tr_f, idx)
            fx_ = fixable[idx]
            loss = (torch.nn.functional.nll_loss(lp[fx_], tr_t[idx][fx_], reduction="sum") / len(idx)) if fx_.any() else lp.sum() * 0
            if a.kl > 0:
                with torch.no_grad():
                    lp0 = step_logp(rp, None, tr_f, idx)
                loss = loss + a.kl * (lp0.exp() * (lp0 - lp)).sum(dim=1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item(); nb += 1
        print(f"  train nll {tl / max(nb, 1):.4f}", flush=True)
        res = report(ep)
        v = -val_gated() if len(va_idx) else -ep
        if v < best[0]:
            best = (v, ep, res)
    print(f"best epoch by validation gated hits @0.7: {best[1]}")
    for name, r in best[2].items():
        b = base[name]
        print(f"  {name}: E[L] vs recorded drafter " + "  ".join(
            f"@{g} {r[f'EL@{g}']:.3f} ({(r[f'EL@{g}'] / b[f'EL@{g}'] - 1) * 100:+.1f}%)" for g in (0.4, 0.5, 0.7))
              + f"  accept {b['accept']:.4f} -> {r['accept']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
