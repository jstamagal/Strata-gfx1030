"""tools/mtp_qat.py - quantization-aware tuning of the MTP drafter's S2 (Q2_0) expert scales against the BF16 drafter.

The codes of an S2 build stay as they are; every 64-block's fp16 scale d becomes d0 * (1 + delta), and delta is trained
so the S2 drafter's draft distribution matches the BF16 drafter's, KL(p_bf16 || p_s2) over the draft vocabulary, on
recorded drafter steps (STRATA_MTP_CAPTURE).  The replay from the MoE onward is tools/mtp_score.py's: routed experts
at the recorded routing, the shared expert, the residual write, the final mixer, the draft head - all fixed but the
scales.  The teacher (BF16 experts) needs no label: every recorded step is a training example.

Data discipline: --train must not share capture dirs or requests with the base build's GPTQ calibration set (read
from its quant.json) or with --test; a slice of --train's requests (--val-every) is the validation set that picks
the epoch; --test is scored once at the end and never steers anything.  The result is a new runtime dir: the base
build's codes with the tuned scales (fp16), its dense.bin / draft_vocab.bin as they are.

    python tools/mtp_qat.py --train CAP[,CAP] --base RT_S2 --out NEW_RT [--test CAP[,CAP]] [--experts all|hot:N]
        [--epochs 6] [--batch 256] [--lr 2e-3] [--wd 1e-2] [--max-steps 0] [--device cpu|cuda]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_quant as mq  # noqa: E402
import mtp_score as ms  # noqa: E402

H, FF, NE, HC, K = 2560, 640, 512, 4, 10
TOK_DT = np.dtype([("cell", "<i8"), ("tok", "<i4"), ("req", "<i4")])


# ------------------------------------------------------------------------------------------------ S2 blob <-> codes
def s2_codes_scales(blob: np.ndarray):
    """cpu::BLOB -> [(codes int8 in {-1, 0, 1, 2}, scales float32 per 64-block)] for gate [FF, H], up [FF, H], down [H, FF]"""
    out = []
    for rows, n in zip(mq.s2_unblob(blob), (H, H, FF)):
        b = rows.reshape(-1, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32).reshape(rows.shape[0], n // 64)
        qs = b[:, 2:]
        c = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(rows.shape[0], n).astype(np.int8) - 1
        out.append((c, d))
    return out


def s2_blob_from(codes_scales) -> bytes:
    rows_out = []
    for c, d in codes_scales:
        r, n = c.shape
        u = (c.astype(np.int16) + 1).astype(np.uint8).reshape(-1, 16, 4)
        qs = (u[:, :, 0] | (u[:, :, 1] << 2) | (u[:, :, 2] << 4) | (u[:, :, 3] << 6)).astype(np.uint8)
        d16 = d.astype(np.float16).reshape(-1, 1).view(np.uint8).reshape(-1, 2)
        rows_out.append(np.concatenate([d16, qs], axis=1).reshape(r, -1))
    return mq.s2_blob(*rows_out)


# ------------------------------------------------------------------------------------------------ torch pieces
def deq(c, s):
    r, n = c.shape
    return (c.view(r, n // 64, 64).to(s.dtype) * s[:, :, None]).view(r, n)


class QMat(torch.autograd.Function):
    """x @ W^T, W = codes * per-64-block scale; W is rebuilt in backward instead of saved (500 experts a batch)"""

    @staticmethod
    def forward(ctx, x, c, s):
        ctx.save_for_backward(x, c, s)
        return x @ deq(c, s).T

    @staticmethod
    def backward(ctx, gy):
        x, c, s = ctx.saved_tensors
        r, n = c.shape
        gx = gy @ deq(c, s) if ctx.needs_input_grad[0] else None
        gs = ((gy.T @ x).view(r, n // 64, 64) * c.view(r, n // 64, 64).to(gy.dtype)).sum(dim=2)
        return gx, None, gs


class Replay:
    """the fixed part of the drafter step after the MoE, in torch"""

    def __init__(self, fx: ms.Fixed, dev):
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=dev)
        self.sh_g, self.sh_u, self.sh_d, self.sh_gate = t(fx.sh_g), t(fx.sh_u), t(fx.sh_d), t(fx.sh_gate)
        self.mx_norm, self.mx_down, self.mx_up = t(fx.mx_norm), t(fx.mx_down), t(fx.mx_up)
        self.head = t(fx.head)   # [V, H] float32 (the f16 head values, exactly)

    def shared(self, x):
        h = torch.nn.functional.silu(x @ self.sh_g.T) * (x @ self.sh_u.T)
        return (h @ self.sh_d.T) * torch.sigmoid(x @ self.sh_gate)[:, None]

    @staticmethod
    def bf16r(x):   # round to bf16 and back (the mixer's GEMVs read bf16 inputs)
        return x.to(torch.bfloat16).to(torch.float32)

    def logp(self, R, inj, y):
        w = 2.0 * torch.sigmoid(inj / HC)
        R2 = R.view(-1, HC, H) + y[:, None, :] * w[:, :, None]
        rms = torch.sqrt((R2 * R2).mean(dim=2, keepdim=True) + 1e-6)
        xn = (R2 / rms).reshape(-1, HC * H) * self.mx_norm
        lo = torch.nn.functional.silu((self.bf16r(xn) @ self.mx_down.T) / HC)
        g = torch.sigmoid(self.bf16r(lo) @ self.mx_up.T)
        s = (xn * g).view(-1, HC, H).mean(dim=1)
        return torch.log_softmax(s @ self.head.T, dim=1)


# ------------------------------------------------------------------------------------------------ data discipline
def req_sigs(d: Path, n=256) -> dict:
    """{sha1 of a request's first n emitted tokens: (dir, req)} from tokens.bin - the same prompt run twice (greedy)
    emits the same tokens, so equal signatures mean the request is in both sets"""
    t = np.fromfile(d / "tokens.bin", dtype=TOK_DT)
    t = t[t["cell"] >= 0]
    out = {}
    for r in np.unique(t["req"]):
        x = t[t["req"] == r]
        x = x[np.argsort(x["cell"], kind="stable")]["tok"][:n]
        if len(x) >= 64:   # (the harness warm-up request emits 16 tokens and is the same in every set)
            out[hashlib.sha1(x.astype("<i4").tobytes()).hexdigest()] = (str(d), int(r))
    return out


def check_disjoint(train: list[Path], others: dict[str, list[Path]]):
    tr = {}
    for d in train:
        tr.update(req_sigs(d))
    for name, dirs in others.items():
        both = {str(p.resolve()) for p in train} & {str(p.resolve()) for p in dirs}
        if both:
            raise SystemExit(f"--train shares capture dirs with {name}: {sorted(both)}")
        hit = []
        for d in dirs:
            if not (d / "tokens.bin").exists():
                raise SystemExit(f"{name}: {d}/tokens.bin missing, cannot check disjointness")
            hit += [(tr[s], v) for s, v in req_sigs(d).items() if s in tr]
        if hit:
            raise SystemExit(f"--train shares {len(hit)} requests with {name}, e.g. {hit[:3]}")
        print(f"  disjoint from {name}: {len(tr)} train requests vs {', '.join(str(d) for d in dirs)}", flush=True)


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", default="", help="held-out caps, scored once at the end (never used for selection)")
    ap.add_argument("--base", required=True, help="an all-S2 runtime dir (its codes are kept)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=str(Path.home() / "Strata-data/mtp"))
    ap.add_argument("--experts", default="all", help="all | hot:N (the N most-routed experts of --train are tuned)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-2, help="decoupled decay of delta toward 0 (the base scales)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=10, help="every Nth request of --train is validation")
    ap.add_argument("--test-steps", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--allow-overlap", action="store_true", help="skip the disjointness checks (smoke tests only)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty: runtime dirs are never overwritten")
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    t0 = time.time()
    el = lambda: f"({time.time() - t0:.0f} s)"
    base = Path(a.base)
    assert not (base / "experts.txt").exists(), "--base wants an all-S2 rt dir"
    qb = json.loads((base / "quant.json").read_text()) if (base / "quant.json").exists() else {}
    calib = [Path(p) for p in (qb.get("gptq") or {}).get("cap", "").split(",") if p]
    train_dirs = [Path(p) for p in a.train.split(",")]
    test_dirs = [Path(p) for p in a.test.split(",") if p]
    if not a.allow_overlap:
        check_disjoint(train_dirs, {"the base's GPTQ calibration set": calib, "--test": test_dirs})

    src = mq.Src(Path(a.src))
    ex = np.memmap(base / "experts.bin", dtype=np.uint8, mode="r")
    vocab = Path(ms.__file__).resolve().parents[1] / "data/draft_vocab_en.bin"
    head_gguf = Path.home() / "Strata-data/models/swift-abl-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf"
    fx = ms.Fixed(src, base, vocab, head_gguf, str(Path.home() / "inbox/agents/claude/mtpq/cache"))
    rp = Replay(fx, dev)
    voc = torch.as_tensor(fx.vocab.astype(np.int64), device=dev)

    # steps: train / validation by request, test as given
    cap = ms.Cap([str(p) for p in train_dirs], max_steps=a.max_steps)
    keys = sorted({(r[0], r[6]) for r in cap.rows})
    vkeys = set(keys[a.val_every - 1:: a.val_every]) or {keys[-1]}
    is_val = np.array([(r[0], r[6]) in vkeys for r in cap.rows])
    sets = {"train": (cap, np.nonzero(~is_val)[0]), "val": (cap, np.nonzero(is_val)[0])}
    if test_dirs:
        tc = ms.Cap([str(p) for p in test_dirs], max_steps=a.test_steps)
        sets["test"] = (tc, np.arange(len(tc)))
    print("steps: " + ", ".join(f"{k} {len(i)}" for k, (_, i) in sets.items()) + f" ({len(keys)} train-cap requests, "
          f"{len(vkeys)} for validation) {el()}", flush=True)

    D = {}
    for name, (c, idx) in sets.items():
        n = len(idx)
        d = {"mixed": torch.empty((n, H), device=dev), "R": torch.empty((n, HC * H), device=dev),
             "inj": torch.empty((n, HC), device=dev), "w": torch.empty((n, K), device=dev)}
        ids = np.empty((n, K), np.int64)
        for s0 in range(0, n, 4096):
            ii = idx[s0: s0 + 4096]
            for k in ("mixed", "R", "inj", "w"):
                d[k][s0: s0 + len(ii)] = torch.as_tensor(c.field(ii, k), device=dev)
            ids[s0: s0 + len(ii)] = c.field(ii, "ids")
        d["ids_np"] = ids
        d["target"] = torch.as_tensor(c.target[idx], device=dev)
        D[name] = d
    print(f"fields on {dev} {el()}" + (f", {torch.cuda.memory_allocated() / 2**30:.1f} GiB" if dev.type == "cuda" else ""),
          flush=True)

    cnt = np.bincount(D["train"]["ids_np"].reshape(-1), minlength=NE)
    tuned = list(range(NE)) if a.experts == "all" else [int(e) for e in np.argsort(-cnt)[: int(a.experts.split(":")[1])]]
    tuned = sorted(e for e in tuned if cnt[e] > 0)
    tset = set(tuned)
    print(f"tuning {len(tuned)} experts ({cnt[tuned].sum() / max(cnt.sum(), 1):.3f} of the training routes)", flush=True)

    # per expert: gate+up codes [2FF, H] and down codes [H, FF] (int8), base scales, delta
    cgu, cd, sgu, sd, dgu, ddn = {}, {}, {}, {}, {}, {}
    for e in tuned:
        (g, gs), (u, us), (dn, ds) = s2_codes_scales(np.asarray(ex[e * mq.BLOB: (e + 1) * mq.BLOB]))
        cgu[e] = torch.as_tensor(np.concatenate([g, u]), device=dev); cd[e] = torch.as_tensor(dn, device=dev)
        sgu[e] = torch.as_tensor(np.concatenate([gs, us]), device=dev); sd[e] = torch.as_tensor(ds, device=dev)
        dgu[e] = torch.zeros_like(sgu[e], requires_grad=True); ddn[e] = torch.zeros_like(sd[e], requires_grad=True)
    params = [p for e in tuned for p in (dgu[e], ddn[e])]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)

    def student(e, x):
        gu = QMat.apply(x, cgu[e], sgu[e] * (1 + dgu[e]))
        h = torch.nn.functional.silu(gu[:, :FF]) * gu[:, FF:]
        return QMat.apply(h, cd[e], sd[e] * (1 + ddn[e]))

    def routes(ids_np):
        """(experts, [start, end) per expert, step rows, route slots) of a [n, K] routing, grouped by expert"""
        flat = ids_np.reshape(-1)
        order = np.argsort(flat, kind="stable")
        ue, st = np.unique(flat[order], return_index=True)
        en = np.append(st[1:], len(order))
        return ue, st, en, order // K, order % K

    # expert-major passes, once: the teacher's routed MoE output (BF16 experts) and the untuned experts' S2 output;
    # with the shared expert they are the fixed per-step parts of the teacher's and the student's residual write
    for d in D.values():
        d["yt"] = rp.shared(d["mixed"])
        d["ys"] = d["yt"].clone()
        d["rt"] = routes(d["ids_np"])
    with torch.no_grad():
        for e in range(NE):
            todo = [(d, np.searchsorted(d["rt"][0], e)) for d in D.values()]
            todo = [(d, j) for d, j in todo if j < len(d["rt"][0]) and d["rt"][0][j] == e]
            if not todo:
                continue
            wt = [torch.as_tensor(m, device=dev) for m in src.expert(e)]
            ws = None if e in tset else [torch.as_tensor(m, device=dev) for m in ms.s2_decode(np.asarray(ex[e * mq.BLOB: (e + 1) * mq.BLOB]))]
            for d, j in todo:
                ue, st, en, rr_all, kk_all = d["rt"]
                for c0 in range(st[j], en[j], 16384):
                    sl = slice(c0, min(en[j], c0 + 16384))
                    rr = torch.as_tensor(rr_all[sl], device=dev); kk = torch.as_tensor(kk_all[sl], device=dev)
                    x, wr = d["mixed"][rr], d["w"][rr, kk][:, None]
                    for key, W in (("yt", wt), ("ys", ws)):
                        if W is None:
                            continue
                        h = torch.nn.functional.silu(x @ W[0].T) * (x @ W[1].T)
                        d[key].index_add_(0, rr, wr * (h @ W[2].T))
    print(f"teacher / fixed-expert outputs for {sum(len(d['mixed']) for d in D.values())} steps {el()}", flush=True)

    def batch_logp(d, idx_np, grad):
        """(teacher logp, student logp) of the steps idx_np (numpy) of set d"""
        idx = torch.as_tensor(idx_np, device=dev)
        R, inj = d["R"][idx], d["inj"][idx]
        with torch.no_grad():
            lt = rp.logp(R, inj, d["yt"][idx])
        ue, st, en, rr_np, kk_np = routes(d["ids_np"][idx_np])
        x, w = d["mixed"][idx], d["w"][idx]
        rr_t = torch.as_tensor(rr_np, device=dev); kk_t = torch.as_tensor(kk_np, device=dev)
        parts, rows = [], []
        with torch.set_grad_enabled(grad):
            for e, s0, s1 in zip(ue.tolist(), st.tolist(), en.tolist()):
                if e not in tset:
                    continue
                rr, kk = rr_t[s0:s1], kk_t[s0:s1]
                parts.append(w[rr, kk][:, None] * student(e, x[rr])); rows.append(rr)
            y = d["ys"][idx]
            if parts:
                y = y.index_add(0, torch.cat(rows), torch.cat(parts))
            ls = rp.logp(R, inj, y)
        return lt, ls

    def evaluate(name):
        d = D[name]
        n = len(d["mixed"])
        kl = same = hs = ht = 0.0
        for s0 in range(0, n, a.batch):
            ii = np.arange(s0, min(n, s0 + a.batch))
            lt, ls = batch_logp(d, ii, False)
            kl += float((lt.exp() * (lt - ls)).sum())
            ts, tt = voc[ls.argmax(1)], voc[lt.argmax(1)]
            tg = d["target"][torch.as_tensor(ii, device=dev)]
            ok = tg >= 0
            same += float((ts == tt).sum()); hs += float(((ts == tg) & ok).sum()); ht += float(((tt == tg) & ok).sum())
        nt = max(int((d["target"] >= 0).sum()), 1)
        return {"kl": kl / n, "top_same": same / n, "accept": hs / nt, "accept_bf16": ht / nt}

    fmt = lambda r: f"KL {r['kl']:.5f}, top-1 = BF16 {r['top_same']:.4f}, accept {r['accept']:.4f} (BF16 {r['accept_bf16']:.4f})"
    r = evaluate("val")
    print(f"epoch 0: val {fmt(r)} {el()}", flush=True)
    log = [{"epoch": 0, "val": r}]
    best = (r["kl"], 0, [p.detach().clone() for p in params])
    rng = np.random.default_rng(0)
    ntr = len(D["train"]["mixed"])
    for ep in range(a.epochs):
        order = rng.permutation(ntr)
        tot = 0.0
        for b0 in range(0, ntr, a.batch):
            ii = np.sort(order[b0: b0 + a.batch])
            lt, ls = batch_logp(D["train"], ii, True)
            loss = (lt.exp() * (lt - ls)).sum(dim=1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(ii)
        r = evaluate("val")
        dl = torch.cat([p.detach().reshape(-1) for p in params])
        print(f"epoch {ep + 1}: train KL {tot / ntr:.5f} | val {fmt(r)}; |delta| mean {float(dl.abs().mean()):.4f} "
              f"max {float(dl.abs().max()):.3f} {el()}", flush=True)
        log.append({"epoch": ep + 1, "train_kl": tot / ntr, "val": r})
        if r["kl"] < best[0]:
            best = (r["kl"], ep + 1, [p.detach().clone() for p in params])
    with torch.no_grad():
        for p, b in zip(params, best[2]):
            p.copy_(b)
    print(f"kept epoch {best[1]} (val KL {best[0]:.5f})", flush=True)
    res = {"epochs": log, "kept_epoch": best[1]}
    if "test" in D:
        res["test"] = evaluate("test")
        d0 = {k: v for k, v in res["test"].items()}
        print(f"held-out test (scored once, never used for selection): {fmt(d0)} {el()}", flush=True)

    # the new runtime dir: base codes, tuned scales (fp16), the rest of the base dir as it is
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            if e in tset:
                gu = cgu[e].cpu().numpy(); s = (sgu[e] * (1 + dgu[e])).detach().cpu().numpy()
                dn = cd[e].cpu().numpy(); sdn = (sd[e] * (1 + ddn[e])).detach().cpu().numpy()
                f.write(s2_blob_from([(gu[:FF], s[:FF]), (gu[FF:], s[FF:]), (dn, sdn)]))
            else:
                f.write(bytes(ex[e * mq.BLOB: (e + 1) * mq.BLOB]))
    for fn in ("dense.bin", "dense.txt", "draft_vocab.bin"):
        shutil.copy2(base / fn, out / fn)
    (out / "quant.json").write_text(json.dumps({"experts": "s2", "qat": vars(a), "base_quant": qb, "tuned_experts": len(tuned),
                                                "result": res, "seconds": round(time.time() - t0, 1)}, indent=1))
    if dev.type == "cuda":
        print(f"peak device memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print(f"wrote {out} {el()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
