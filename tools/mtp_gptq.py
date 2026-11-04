"""tools/mtp_gptq.py - GPTQ (Frantar et al., 2022) for the MTP drafter's routed experts, with each expert's own input
second moments taken from the drafter's recorded MoE steps (STRATA_MTP_CAPTURE, strata/kernels/mtp_experts.hpp).

The scalar block formats the engine runs: Q2_0 (64-blocks, {-1, 0, 1, 2} x d, the S2 blob's and native Q2_0's),
Q4_0 (32-blocks, -8..7 x d), Q8_0 (32-blocks, -127..127 x d).  Gate and up share one Hessian (the MoE input, route
weight^2 weighted); down's is the expert's hidden activation through the already-quantized gate and up.  A group's
scale is chosen when GPTQ reaches it, on the error-compensated weights, by the importance-weighted search mtp_quant's
q2_0 uses.  Few samples per expert: the Hessian is shrunk toward its diagonal and blended with the all-experts one.
Used by tools/mtp_quant.py --gptq.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

H, FF, NE, K, HC = 2560, 640, 512, 10, 4
FMT = {42: (64, -1, 2), 2: (32, -8, 7), 8: (32, -127, 127)}   # type -> (block, lowest code, highest code)
ROW_BYTES = {42: 18, 2: 18, 8: 34}                              # bytes per block


def rec_bytes(n=H, hc=HC, k=K):
    b = 64 + 8 * k + 4 * (n * (3 + hc) + hc)
    return (b + 255) & ~255


class Routes:
    """every recorded drafter MoE step's input and routing, grouped by expert"""

    def __init__(self, dirs: list[str], max_steps: int = 0):
        rb = rec_bytes()
        xs, ids, ws = [], [], []
        sizes = [Path(d, "steps.bin").stat().st_size // rb for d in dirs]
        frac = min(1.0, max_steps / max(sum(sizes), 1)) if max_steps else 1.0   # a uniform subsample of every dir
        for d, n_all in zip(dirs, sizes):
            raw = np.memmap(Path(d) / "steps.bin", dtype=np.uint8, mode="r")
            recs = raw[: n_all * rb].reshape(n_all, rb)
            if frac < 1.0:
                keep = np.sort(np.random.default_rng(1234).choice(n_all, max(1, int(round(n_all * frac))), replace=False))
                recs = recs[keep]
            n = recs.shape[0]
            assert (np.ascontiguousarray(recs[:, :4]).view(np.int32)[:, 0] == 0x4D545043).all(), f"{d}: bad magic"
            ids.append(np.ascontiguousarray(recs[:, 64: 64 + 4 * K]).view(np.int32).reshape(n, K))
            ws.append(np.ascontiguousarray(recs[:, 64 + 4 * K: 64 + 8 * K]).view(np.float32).reshape(n, K))
            xs.append(np.ascontiguousarray(recs[:, 64 + 8 * K: 64 + 8 * K + 4 * H]).view(np.float32).reshape(n, H))
        self.x = np.concatenate(xs)
        ids = np.concatenate(ids)
        w = np.concatenate(ws)
        self.by_e: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        flat_e = ids.reshape(-1)
        order = np.argsort(flat_e, kind="stable")
        bounds = np.searchsorted(flat_e[order], np.arange(NE + 1))
        for e in range(NE):
            sel = order[bounds[e]: bounds[e + 1]]
            self.by_e[e] = (sel // K, w.reshape(-1)[sel].astype(np.float32))
        g = np.zeros((H, H), np.float64)
        for i in range(0, len(self.x), 4096):   # every step's input, unweighted, per sample (chunked: no float64 copy)
            c = self.x[i: i + 4096]
            g += (c.T @ c).astype(np.float64)
        self.glob = g / max(len(self.x), 1)

    def of(self, e: int):
        rows, w = self.by_e[e]
        return self.x[rows], w


def hessian(X: np.ndarray, w: np.ndarray, shrink: float, glob: np.ndarray | None = None, beta: float = 0.0) -> np.ndarray:
    """sum_r w_r^2 x_r x_r^T, shrunk toward its diagonal by `shrink`, blended with `glob` (scaled to the same trace)"""
    Xw = (X * w[:, None]).astype(np.float32)
    Hm = (Xw.T @ Xw).astype(np.float64)
    if shrink > 0:
        dg = np.diag(Hm).copy()
        Hm *= 1.0 - shrink
        Hm[np.diag_indices_from(Hm)] += shrink * dg
    if glob is not None and beta > 0:
        tr = np.trace(Hm)
        Hm = (1.0 - beta) * Hm + beta * glob * (tr / max(np.trace(glob), 1e-30) if tr > 0 else 1.0)
    return Hm


def block_scale(b: np.ndarray, imp: np.ndarray, t: int) -> np.ndarray:
    """b [m, gs] -> d [m] (fp16-exact) minimizing sum imp (b - d q)^2 over q = clip(rint(b / d), lo, hi)"""
    gs, lo, hi = FMT[t]
    w = np.broadcast_to(np.maximum(imp, 1e-12)[None, :], b.shape)
    amax = np.abs(b).max(axis=1, keepdims=True)
    if t == 8:
        return (amax[:, 0] / 127.0).astype(np.float16).astype(np.float32)
    grid = np.linspace(0.40, 1.05, 27) if t == 42 else np.linspace(0.85, 1.20, 15) / 8.0
    best_e = np.full((b.shape[0], 1), np.inf)
    best_d = np.zeros_like(amax)

    def err_of(d):
        inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0)
        q = np.clip(np.rint(b * inv), lo, hi)
        return q, (w * (q * d - b) ** 2).sum(axis=1, keepdims=True)

    for sgn in (1.0, -1.0):
        for f in grid:
            d = (sgn * f) * amax
            q, e = err_of(d)
            num = (w * b * q).sum(axis=1, keepdims=True)
            den = (w * q * q).sum(axis=1, keepdims=True)
            d2 = np.where(den > 0, num / np.where(den > 0, den, 1.0), d)
            _, e2 = err_of(d2)
            take2 = e2 < e
            e, d = np.where(take2, e2, e), np.where(take2, d2, d)
            better = e < best_e
            best_e, best_d = np.where(better, e, best_e), np.where(better, d, best_d)
    return best_d[:, 0].astype(np.float16).astype(np.float32)


def gptq(W: np.ndarray, Hm: np.ndarray, t: int, damp: float = 0.01, block: int = 128, act_order: bool = False):
    """W [rows, n] float32, Hm [n, n] -> (codes int16 [rows, n], scales float32 [rows, n / gs], dequantized [rows, n]).
    act_order: columns in decreasing Hessian diagonal, every group's scale fixed up front from the original weights
    (static groups); otherwise in order, a group's scale chosen when GPTQ reaches it."""
    gs, lo, hi = FMT[t]
    rows, n = W.shape
    assert n % gs == 0 and block % gs == 0
    W = np.array(W, dtype=np.float32, copy=True)
    Hm = np.array(Hm, dtype=np.float64, copy=True)
    dg = np.diag(Hm).copy()
    mean = float(dg[dg > 0].mean()) if (dg > 0).any() else 1.0
    dead = dg <= 0
    Hm[dead, dead] = mean
    imp = np.diag(Hm).copy()
    Hm[np.diag_indices(n)] += damp * mean
    scales = np.zeros((rows, n // gs), np.float32)
    perm = np.arange(n)
    if act_order:
        for gi in range(n // gs):
            scales[:, gi] = block_scale(W[:, gi * gs: (gi + 1) * gs], imp[gi * gs: (gi + 1) * gs], t)
        perm = np.argsort(-imp, kind="stable")
        W = W[:, perm]
        Hm = Hm[np.ix_(perm, perm)]
    Hinv = np.linalg.inv(Hm)
    Hinv = 0.5 * (Hinv + Hinv.T)
    U = np.linalg.cholesky(Hinv).T.astype(np.float32)   # Hinv = U^T U, U upper
    sinv = np.where(scales != 0, 1.0 / np.where(scales != 0, scales, 1.0), 0.0).astype(np.float32)
    codes = np.zeros((rows, n), np.int16)
    Q = np.zeros((rows, n), np.float32)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        W1 = W[:, i1:i2].copy()
        E1 = np.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        dinv = None
        d = None
        for i in range(i2 - i1):
            c = i1 + i
            oc = int(perm[c])   # the original column
            if act_order:
                d, dinv = scales[:, oc // gs], sinv[:, oc // gs]
            elif c % gs == 0:
                d = block_scale(W1[:, i: i + gs], imp[c: c + gs], t)
                scales[:, c // gs] = d
                dinv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0).astype(np.float32)
            w = W1[:, i]
            q = np.clip(np.rint(w * dinv), lo, hi)
            codes[:, oc] = q
            qv = q * d
            Q[:, oc] = qv
            err = (w - qv) / U1[i, i]
            W1[:, i:] -= np.outer(err, U1[i, i:])
            E1[:, i] = err
        if i2 < n:
            W[:, i2:] -= E1 @ U[i1:i2, i2:]
    return codes, scales, Q


def pack(codes: np.ndarray, scales: np.ndarray, t: int) -> np.ndarray:
    """codes [rows, n] (signed levels), scales [rows, n / gs] -> GGUF row blocks uint8 [rows, n / gs * bytes]"""
    gs, lo, hi = FMT[t]
    rows, n = codes.shape
    nb = n // gs
    d16 = scales.astype(np.float16).reshape(rows * nb, 1).view(np.uint8).reshape(rows * nb, 2)
    c = codes.reshape(rows * nb, gs)
    if t == 42:
        u = (c + 1).astype(np.uint8).reshape(-1, 16, 4)
        qs = (u[:, :, 0] | (u[:, :, 1] << 2) | (u[:, :, 2] << 4) | (u[:, :, 3] << 6)).astype(np.uint8)
    elif t == 2:
        u = (c + 8).astype(np.uint8)
        qs = (u[:, :16] | (u[:, 16:] << 4)).astype(np.uint8)
    else:
        qs = c.astype(np.int8).view(np.uint8)
    return np.concatenate([d16, qs], axis=1).reshape(rows, nb * ROW_BYTES[t])


def silu(x):
    return x / (1.0 + np.exp(-x))


def expert(g, u, d, X, w, t_gu, t_d, shrink, glob, beta, damp, act_order=False):
    """one expert -> (gate rows, up rows, down rows) packed, and the route-weighted output error vs BF16 / vs RTN-free"""
    Hgu = hessian(X, w, shrink, glob, beta)
    cgu, sgu, Qgu = gptq(np.concatenate([g, u]), Hgu, t_gu, damp, act_order=act_order)
    pgu = pack(cgu, sgu, t_gu)
    hq = silu(X @ Qgu[:FF].T) * (X @ Qgu[FF:].T)
    Hd = hessian(hq, w, shrink)
    if not np.isfinite(Hd).all() or np.trace(Hd) <= 0:
        Hd = np.eye(FF)
    cd, sd, Qd = gptq(d, Hd, t_d, damp, act_order=act_order)
    pd = pack(cd, sd, t_d)
    # route-weighted output error against the BF16 expert on its own calibration inputs
    h = silu(X @ g.T) * (X @ u.T)
    ref = (h @ d.T) * w[:, None]
    got = (hq @ Qd.T) * w[:, None]
    rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))
    return pgu[:FF], pgu[FF:], pd, rel


def expert_down(g, u, d, Qg, Qu, X, w, t_d, shrink, damp, act_order=False):
    """gate/up quantized elsewhere (Qg, Qu: their dequantized rows, e.g. an i-quant with an importance matrix): GPTQ on
    the down projection alone, its Hessian from the hidden activation through the quantized gate/up -> (down rows
    packed, the route-weighted output error vs BF16)"""
    hq = silu(X @ Qg.T) * (X @ Qu.T)
    Hd = hessian(hq, w, shrink)
    if not np.isfinite(Hd).all() or np.trace(Hd) <= 0:
        Hd = np.eye(FF)
    cd, sd, Qd = gptq(d, Hd, t_d, damp, act_order=act_order)
    h = silu(X @ g.T) * (X @ u.T)
    ref = (h @ d.T) * w[:, None]
    got = (hq @ Qd.T) * w[:, None]
    return pack(cd, sd, t_d), float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))


def gptq_vq(W, Hm, quant_block, damp=0.01, B=256):
    """GPTQ for a block (vector) quantizer whose scale and codes span B columns (an i-quant's 256-value super-block):
    each block of B columns is quantized whole by quant_block(Wb [rows, B], importance [B]) -> (packed [rows, bytes],
    dequantized [rows, B]), with the Hessian's diagonal on those columns as its importance, and its error is pushed
    onto the columns not yet quantized by the block OBS update (W_rest -= E Hinv_bb^-1 Hinv_b,rest; Hinv_rest becomes
    its Schur complement).  -> (packed rows [rows, n/B*bytes], dequantized Q [rows, n])"""
    W = W.astype(np.float64).copy()
    rows, n = W.shape
    H = Hm.astype(np.float64).copy()
    dead = np.diag(H) <= 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H[np.diag_indices_from(H)] += damp * float(np.mean(np.diag(H)))
    Hinv = np.linalg.inv(H)
    Hinv = (Hinv + Hinv.T) * 0.5
    packed, Q = [], np.zeros_like(W)
    for b0 in range(0, n, B):
        b1 = b0 + B
        imp = np.diag(H)[b0:b1].copy()
        pb, qb = quant_block(W[:, b0:b1].astype(np.float32), imp.astype(np.float32))
        packed.append(pb)
        Q[:, b0:b1] = qb
        if b1 < n:
            E = W[:, b0:b1] - qb
            S = np.linalg.solve(Hinv[b0:b1, b0:b1], Hinv[b0:b1, b1:])     # Hinv_bb^-1 Hinv_b,rest
            W[:, b1:] -= E @ S
            Hinv[b1:, b1:] -= Hinv[b1:, b0:b1] @ S
    return np.concatenate(packed, axis=1), Q.astype(np.float32)


def expert_vq(g, u, d, X, w, quant_block, t_d, shrink, glob, beta, damp, act_order=False, B=256):
    """gate/up by gptq_vq (an i-quant through quant_block), down by GPTQ in t_d through the quantized gate/up ->
    (gate rows, up rows, down rows, route-weighted output rel err vs BF16)"""
    Hgu = hessian(X, w, shrink, glob, beta)
    pgu, Qgu = gptq_vq(np.concatenate([g, u]), Hgu, quant_block, damp, B)
    pd, rel = expert_down(g, u, d, Qgu[:FF], Qgu[FF:], X, w, t_d, shrink, damp, act_order)
    return pgu[:FF], pgu[FF:], pd, rel
