"""tools/mtp_quant.py - an MTP drafter runtime dir straight from the BF16 checkpoint tensors, in any expert format the
engine's native grouped kernels take, optionally activation-weighted (an imatrix from tools/mtp_score.py imatrix).

    python tools/mtp_quant.py --src ~/Strata-data/mtp --out ~/Strata-data/mtp/<name> \
        [--experts s2 | native:GU/D | mixed:GU/D:HI_FILE] [--imatrix imat.npz] [--dense q_proj=q4_0,o_proj=q4_0,...]
        [--ggml-lib .../libggml-base.so] [--draft-vocab .../draft_vocab.bin]

  --experts s2            every expert a cpu::BLOB (S2 Q2_0), like tools/mtp_rt.py's (no experts.txt)
            native:GU/D   every expert a native blob: gate/up ggml type GU, down type D (names: q2_0 q4_0 q4_1 q5_0 q8_0
                          iq2_s iq3_xxs iq3_s iq4_xs iq4_nl ...; ids work too)
            mixed:GU/D:F  the experts listed in F (ids, whitespace separated) native GU/D, the others S2 Q2_0
  --imatrix F.npz         gu [n_expert, 2560] and down [n_expert, 640] per-expert input importances (sum of route
                          weight^2 x input^2 over the drafter's recorded MoE steps), shexp_gu [2560], shexp_down [640]:
                          every quantizer then minimizes the importance-weighted squared error.  Without it: plain.
  --dense k=v,...         a projection's format (default q8_0 for all ten; the prompt path's batched draft K/V wants
                          fc_embedding, fc_hidden, k_proj, v_proj at q8_0)
  --experts-from DIR      take experts.bin / experts.txt from another runtime dir as they are (hard links), for a
                          dense-only variant
  --lo-from DIR, --hi-from DIR
                          take the S2 experts' blobs from DIR (an all-S2 rt dir) / the native ones from DIR (an
                          all-native rt dir of the same GU/D) instead of quantizing: a mixed table assembled from two
                          finished builds (--experts native:q2_0/q2_0 --lo-from DIR: DIR's S2 weights, byte for
                          byte, in the native Q2_0 layout)
  --gptq CAP[,CAP]        GPTQ (tools/mtp_gptq.py) for every Q2_0 / Q4_0 / Q8_0 expert matrix, each expert's Hessian
                          from its own recorded routes in these STRATA_MTP_CAPTURE dirs (--gptq-shrink toward the
                          diagonal, --gptq-beta blend with all steps' inputs, --gptq-damp, --gptq-act-order); experts with fewer than
                          --gptq-min routes, and the other formats, keep the importance-weighted quantizers

Q2_0 (S2 and native) is quantized here: per 64-block, the signed fp16 scale minimizing the (weighted) squared error
over the grid {-1, 0, 1, 2} x d (both signs: the +2 level on either side), refined by weighted least squares.  Every
other format is ggml's own quantizer (ggml_quantize_chunk, with the imatrix when given), so a weight means exactly
what it means in llama.cpp and in the engine's kernels.  Norms: F32 with the Gemma +1; hyper-connections and router:
BF16 (the fused kernels read BF16) - as tools/mtp_rt.py.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

H, FF, NE = 2560, 640, 512
BLOB = 3 * (H * FF * 18 // 64)
TYPES = {"iq1_s": 19, "iq1_m": 29, "q2_0": 42, "q4_0": 2, "q4_1": 3, "q5_0": 6, "q5_1": 7, "q8_0": 8, "iq4_nl": 20, "iq4_xs": 23, "iq3_s": 21,
         "iq3_xxs": 18, "iq2_s": 22, "iq2_xs": 17, "iq2_xxs": 16, "q4_k": 12, "q5_k": 13, "q6_k": 14}
NAMES = {v: k for k, v in TYPES.items()}
PROJ = ["fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
        "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"]
SHORT = {p.split(".")[-2] if p.startswith("self_attn") or p.startswith("mlp") else p.split(".")[0]: p for p in PROJ}
SHORT.update({"fc_embedding": "fc_embedding.weight", "fc_hidden": "fc_hidden.weight", "q_proj": "self_attn.q_proj.weight",
              "k_proj": "self_attn.k_proj.weight", "v_proj": "self_attn.v_proj.weight", "o_proj": "self_attn.o_proj.weight",
              "index_qk": "self_attn.indexer.index_qk_proj.weight", "shexp_gate": "mlp.shared_expert.gate_proj.weight",
              "shexp_up": "mlp.shared_expert.up_proj.weight", "shexp_down": "mlp.shared_expert.down_proj.weight"})


def tid(t: str) -> int:
    return int(t) if t.isdigit() else TYPES[t.lower()]


# ------------------------------------------------------------------------------------------------ ggml quantizers
class Ggml:
    def __init__(self, path: str):
        self.lib = ctypes.CDLL(path)
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                                 ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        self.lib.ggml_row_size.restype = ctypes.c_size_t
        self.lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        self.lib.ggml_quantize_init.argtypes = [ctypes.c_int]

    def row_bytes(self, t: int, n: int) -> int:
        return int(self.lib.ggml_row_size(t, n))

    def quantize(self, t: int, x: np.ndarray, imp: np.ndarray | None) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        rows, n = x.shape
        out = np.empty((rows, self.row_bytes(t, n)), dtype=np.uint8)
        im = None if imp is None else np.ascontiguousarray(np.maximum(imp, 0) + 1e-12, dtype=np.float32)
        self.lib.ggml_quantize_init(t)
        got = self.lib.ggml_quantize_chunk(t, x.ctypes.data, out.ctypes.data, 0, rows, n,
                                           None if im is None else im.ctypes.data)
        assert got == out.size, (got, out.size)
        return out


def default_ggml_lib() -> str:
    for p in [os.environ.get("STRATA_GGML_LIB", ""), str(Path.home() / "v620/llama.cpp-ggml-org/build/bin/libggml-base.so")]:
        if p and Path(p).exists():
            return p
    raise SystemExit("no libggml-base.so: pass --ggml-lib (a llama.cpp build's ggml-base shared library)")


# ------------------------------------------------------------------------------------------------ Q2_0
def q2_0(x: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    """[rows, n] float32 -> [rows, n/64*18] Q2_0 blocks (llama.cpp layout: fp16 d, 16 bytes of 2-bit codes, element j
    in byte j/4 at bit 2*(j%4), value (code - 1) * d).  Minimizes sum imp_j (x_j - d q_j)^2, q in {-1, 0, 1, 2}."""
    rows, n = x.shape
    b = x.reshape(-1, 64).astype(np.float32)
    w = np.ones_like(b) if imp is None else np.broadcast_to(np.maximum(imp, 1e-12).reshape(1, n), (rows, n)).reshape(-1, 64)
    amax = np.abs(b).max(axis=1, keepdims=True)
    best_err = np.full((b.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)

    def err_of(d):
        inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0)
        q = np.clip(np.rint(b * inv), -1, 2)
        return q, (w * (q * d - b) ** 2).sum(axis=1, keepdims=True)

    for sgn in (1.0, -1.0):
        for f in np.linspace(0.40, 1.05, 27, dtype=np.float32):
            d = sgn * amax * f
            q, e = err_of(d)
            # weighted least-squares refit of d for this assignment, then one more assignment
            num = (w * b * q).sum(axis=1, keepdims=True)
            den = (w * q * q).sum(axis=1, keepdims=True)
            d2 = np.where(den > 0, num / np.where(den > 0, den, 1.0), d)
            q2, e2 = err_of(d2)
            better2 = e2 < e
            e = np.where(better2, e2, e)
            d = np.where(better2, d2, d)
            better = e < best_err
            best_err = np.where(better, e, best_err)
            best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)   # assign against the STORED scale
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0)
    codes = (np.clip(np.rint(b * inv), -1, 2) + 1).astype(np.uint8)
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(rows, -1)


def dq_q2_0(blocks: np.ndarray, n: int) -> np.ndarray:
    b = np.asarray(blocks).reshape(-1, 18)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    qs = b[:, 2:]
    codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, 64).astype(np.float32)
    return ((codes - 1.0) * d).reshape(-1, n)


def q8_0_ref(x: np.ndarray) -> np.ndarray:
    """ggml quantize_row_q8_0_ref (tools/mtp_rt.py's), so a q8_0 tensor is byte-identical to the live rt's."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(x.shape[0], -1)


# ------------------------------------------------------------------------------------------------ weights
class Src:
    def __init__(self, root: Path):
        self.root = root
        self.man = {t["name"]: t for t in json.loads((root / "mtp-manifest.json").read_text())}

    def raw(self, name: str) -> np.ndarray:
        t = self.man[name]
        return np.memmap(self.root / t["file"], dtype="<u2", mode="r", shape=tuple(t["shape"]))

    @staticmethod
    def f32(a) -> np.ndarray:
        return (np.asarray(a).astype(np.uint32) << 16).view(np.float32)

    def expert(self, e: int):
        gu = self.f32(self.raw("mtp.layers.0.mlp.experts.gate_up_proj")[e])
        return gu[:FF], gu[FF:], self.f32(self.raw("mtp.layers.0.mlp.experts.down_proj")[e])


def s2_blob(gq: np.ndarray, uq: np.ndarray, dq: np.ndarray) -> bytes:
    """Q2_0 rows -> cpu::BLOB (include/strata/kernels/cpu/expert.hpp): gate/up rows interleaved, then down rows; the
    code planes, then the fp16 scale planes (tools/mtp_rt.py's blob_of)."""
    gub = np.empty((2 * FF, H // 64, 18), dtype=np.uint8)
    gub[0::2] = gq.reshape(FF, H // 64, 18)
    gub[1::2] = uq.reshape(FF, H // 64, 18)
    dnb = dq.reshape(H, FF // 64, 18)
    out = b"".join([gub[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), gub[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()])
    assert len(out) == BLOB
    return out


def s2_unblob(blob) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """cpu::BLOB -> (gate, up, down) Q2_0 row blocks (s2_blob's inverse: the same weights, the GGUF row layout)"""
    b = np.asarray(blob, dtype=np.uint8)
    ncg, ncd = 2 * FF * (H // 64), H * (FF // 64)
    codes_gu = b[: ncg * 16].reshape(2 * FF, H // 64, 16)
    codes_d = b[ncg * 16: ncg * 16 + ncd * 16].reshape(H, FF // 64, 16)
    o = ncg * 16 + ncd * 16
    sc_gu = b[o: o + ncg * 2].reshape(2 * FF, H // 64, 2)
    sc_d = b[o + ncg * 2: o + ncg * 2 + ncd * 2].reshape(H, FF // 64, 2)
    gu = np.concatenate([sc_gu, codes_gu], axis=2)
    d = np.concatenate([sc_d, codes_d], axis=2).reshape(H, -1)
    return gu[0::2].reshape(FF, -1), gu[1::2].reshape(FF, -1), d


_CTX: dict = {}


def _one(job):   # a pool worker's entry (fork: the closure in _CTX is inherited, only this name is pickled)
    return _CTX["one"](job)


def quant_rows(gg: Ggml | None, t: int, x: np.ndarray, imp: np.ndarray | None) -> np.ndarray:
    if t == 42:
        return q2_0(x, imp)
    return gg.quantize(t, x, imp)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(Path.home() / "Strata-data/mtp"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--experts", default="s2")
    ap.add_argument("--imatrix")
    ap.add_argument("--imatrix-floor", type=float, default=0.05,
                    help="importance = (1 - a) * expert's own + a * all experts' mean (a smooths experts with few samples)")
    ap.add_argument("--dense", default="")
    ap.add_argument("--ggml-lib")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--experts-from")
    ap.add_argument("--lo-from")
    ap.add_argument("--hi-from")
    ap.add_argument("--gptq")
    ap.add_argument("--gptq-shrink", type=float, default=0.1)
    ap.add_argument("--gptq-beta", type=float, default=0.1)
    ap.add_argument("--gptq-damp", type=float, default=0.01)
    ap.add_argument("--gptq-min", type=int, default=16)
    ap.add_argument("--gptq-act-order", action="store_true")
    ap.add_argument("--gptq-gu-rtn", action="store_true",
                    help="i-quant gate/up: importance-weighted RTN (GPTQ on down only) instead of block GPTQ (mtp_gptq.gptq_vq)")
    ap.add_argument("--gptq-max-steps", type=int, default=0, help="a uniform subsample of the recorded steps (RAM: 10 KB each)")
    ap.add_argument("--draft-vocab", default=str(Path.home() / "Strata-data/mtp/rt/draft_vocab.bin"))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty: runtime dirs are never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    src = Src(Path(a.src))
    gg = Ggml(a.ggml_lib or default_ggml_lib())
    t0 = time.time()

    # ---- the plan
    spec = a.experts.split(":")
    mode = spec[0]
    hi: set[int] = set()
    gu_t = d_t = 42
    if mode in ("native", "mixed"):
        gu_t, d_t = (tid(s) for s in spec[1].split("/"))
        if mode == "native":
            hi = set(range(NE))
        else:
            hi = {int(v) for v in Path(spec[2]).read_text().split()}
    elif mode != "s2":
        raise SystemExit(f"--experts {a.experts}: s2 | native:GU/D | mixed:GU/D:FILE")
    imat = dict(np.load(a.imatrix)) if a.imatrix else None

    def imp_of(key: str, e: int | None):
        if imat is None:
            return None
        if e is None:
            return imat[key].astype(np.float32) if key in imat else None
        allm = imat[key].mean(axis=0)
        own = imat[key][e]
        own = own / max(float(own.mean()), 1e-30) * float(allm.mean()) if own.sum() > 0 else allm
        return ((1 - a.imatrix_floor) * own + a.imatrix_floor * allm).astype(np.float32)

    # ---- experts
    lo_ids = [e for e in range(NE) if e not in hi]
    hi_ids = sorted(hi)
    report = {"experts": a.experts, "imatrix": a.imatrix, "dense": a.dense, "src": a.src, "tensors": []}
    rel = {"gate": [], "up": [], "down": []}

    def relerr(x, y, imp):
        w = np.ones(x.shape[1], np.float32) if imp is None else imp
        return float(np.sqrt(((x - y) ** 2 * w).sum() / max(((x ** 2) * w).sum(), 1e-30)))

    routes = None
    if a.gptq:
        import mtp_gptq   # noqa: E402  (tools/mtp_gptq.py)
        routes = mtp_gptq.Routes(a.gptq.split(","), a.gptq_max_steps)
        report["gptq"] = {"cap": a.gptq, "shrink": a.gptq_shrink, "beta": a.gptq_beta, "damp": a.gptq_damp,
                          "min_routes": a.gptq_min, "act_order": a.gptq_act_order, "gu_iquant": "rtn" if a.gptq_gu_rtn else "block_gptq",
                          "steps": int(len(routes.x))}
        print(f"gptq: {len(routes.x)} recorded steps from {a.gptq}", flush=True)

    lo_src = hi_src = None
    if a.lo_from:
        assert not (Path(a.lo_from) / "experts.txt").exists(), "--lo-from wants an all-S2 rt dir"
        lo_src = np.memmap(Path(a.lo_from) / "experts.bin", dtype=np.uint8, mode="r")
        assert lo_src.size == NE * BLOB
        report["lo_from"] = a.lo_from
    if a.hi_from:
        f0 = (Path(a.hi_from) / "experts.txt").read_text().split()
        assert f0[:4] == ["format", "native", str(gu_t), str(d_t)], f"--hi-from: {a.hi_from} is not native {gu_t}/{d_t}"
        hi_src = np.memmap(Path(a.hi_from) / "experts.bin", dtype=np.uint8, mode="r")
        assert hi_src.size % NE == 0
        report["hi_from"] = a.hi_from

    def one(job):
        """(expert, native?) -> (blob bytes, sampled relative errors or None, GPTQ output rel err or None)"""
        e, native = job
        if native and hi_src is not None:
            nb = hi_src.size // NE
            return bytes(hi_src[e * nb: (e + 1) * nb]), None, None
        if not native and lo_src is not None:
            return bytes(lo_src[e * BLOB: (e + 1) * BLOB]), None, None
        if native and lo_src is not None and gu_t == 42 and d_t == 42:   # an S2 build's weights in the native Q2_0 layout
            gq, uq, dq = s2_unblob(lo_src[e * BLOB: (e + 1) * BLOB])
            return gq.tobytes() + uq.tobytes() + dq.tobytes(), None, None
        g, u, d = src.expert(e)
        ig, idn = imp_of("gu", e), imp_of("down", e)
        gt, dt = (gu_t, d_t) if native else (42, 42)
        orel = None
        if routes is not None and gt in mtp_gptq.FMT and dt in mtp_gptq.FMT and len(routes.by_e[e][0]) >= a.gptq_min:
            X, w = routes.of(e)
            gq, uq, dq, orel = mtp_gptq.expert(g, u, d, X, w, gt, dt, a.gptq_shrink, routes.glob, a.gptq_beta, a.gptq_damp,
                                                      a.gptq_act_order)
        elif routes is not None and native and dt in mtp_gptq.FMT and len(routes.by_e[e][0]) >= a.gptq_min:
            # gate/up in a format GPTQ does not write (i-quants: importance-weighted RTN), down by GPTQ through them
            from gguf_dq import dequant   # noqa: E402
            X, w = routes.of(e)
            if a.gptq_gu_rtn or H % 256:
                gq, uq = quant_rows(gg, gu_t, g, ig), quant_rows(gg, gu_t, u, ig)
                dq, orel = mtp_gptq.expert_down(g, u, d, dequant(gt, gq, H), dequant(gt, uq, H), X, w, dt, a.gptq_shrink,
                                                a.gptq_damp, a.gptq_act_order)
            else:   # block GPTQ over the i-quant's 256-value super-blocks, the Hessian's diagonal as its importance
                def qblock(wb, impb):
                    p = gg.quantize(gt, wb, impb)
                    return p, dequant(gt, p, wb.shape[1])
                gq, uq, dq, orel = mtp_gptq.expert_vq(g, u, d, X, w, qblock, dt, a.gptq_shrink, routes.glob, a.gptq_beta,
                                                      a.gptq_damp, a.gptq_act_order)
        elif native:   # [gate rows | up rows | down rows], GGUF row blocks
            gq, uq, dq = quant_rows(gg, gu_t, g, ig), quant_rows(gg, gu_t, u, ig), quant_rows(gg, d_t, d, idn)
        else:          # S2 Q2_0
            gq, uq, dq = q2_0(g, ig), q2_0(u, ig), q2_0(d, idn)
        blob = gq.tobytes() + uq.tobytes() + dq.tobytes() if native else s2_blob(gq, uq, dq)
        errs = None
        if e % 64 == 0:
            from gguf_dq import dequant   # noqa: E402  (tools/gguf_dq.py)
            errs = (relerr(g, dequant(gt, gq, H), ig), relerr(u, dequant(gt, uq, H), ig), relerr(d, dequant(dt, dq, FF), idn))
        return blob, errs, orel

    jobs = [(e, False) for e in lo_ids] + [(e, True) for e in hi_ids]   # S2 blobs first, then the native ones
    if a.experts_from:
        jobs = []
        for fn in ("experts.bin", "experts.txt"):
            sp = Path(a.experts_from) / fn
            if sp.exists():
                try:
                    os.link(sp, out / fn)
                except OSError:
                    shutil.copy2(sp, out / fn)
        report["experts"] = "from " + a.experts_from
    import multiprocessing as mp
    _CTX["one"] = one
    with open(out / ("experts.bin" if jobs else ".experts.unused"), "wb") as f, mp.get_context("fork").Pool(max(1, a.jobs)) as pool:
        orels = []
        for i, (blob, errs, orel) in enumerate(pool.imap(_one, jobs, chunksize=4)):
            f.write(blob)
            if errs:
                for k, v in zip(("gate", "up", "down"), errs):
                    rel[k].append(v)
            if orel is not None:
                orels.append(orel)
            if routes is not None and i % 64 == 63:
                print(f"  {i + 1}/{len(jobs)} experts ({time.time() - t0:.0f} s)", flush=True)
    if routes is not None:
        report["gptq"]["experts"] = len(orels)
        report["gptq"]["out_rel_err_mean"] = float(np.mean(orels)) if orels else None
        print(f"gptq: {len(orels)} experts, calibration output rel err mean {report['gptq']['out_rel_err_mean']}", flush=True)
    (out / ".experts.unused").unlink(missing_ok=True)
    if mode != "s2" and not a.experts_from:
        lines = [f"format {'native' if mode == 'native' else 'mixed'} {gu_t} {d_t}" + (f" {len(hi_ids)}" if mode == "mixed" else "")]
        if mode == "mixed":
            lines.append("hi " + " ".join(str(e) for e in hi_ids))
        (out / "experts.txt").write_text("\n".join(lines) + "\n")
    report["expert_rel_err_sampled"] = {k: (float(np.mean(v)) if v else None) for k, v in rel.items()}
    print(f"experts: {len(lo_ids)} S2 Q2_0 + {len(hi_ids)} native {NAMES.get(gu_t, gu_t)}/{NAMES.get(d_t, d_t)}, "
          f"{(out / 'experts.bin').stat().st_size / 2**20:.1f} MiB, sampled rel err {report['expert_rel_err_sampled']} "
          f"({time.time() - t0:.0f} s)", flush=True)

    # ---- dense
    kinds = {p: "q8_0" for p in PROJ}
    for kv in filter(None, a.dense.split(",")):
        k, v = kv.split("=")
        kinds[SHORT.get(k, k)] = v.lower()
    dlines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for name in sorted(src.man):
            if "experts." in name:
                continue
            short = name[len("mtp."):]
            short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            raw = np.asarray(src.raw(name))
            if raw.ndim == 1:   # norms: raw GemmaRMSNorm w -> 1 + w, F32
                arr = (Src.f32(raw) + 1.0).astype(np.float32)
                blob, kind, rows, cols = arr.tobytes(), "f32", 1, arr.size
            else:
                u16 = raw.reshape(raw.shape[0], -1)
                rows, cols = u16.shape
                if short in kinds:
                    kind = kinds[short]
                    x = Src.f32(u16)
                    imp = None
                    if imat is not None:
                        key = {"mlp.shared_expert.gate_proj.weight": "shexp_gu", "mlp.shared_expert.up_proj.weight": "shexp_gu",
                               "mlp.shared_expert.down_proj.weight": "shexp_down"}.get(short)
                        imp = imp_of(key, None) if key else None
                    if kind == "q8_0":
                        blob = q8_0_ref(x).tobytes()
                    else:
                        blob = quant_rows(gg, tid(kind), x, imp).tobytes()
                    report["tensors"].append({"tensor": short, "kind": kind, "weighted": imp is not None})
                else:
                    blob, kind = u16.astype("<u2").tobytes(), "bf16"
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(blob)
            dlines.append(f"{short} {kind} {rows} {cols} {off} {len(blob)}")
            off += len(blob)
    (out / "dense.txt").write_text("\n".join(dlines) + "\n")
    if a.draft_vocab and Path(a.draft_vocab).exists():
        shutil.copy2(a.draft_vocab, out / "draft_vocab.bin")
    report["seconds"] = round(time.time() - t0, 1)
    report["dense_bytes"] = off
    report["experts_bytes"] = (out / "experts.bin").stat().st_size
    (out / "quant.json").write_text(json.dumps(report, indent=1))
    print(f"dense.bin {off / 2**20:.1f} MiB ({len(dlines)} tensors); {out} in {report['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
