"""tools/mtp_score.py - the MTP drafter's expert formats scored offline, on its own recorded traffic.

A GPU run with STRATA_MTP_CAPTURE=<dir> leaves <dir>/steps.bin (one record per drafter MoE step: the MoE input, the
residual streams before the MoE write, the injection, the routed ids and weights, the MoE output, the head input, the
draft; strata/kernels/mtp_experts.hpp) and <dir>/tokens.bin (every emitted token with its position).  This replays
the rest of the step - routed experts, shared expert, the residual write, the final mixer, the draft head - on the CPU
for any set of expert weights, and compares the draft (top-1 over the draft vocabulary) with the BF16 experts' draft
and with the token the verifier emitted at that position.

    python tools/mtp_score.py check   --cap DIR [...]                 the replay against the GPU's own numbers
    python tools/mtp_score.py imatrix --cap DIR[,DIR] --out imat.npz  per-expert input importances (route weight^2 x^2)
    python tools/mtp_score.py score   --cap DIR[,DIR] --variants V,V  top-1 agreement / acceptance per variant
    python tools/mtp_score.py rank    --cap DIR[,DIR] --base V --cand V --imatrix imat.npz --out rank.json

A variant: bf16 | rt:<runtime dir> | q:<gu>/<down>[:w] (every expert in that format, ggml/Strata quantizers, :w =
imatrix-weighted) | s2[:w] (Q2_0 everywhere, Strata's signed-scale search) | mix:<base variant>+<hi variant>:<ids file>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_quant as mq  # noqa: E402
from gguf_dq import dequant  # noqa: E402

H, FF, NE, HC, K, LR = 2560, 640, 512, 4, 10, 320
EPS = 1e-6
REC_HDR = 64


def rec_bytes(n=H, hc=HC, k=K):
    b = 64 + 8 * k + 4 * (n * (3 + hc) + hc)
    return (b + 255) & ~255


# ------------------------------------------------------------------------------------------------ captures
class Cap:
    """steps.bin (memmapped records) + tokens.bin, joined: target[i] = the emitted token at the step's cell + OFF."""

    def __init__(self, dirs: list[str], off: int | None = None, max_steps: int = 0, max_chain: int = 8):
        self.max_chain = max_chain   # the engine's --spec: no chain has more drafts, so a longer run is two chains
        self.parts = []
        for d in dirs:
            p = Path(d)
            rb = rec_bytes()
            raw = np.memmap(p / "steps.bin", dtype=np.uint8, mode="r")
            n = raw.size // rb
            recs = raw[: n * rb].reshape(n, rb)
            hdr = np.asarray(recs[:, :64]).view(np.int32).reshape(n, 16)
            assert (hdr[:, 0] == 0x4D545043).all(), "bad magic"
            toks = np.fromfile(p / "tokens.bin", dtype=np.dtype([("cell", "<i8"), ("tok", "<i4"), ("req", "<i4")]))
            self.parts.append((p, recs, hdr, toks))
        self.off = off
        self._index(max_steps)

    def _index(self, max_steps):
        rows = []   # (part, row, seq, cell, out_id, prob, req)
        for pi, (p, recs, hdr, toks) in enumerate(self.parts):
            marks = toks[toks["cell"] == -1]   # request start: the drafter's record count then
            starts = {int(m["req"]): int(m["tok"]) for m in marks}
            req_by_seq = np.full(hdr.shape[0], -1, np.int64)
            order = sorted(starts.items(), key=lambda kv: kv[1])
            seqs = hdr[:, 2].astype(np.int64)
            for r, s0 in order:
                req_by_seq[seqs >= s0] = r
            for i in range(hdr.shape[0]):
                rows.append((pi, i, int(seqs[i]), int(hdr[i, 3]), int(hdr[i, 4]), float(hdr[i, 5:6].view(np.float32)[0]),
                             int(req_by_seq[i])))
        self.rows = rows
        # tokens per (part, request): cell -> token
        self.tok = {}
        for pi, (p, recs, hdr, toks) in enumerate(self.parts):
            for t in toks[toks["cell"] >= 0]:
                self.tok.setdefault((pi, int(t["req"])), {})[int(t["cell"])] = int(t["tok"])
        if self.off is None:   # the position offset: the one where the GPU's own drafts agree most with the verifier
            best = None
            for off in (0, 1, 2, 3):
                hit = tot = 0
                for (pi, i, s, c, o, pr, r) in self.rows:
                    t = self.tok.get((pi, r), {}).get(c + off)
                    if t is not None:
                        tot += 1; hit += t == o
                rate = hit / max(tot, 1)
                print(f"  offset {off}: GPU draft == emitted token on {hit}/{tot} = {rate:.3f}")
                if best is None or rate > best[1]:
                    best = (off, rate)
            self.off = best[0]
        self.target = np.array([self.tok.get((pi, r), {}).get(c + self.off, -1) for (pi, i, s, c, o, pr, r) in self.rows],
                               np.int64)
        self.gpu_out = np.array([o for (pi, i, s, c, o, pr, r) in self.rows], np.int64)
        self.gpu_prob = np.array([pr for (pi, i, s, c, o, pr, r) in self.rows], np.float32)
        # the chain: a record whose cell is the previous record's + 1 in the same request continues its chain (depth
        # + 1); prefix-correct: every earlier draft of this chain was the emitted token, so this step's input token is
        # the true one (the replay is then the drafter's real situation, not a continuation of a wrong draft)
        n_all = len(self.rows)
        depth = np.zeros(n_all, np.int16)
        pc = np.ones(n_all, bool)
        for n in range(1, n_all):
            a, b = self.rows[n - 1], self.rows[n]
            if a[0] == b[0] and a[6] == b[6] and b[3] == a[3] + 1 and b[2] == a[2] + 1 and depth[n - 1] + 1 < self.max_chain:
                depth[n] = depth[n - 1] + 1
                pc[n] = pc[n - 1] and self.target[n - 1] >= 0 and self.gpu_out[n - 1] == self.target[n - 1]
        self.depth, self.pc = depth, pc
        self.j = (depth > 0).astype(np.int8)
        if max_steps and n_all > max_steps:   # a uniform subset (fixed seed), in record order
            keep = np.sort(np.random.default_rng(1234).choice(n_all, max_steps, replace=False))
            self.rows = [self.rows[i] for i in keep]
            for f in ("target", "gpu_out", "gpu_prob", "depth", "pc", "j"):
                setattr(self, f, getattr(self, f)[keep])

    def __len__(self):
        return len(self.rows)

    def field(self, idx, name):
        """float32 / int32 field of records idx (array of row numbers) -> [len(idx), ...]"""
        lay = {"ids": (64, K, np.int32), "w": (64 + 4 * K, K, np.float32), "mixed": (64 + 8 * K, H, np.float32),
               "R": (64 + 8 * K + 4 * H, HC * H, np.float32), "inj": (64 + 8 * K + 4 * H * (1 + HC), HC, np.float32),
               "y": (64 + 8 * K + 4 * (H * (1 + HC) + HC), H, np.float32),
               "sample": (64 + 8 * K + 4 * (H * (2 + HC) + HC), H, np.float32)}
        o, n, dt = lay[name]
        out = np.empty((len(idx), n), dt)
        for k, r in enumerate(idx):
            pi, i = self.rows[r][0], self.rows[r][1]
            out[k] = np.asarray(self.parts[pi][1][i, o: o + 4 * n]).view(dt)
        return out


# ------------------------------------------------------------------------------------------------ data discipline
TOK_DT = np.dtype([("cell", "<i8"), ("tok", "<i4"), ("req", "<i4")])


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


# ------------------------------------------------------------------------------------------------ fixed weights
class Fixed:
    def __init__(self, src: mq.Src, rt: Path, vocab: Path, head_gguf: Path | None, head_cache: str | None = None):
        f32 = mq.Src.f32
        self.router = f32(np.asarray(src.raw("mtp.layers.0.mlp.gate.weight")))
        # the shared expert as the live rt runs it (Q8_0 in dense.bin)
        dense = np.fromfile(rt / "dense.bin", dtype=np.uint8)
        idx = {l.split()[0]: l.split() for l in (rt / "dense.txt").read_text().splitlines() if l.strip()}

        def dmat(name):
            _, kind, rows, cols, off, nb = idx[name]
            rows, cols, off, nb = int(rows), int(cols), int(off), int(nb)
            blob = dense[off: off + nb]
            if kind == "f32":
                return blob.view(np.float32).copy()
            if kind == "bf16":
                return f32(blob.view("<u2").reshape(rows, cols))
            return dequant(mq.tid(kind), blob.reshape(rows, -1), cols)

        self.sh_g, self.sh_u, self.sh_d = dmat("mlp.shared_expert.gate_proj.weight"), dmat("mlp.shared_expert.up_proj.weight"), dmat("mlp.shared_expert.down_proj.weight")
        self.sh_gate = dmat("mlp.shared_expert_gate.weight").reshape(-1)
        self.mx_norm = dmat("hyper_connection_mixer.hc_norm.weight").reshape(-1)       # (1 + w), 10240
        self.mx_down = dmat("hyper_connection_mixer.input_mix_weight_down.weight")     # [320, 10240]
        self.mx_up = dmat("hyper_connection_mixer.input_mix_weight_up.weight")         # [10240, 320]
        self.vocab = np.fromfile(vocab, dtype="<i4")
        self.head = None
        cache = Path(str(head_gguf) + "").name if head_gguf is not None else None
        cache_path = Path(head_cache) / f"head-{cache}-{vocab.name}.f16.npy" if (head_gguf is not None and head_cache) else None
        if cache_path is not None and cache_path.exists():
            self.head = np.load(cache_path, mmap_mode="r")
            print(f"  head: {cache_path} ({self.head.shape[0]} draft tokens)")
            return
        if head_gguf is not None:
            from _paths import add_gguf_py
            add_gguf_py()
            import gguf
            r = gguf.GGUFReader(str(head_gguf))
            t = next(t for t in r.tensors if t.name == "output.weight")
            rows = np.asarray(t.data)   # [n_vocab, row_bytes] uint8 (quantized) or floats
            ty = int(t.tensor_type)
            head = np.empty((self.vocab.size, H), np.float16)
            for s in range(0, self.vocab.size, 4096):
                ids = self.vocab[s: s + 4096]
                head[s: s + len(ids)] = dequant(ty, rows[ids], H).astype(np.float16) if ty not in (0, 1, 30) else rows[ids]
            self.head = head
            print(f"  head: output.weight {t.tensor_type.name} rows of {len(self.vocab)} draft tokens ({head.nbytes / 2**20:.0f} MiB f16)")
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, head)

    def shared(self, x):
        h = silu(x @ self.sh_g.T) * (x @ self.sh_u.T)
        return (h @ self.sh_d.T) * sigmoid(x @ self.sh_gate)[:, None]

    def mixer(self, R, per_stream=True):
        """gr_read without injection (the final mixer): R [n, hc*H] -> [n, H]"""
        n = R.shape[0]
        Rs = R.reshape(n, HC, H)
        if per_stream:
            rms = np.sqrt((Rs * Rs).mean(axis=2, keepdims=True) + EPS)
        else:
            rms = np.sqrt((Rs * Rs).mean(axis=(1, 2), keepdims=True) + EPS)
        xn = (Rs / rms).reshape(n, HC * H) * self.mx_norm
        lo = silu((bf16r(xn) @ self.mx_down.T) / HC)
        g = sigmoid(bf16r(lo) @ self.mx_up.T)
        return (xn * g).reshape(n, HC, H).mean(axis=1)

    def logits_top(self, sample):
        """the draft head's logits over the draft vocabulary, [n, n_dvocab] float32 (the f16 head in 8192-row blocks)"""
        s = np.ascontiguousarray(sample, np.float32)
        lg = np.empty((s.shape[0], self.head.shape[0]), np.float32)
        for v0 in range(0, self.head.shape[0], 8192):
            lg[:, v0: v0 + 8192] = s @ self.head[v0: v0 + 8192].astype(np.float32).T
        return lg


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def bf16r(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.view(np.float32)


# ------------------------------------------------------------------------------------------------ expert variants
class Variant:
    """expert e -> (gate [640,2560], up [640,2560], down [2560,640]) float32 for one weight variant"""

    def __init__(self, spec: str, src: mq.Src, gg: mq.Ggml, imat=None, floor=0.05):
        self.spec, self.src, self.gg, self.imat, self.floor = spec, src, gg, imat, floor
        self.bytes = 0
        if spec.startswith("rt:"):
            self.rt = Path(spec[3:])
            txt = self.rt / "experts.txt"
            self.fmt, self.lo_slot, self.hi_slot = "s2", {e: e for e in range(NE)}, {}
            if txt.exists():
                lines = txt.read_text().split("\n")
                f = lines[0].split()
                self.gu_t, self.d_t = int(f[2]), int(f[3])
                hi = list(range(NE)) if f[1] == "native" else sorted(int(v) for v in lines[1].split()[1:])
                lo = [e for e in range(NE) if e not in set(hi)]
                self.lo_slot = {e: i for i, e in enumerate(lo)}
                self.hi_slot = {e: i for i, e in enumerate(hi)}
            self.ex = np.memmap(self.rt / "experts.bin", dtype=np.uint8, mode="r")
        elif spec.startswith("tier:"):   # tier:FILE - JSON {"default": SPEC, "tiers": [[SPEC, [expert ids]], ...]}
            t = json.loads(Path(spec[5:]).read_text())
            self.default = Variant(t["default"], src, gg, imat, floor)
            self.tier_of = {}
            for sp, ids in t["tiers"]:
                v = Variant(sp, src, gg, imat, floor)
                for e in ids:
                    self.tier_of[int(e)] = v
        elif spec.startswith("gud:"):   # gud:GU_SPEC|D_SPEC - gate/up from one variant, down from another
            gs, ds = spec[4:].split("|", 1)
            self.gu_v, self.d_v = Variant(gs, src, gg, imat, floor), Variant(ds, src, gg, imat, floor)
        elif spec.startswith("mix:"):
            base, rest = spec[4:].split("+", 1)
            hiv, ids = rest.rsplit(":", 1)
            self.base = Variant(base, src, gg, imat, floor)
            self.hiv = Variant(hiv, src, gg, imat, floor)
            self.hi = {int(v) for v in Path(ids).read_text().split()}

    def imp(self, key, e):
        if self.imat is None:
            return None
        allm = self.imat[key].mean(axis=0)
        own = self.imat[key][e]
        own = own / max(float(own.mean()), 1e-30) * float(allm.mean()) if own.sum() > 0 else allm
        return ((1 - self.floor) * own + self.floor * allm).astype(np.float32)

    def expert(self, e: int):
        s = self.spec
        if s == "bf16":
            return self.src.expert(e)
        if s.startswith("mix:"):
            return (self.hiv if e in self.hi else self.base).expert(e)
        if s.startswith("tier:"):
            return self.tier_of.get(e, self.default).expert(e)
        if s.startswith("gud:"):
            g, u, _ = self.gu_v.expert(e)
            return g, u, self.d_v.expert(e)[2]
        if s.startswith("rt:"):
            if e in self.hi_slot:
                L = native_layout(self.gu_t, self.d_t, self.gg)
                base = len(self.lo_slot) * mq.BLOB + self.hi_slot[e] * L["bytes"]
                b = np.asarray(self.ex[base: base + L["bytes"]])
                g = dequant(self.gu_t, b[: L["up_off"]].reshape(FF, -1), H)
                u = dequant(self.gu_t, b[L["up_off"]: L["down_off"]].reshape(FF, -1), H)
                d = dequant(self.d_t, b[L["down_off"]:].reshape(H, -1), FF)
                return g, u, d
            base = self.lo_slot[e] * mq.BLOB
            return s2_decode(np.asarray(self.ex[base: base + mq.BLOB]))
        g, u, d = self.src.expert(e)
        weighted = s.endswith(":w")
        core = s[:-2] if weighted else s
        ig = self.imp("gu", e) if weighted else None
        idn = self.imp("down", e) if weighted else None
        if core == "s2":
            return (mq.dq_q2_0(mq.q2_0(g, ig), H), mq.dq_q2_0(mq.q2_0(u, ig), H), mq.dq_q2_0(mq.q2_0(d, idn), FF))
        if core.startswith("q:"):
            gt, dt = (mq.tid(t) for t in core[2:].split("/"))
            return (dequant(gt, mq.quant_rows(self.gg, gt, g, ig), H), dequant(gt, mq.quant_rows(self.gg, gt, u, ig), H),
                    dequant(dt, mq.quant_rows(self.gg, dt, d, idn), FF))
        raise SystemExit(f"unknown variant {s}")


def native_layout(gu_t, d_t, gg):
    gu_row, d_row = gg.row_bytes(gu_t, H), gg.row_bytes(d_t, FF)
    up = FF * gu_row
    return {"up_off": up, "down_off": 2 * up, "bytes": 2 * up + H * d_row}


def s2_decode(blob: np.ndarray):
    """cpu::BLOB -> (gate, up, down) float32"""
    ncg, ncd = 2 * FF * (H // 64), H * (FF // 64)
    codes_gu = blob[: ncg * 16].reshape(2 * FF, H // 64, 16)
    codes_d = blob[ncg * 16: ncg * 16 + ncd * 16].reshape(H, FF // 64, 16)
    o = ncg * 16 + ncd * 16
    sc_gu = blob[o: o + ncg * 2].reshape(2 * FF, H // 64, 2)
    sc_d = blob[o + ncg * 2: o + ncg * 2 + ncd * 2].reshape(H, FF // 64, 2)
    gu = mq.dq_q2_0(np.concatenate([sc_gu, codes_gu], axis=2), H)
    d = mq.dq_q2_0(np.concatenate([sc_d, codes_d], axis=2), FF)
    return gu[0::2], gu[1::2], d


# ------------------------------------------------------------------------------------------------ the replay
def moe(cap: Cap, rows: np.ndarray, variants: list[Variant], mixed, ids, w, progress=True):
    """routed experts' weighted sum per variant: [len(variants), n, H] (expert-major: each variant's expert is made
    once, for every step that routed it)"""
    n = len(rows)
    ys = np.zeros((len(variants), n, H), np.float32)
    by_e = {}
    for r in range(n):
        for k in range(K):
            by_e.setdefault(int(ids[r, k]), []).append((r, k))
    t0 = time.time()
    for ei, (e, lst) in enumerate(sorted(by_e.items())):
        rr = np.array([a for a, _ in lst]); kk = np.array([b for _, b in lst])
        x = mixed[rr]
        wt = w[rr, kk][:, None]
        for vi, v in enumerate(variants):
            g, u, d = v.expert(e)
            h = silu(x @ g.T) * (x @ u.T)
            ys[vi, rr] += wt * (h @ d.T)
        if progress and ei % 64 == 0:
            print(f"    experts {ei}/{len(by_e)} ({time.time() - t0:.0f} s)", flush=True)
    return ys


def draft_of(fx: Fixed, R, inj, y):
    w = 2.0 * sigmoid(inj / HC)                       # gr_write: every stream += y * 2 sigmoid(inject / hc)
    R2 = R.reshape(-1, HC, H) + y[:, None, :] * w[:, :, None]
    s = fx.mixer(R2.reshape(-1, HC * H))
    lg = fx.logits_top(s)
    top = lg.argmax(axis=1)
    m = lg.max(axis=1, keepdims=True)
    p = np.exp(lg - m)
    z = p.sum(axis=1)
    return fx.vocab[top], (1.0 / z).astype(np.float32), lg, m[:, 0], np.log(z), s


def load_common(a, need_head=True):
    src = mq.Src(Path(a.src))
    cap = Cap(a.cap.split(","), a.offset, a.max_steps, a.max_chain)
    print(f"  {len(cap)} steps, position offset {cap.off}, chain steps {int(cap.j.sum())}")
    fx = Fixed(src, Path(a.rt), Path(a.vocab), Path(a.head) if need_head else None, a.head_cache)
    gg = mq.Ggml(a.ggml_lib or mq.default_ggml_lib())
    return src, cap, fx, gg


def cmd_check(a):
    src, cap, fx, gg = load_common(a)
    idx = np.arange(min(len(cap), a.n))
    mixed, ids, w = cap.field(idx, "mixed"), cap.field(idx, "ids"), cap.field(idx, "w")
    R, inj, y_gpu, s_gpu = cap.field(idx, "R"), cap.field(idx, "inj"), cap.field(idx, "y"), cap.field(idx, "sample")
    # routing
    lg = mixed @ fx.router.T
    p = np.exp(lg - lg.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
    top = np.argsort(-p, axis=1)[:, :K]
    same = np.mean([set(top[i]) == set(ids[i]) for i in range(len(idx))])
    wt = np.take_along_axis(p, ids.astype(np.int64), axis=1); wt /= wt.sum(axis=1, keepdims=True)
    print(f"router: same top-10 set {same:.3f}, weight max abs diff {np.abs(wt - w).max():.2e}")
    live = Variant("rt:" + a.rt, src, gg)
    ys = moe(cap, idx, [live], mixed, ids, w, progress=False)[0] + fx.shared(mixed)
    rel = np.linalg.norm(ys - y_gpu, axis=1) / np.maximum(np.linalg.norm(y_gpu, axis=1), 1e-30)
    print(f"MoE + shared vs the GPU's y: median rel {np.median(rel):.2e}, p95 {np.percentile(rel, 95):.2e}")
    for ps in (True, False):
        w2 = 2.0 * sigmoid(inj / HC)
        R2 = R.reshape(-1, HC, H) + y_gpu[:, None, :] * w2[:, :, None]
        s = fx.mixer(R2.reshape(-1, HC * H), per_stream=ps)
        rel = np.linalg.norm(s - s_gpu, axis=1) / np.maximum(np.linalg.norm(s_gpu, axis=1), 1e-30)
        print(f"final mixer (per-stream norm {ps}) vs the GPU's head input: median rel {np.median(rel):.2e}, p95 {np.percentile(rel, 95):.2e}")
    lg = fx.logits_top(s_gpu)
    top = fx.vocab[lg.argmax(axis=1)]
    gpu = cap.gpu_out[idx]
    tgt = cap.target[idx]
    ok = tgt >= 0
    print(f"head ({a.head}) top-1 on the GPU's head input == the GPU's draft (2-bit proxy head): {np.mean(top == gpu):.3f}")
    print(f"accept rate of the GPU's drafts vs emitted: {np.mean(gpu[ok] == tgt[ok]):.3f}; this head's: {np.mean(top[ok] == tgt[ok]):.3f}")


def cmd_imatrix(a):
    src, cap, fx, gg = load_common(a, need_head=False)
    gu = np.zeros((NE, H), np.float64); dn = np.zeros((NE, FF), np.float64); cnt = np.zeros(NE, np.int64)
    n = len(cap)
    allidx = np.arange(n)
    mixed, ids, w = cap.field(allidx, "mixed"), cap.field(allidx, "ids"), cap.field(allidx, "w")
    by_e = {}
    for r in range(n):
        for k in range(K):
            by_e.setdefault(int(ids[r, k]), []).append((r, k))
    t0 = time.time()
    for ei, (e, lst) in enumerate(sorted(by_e.items())):
        rr = np.array([x for x, _ in lst]); kk = np.array([y for _, y in lst])
        x = mixed[rr]; w2 = (w[rr, kk] ** 2)[:, None]
        g, u, d = src.expert(e)
        h = silu(x @ g.T) * (x @ u.T)
        gu[e] = (w2 * x * x).sum(axis=0)
        dn[e] = (w2 * h * h).sum(axis=0)
        cnt[e] = len(lst)
        if ei % 64 == 0:
            print(f"  experts {ei}/{len(by_e)} ({time.time() - t0:.0f} s)", flush=True)
    gate = sigmoid(mixed @ fx.sh_gate)[:, None] ** 2
    sg = (gate * mixed * mixed).sum(axis=0)
    hs = silu(mixed @ fx.sh_g.T) * (mixed @ fx.sh_u.T)
    sd = (gate * hs * hs).sum(axis=0)
    np.savez(a.out, gu=gu.astype(np.float32), down=dn.astype(np.float32), count=cnt, shexp_gu=sg.astype(np.float32),
             shexp_down=sd.astype(np.float32))
    used = cnt > 0
    order = np.sort(cnt)[::-1]
    print(f"wrote {a.out}: {int(cnt.sum())} routed samples over {n} steps, {int(used.sum())} experts used; the top 64 "
          f"experts take {order[:64].sum() / cnt.sum():.3f} of the routes, top 128 {order[:128].sum() / cnt.sum():.3f}, "
          f"top 256 {order[:256].sum() / cnt.sum():.3f}")


def cmd_score(a):
    src, cap, fx, gg = load_common(a)
    imat = dict(np.load(a.imatrix)) if a.imatrix else None
    names = a.variants.split(",")
    names = ["bf16"] + [v for v in dict.fromkeys(names) if v != "bf16"]   # the reference first, each variant once
    variants = [Variant(v, src, gg, imat) for v in names]
    n = len(cap)
    allidx = np.arange(n)
    mixed, ids, w = cap.field(allidx, "mixed"), cap.field(allidx, "ids"), cap.field(allidx, "w")
    print(f"  routed experts for {len(names)} variants over {n} steps ({time.time() - T0:.0f} s)", flush=True)
    ys = moe(cap, allidx, variants, mixed, ids, w)
    sh = fx.shared(mixed)
    del mixed
    pos = {int(t): i for i, t in enumerate(fx.vocab)}
    res = {v: {"top_ref": 0, "acc": 0, "acc_j": [0, 0], "n_j": [0, 0], "lp": 0.0, "conf": 0.0, "kl": 0.0, "acc_gated": 0,
               "drafted_gated": 0, "gpu_same": 0, "hit": np.zeros(n, bool), "ghit": np.zeros(n, bool),
               "pass": np.zeros(n, bool), "conf_all": np.zeros(n, np.float32)} for v in names}
    tot = 0
    for s0 in range(0, n, a.chunk):
        idx = np.arange(s0, min(n, s0 + a.chunk))
        R, inj = cap.field(idx, "R"), cap.field(idx, "inj")
        tgt = cap.target[idx]
        ok = tgt >= 0
        ti = np.array([pos.get(int(t), -1) for t in tgt])
        ref = ref_lsm = None
        for vi, v in enumerate(names):
            top, conf, lg, m, lz, _ = draft_of(fx, R, inj, ys[vi, idx] + sh[idx])
            lsm = lg - m[:, None] - lz[:, None]
            del lg
            if ref is None:
                ref, ref_lsm = top, lsm
            r = res[v]
            r["top_ref"] += int((top == ref).sum())
            r["gpu_same"] += int((top == cap.gpu_out[idx]).sum())
            r["acc"] += int((top[ok] == tgt[ok]).sum())
            for j in (0, 1):
                sel = ok & (cap.j[idx] == j)
                r["acc_j"][j] += int((top[sel] == tgt[sel]).sum()); r["n_j"][j] += int(sel.sum())
            good = ok & (ti >= 0)
            r["lp"] += float(lsm[good, ti[good]].sum())
            r["conf"] += float(conf.sum())
            if vi > 0:
                r["kl"] += float((np.exp(ref_lsm) * (ref_lsm - lsm)).sum())
            gate = conf >= a.min_p
            r["conf_all"][idx] = conf
            r["hit"][idx] = ok & (top == tgt)
            r["pass"][idx] = gate
            r["ghit"][idx] = gate & ok & (top == tgt)
            r["drafted_gated"] += int((gate & ok).sum())
            r["acc_gated"] += int((gate & ok & (top == tgt)).sum())
        tot += len(idx)
        print(f"  heads {tot}/{n} steps ({time.time() - T0:.0f} s)", flush=True)
    nok = int((cap.target >= 0).sum())
    ndraftable = int(sum(1 for t in cap.target if t >= 0 and int(t) in pos))
    out = {"_meta": {"steps": tot, "targets": nok, "draftable_targets": ndraftable, "offset": cap.off,
                     "gpu_accept": float(np.mean(cap.gpu_out[cap.target >= 0] == cap.target[cap.target >= 0]))}}
    print(f"\n{tot} steps, {nok} with an emitted target ({ndraftable} in the draft vocabulary); the GPU's own drafts "
          f"(2-bit proxy head) accepted {out['_meta']['gpu_accept']:.4f}")
    print(f"{'variant':58s} =bf16   accept  acc_j0  acc_j1  logp(t)  conf    KL      p>={a.min_p}: drafted acc")
    for v in names:
        r = res[v]
        out[v] = {"top1_vs_bf16": r["top_ref"] / tot, "accept": r["acc"] / nok,
                  "accept_j0": r["acc_j"][0] / max(r["n_j"][0], 1), "accept_j1": r["acc_j"][1] / max(r["n_j"][1], 1),
                  "logp_target": r["lp"] / max(ndraftable, 1), "conf": r["conf"] / tot, "kl": r["kl"] / tot,
                  "gated_drafted": r["drafted_gated"] / nok, "gated_accept": r["acc_gated"] / max(r["drafted_gated"], 1),
                  "gated_hits": r["acc_gated"] / nok, "same_as_gpu": r["gpu_same"] / tot}
        o = out[v]
        print(f"{v[-58:]:58s} {o['top1_vs_bf16']:.4f}  {o['accept']:.4f}  {o['accept_j0']:.4f}  {o['accept_j1']:.4f}  "
              f"{o['logp_target']:.4f}  {o['conf']:.4f}  {o['kl']:.5f}  {o['gated_drafted']:.4f} {o['gated_accept']:.4f}")
    # per chain depth, on prefix-correct steps: P(accepted), P(accepted and p >= min_p); the accepted length a round
    # would get, sum_k prod_{i<=k} a_i (teacher-forced: each depth on the live drafter's own chain state)
    md = int(cap.depth.max()) + 1 if len(cap) else 1
    ok_all = cap.target >= 0
    print(f"\nprefix-correct steps per depth: " + " ".join(str(int(((cap.depth == k) & cap.pc & ok_all).sum())) for k in range(md)))
    gates = [float(g) for g in a.gates.split(",") if g]
    print(f"{'variant':58s} E[L]   E[L|p>={a.min_p}]  " + "".join(f"p>={g:<5}" for g in gates)
          + " per-depth acceptance (prefix-correct)")
    for v in names:
        r = res[v]
        a_k, g_k = [], []
        gk = {g: [] for g in gates}
        for k in range(md):
            sel = (cap.depth == k) & cap.pc & ok_all
            a_k.append(float(r["hit"][sel].mean()) if sel.any() else 0.0)
            g_k.append(float(r["ghit"][sel].mean()) if sel.any() else 0.0)
            for g in gates:
                gk[g].append(float((r["hit"][sel] & (r["conf_all"][sel] >= g)).mean()) if sel.any() else 0.0)
        el = float(np.sum(np.cumprod(a_k)))
        eg = float(np.sum(np.cumprod(g_k)))
        egs = {g: float(np.sum(np.cumprod(gk[g]))) for g in gates}
        out[v].update({"acc_depth_pc": a_k, "gacc_depth_pc": g_k, "EL": el, "EL_gated": eg,
                       "EL_gated_at": {str(g): egs[g] for g in gates}})
        print(f"{v[-58:]:58s} {el:.3f}  {eg:.3f}         " + "".join(f"{egs[g]:<8.3f}" for g in gates)
              + " ".join(f"{x:.3f}" for x in a_k))
    pref = names[1] if len(names) > 1 else names[0]   # paired against the first non-BF16 variant (McNemar counts)
    print(f"\npaired vs {pref}: steps this variant's draft is accepted and {pref}'s is not (+), and the reverse (-); "
          f"the same for gated drafts")
    for v in names:
        hv, hp = res[v]["hit"], res[pref]["hit"]
        gv, gp = res[v]["ghit"], res[pref]["ghit"]
        out[v].update({"vs": pref, "wins": int((hv & ~hp).sum()), "losses": int((~hv & hp).sum()),
                       "gated_wins": int((gv & ~gp).sum()), "gated_losses": int((~gv & gp).sum())})
        print(f"{v[-58:]:58s} +{out[v]['wins']:5d} -{out[v]['losses']:5d}   gated +{out[v]['gated_wins']:5d} -{out[v]['gated_losses']:5d}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


def cmd_rank(a):
    """per expert: the route-weighted output error of the base and the candidate format against BF16, on the steps
    that routed it; gain = the error removed, per extra byte"""
    src, cap, fx, gg = load_common(a, need_head=False)
    imat = dict(np.load(a.imatrix)) if a.imatrix else None
    base, cand = Variant(a.base, src, gg, imat), Variant(a.cand, src, gg, imat)
    n = len(cap)
    idx = np.arange(n)
    by_e = {}
    for s0 in range(0, n, a.chunk):
        ii = idx[s0: s0 + a.chunk]
        ids, w = cap.field(ii, "ids"), cap.field(ii, "w")
        for r in range(len(ii)):
            for k in range(K):
                by_e.setdefault(int(ids[r, k]), []).append((int(ii[r]), float(w[r, k])))
    out = []
    t0 = time.time()
    for ei, (e, lst) in enumerate(sorted(by_e.items())):
        rr = np.array([x for x, _ in lst]); wt = np.array([y for _, y in lst], np.float32)[:, None]
        if len(rr) > a.max_per_expert:
            sel = np.random.default_rng(e).choice(len(rr), a.max_per_expert, replace=False)
            rr, wt = rr[sel], wt[sel]
            scale = len(lst) / a.max_per_expert
        else:
            scale = 1.0
        x = cap.field(rr, "mixed")
        outs = []
        for v in (Variant("bf16", src, gg), base, cand):
            g, u, d = v.expert(e)
            outs.append(wt * ((silu(x @ g.T) * (x @ u.T)) @ d.T))
        eb = float(((outs[1] - outs[0]) ** 2).sum()) * scale
        ec = float(((outs[2] - outs[0]) ** 2).sum()) * scale
        out.append({"expert": e, "routes": len(lst), "route_w": float(sum(y for _, y in lst)), "err_base": eb, "err_cand": ec})
        if ei % 64 == 0:
            print(f"  {ei}/{len(by_e)} ({time.time() - t0:.0f} s)", flush=True)
    out.sort(key=lambda r: -(r["err_base"] - r["err_cand"]))
    Path(a.out).write_text(json.dumps({"base": a.base, "cand": a.cand, "experts": out}, indent=0))
    tot_b = sum(r["err_base"] for r in out)
    acc = 0.0
    for k in (16, 32, 64, 96, 128, 192, 256, 384, 512):
        acc = sum(r["err_base"] - r["err_cand"] for r in out[:k])
        print(f"  top {k:3d} experts upgraded: {acc / tot_b:.3f} of the base's route-weighted output error removed")


T0 = time.time()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "imatrix", "score", "rank"])
    ap.add_argument("--cap", required=True)
    ap.add_argument("--src", default=str(Path.home() / "Strata-data/mtp"))
    ap.add_argument("--rt", default=str(Path.home() / "Strata-data/mtp/rt"))
    ap.add_argument("--vocab", default=str(Path(__file__).resolve().parents[1] / "data/draft_vocab_en.bin"))
    ap.add_argument("--head", default=str(Path.home() / "Strata-data/models/swift-abl-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf"))
    ap.add_argument("--ggml-lib")
    ap.add_argument("--head-cache", default=str(Path.home() / "inbox/agents/claude/mtpq/cache"),
                    help="where the gathered f16 draft head is kept between runs")
    ap.add_argument("--offset", type=int)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-chain", type=int, default=8, help="the engine's --spec: chain depth never reaches this")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--variants", default="rt:" + str(Path.home() / "Strata-data/mtp/rt"))
    ap.add_argument("--imatrix")
    ap.add_argument("--min-p", type=float, default=0.7)
    ap.add_argument("--gates", default="0.4,0.5,0.7", help="score: gated E[L] at each of these draft thresholds too")
    ap.add_argument("--base", default="s2")
    ap.add_argument("--cand", default="q:q4_0/q4_0")
    ap.add_argument("--max-per-expert", type=int, default=400)
    ap.add_argument("--out")
    a = ap.parse_args()
    {"check": cmd_check, "imatrix": cmd_imatrix, "score": cmd_score, "rank": cmd_rank}[a.cmd](a)


if __name__ == "__main__":
    main()
