#!/usr/bin/env python3
"""Per-tensor sensitivity for the mixed Qwen-abl target, CPU only.

For every quantized tensor of shard 1 whose bytes differ between the Qwen-abl tiers (IQ2_XS / IQ3_XXS / IQ3_S),
each distinct variant's reconstruction error against the BF16 original (unsloth Qwen3.8-Flash-Next BF16):
  rel_w  imatrix-weighted: sum_ij a_j (W^_ij - W_ij)^2 / sum_ij a_j W_ij^2, a_j = in_sum2_j / count (mean x_j^2);
         routed experts: per expert with its own a, then usage-weighted (count_e) over a fixed sample of experts
         (every 16th by usage rank: 32 of 512, spanning the usage distribution)
  rel_u  the same without the imatrix (a = 1, experts unweighted)
output.weight / token_embd have no imatrix rows: rel_w = rel_u over a fixed sample of 16384 rows.
Caveat: ffn_down_exps is abliterated (a rank-1 edit) in every Qwen-abl tier; its error against the non-abliterated
BF16 includes that edit in every variant alike.

usage: sens.py --tiers iq2xs=SHARD1 iq3xxs=SHARD1 iq3s=SHARD1 --bf16 BF16_SHARD1 --imatrix IMATRIX --out sens.jsonl
       [--workers 2] [--only REGEX]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
import time

import numpy as np

sys.path.insert(0, "/home/ronald_rump/Repos/llama.cpp-ggml-org/gguf-py")
sys.path.insert(0, "/home/ronald_rump/Strata_donttouch/tools")
import gguf_reader as G  # noqa: E402
from gguf import GGMLQuantizationType as Q, quants  # noqa: E402

FLOAT = {"F32", "F16", "BF16"}
N_EXP_SAMPLE = 32
N_ROW_SAMPLE = 16384


def shards(first: str) -> list[str]:
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", first)
    return [f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf" for i in range(1, int(m.group(2)) + 1)] if m else [first]


class Src:
    """name -> (memmap, absolute data offset, TensorInfo) over every shard of a model"""

    def __init__(self, first: str, all_shards: bool = True):
        self.t = {}
        for p in (shards(first) if all_shards else [first]):
            g = G.GGUFFile(p)
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            for t in g.tensors:
                self.t[t.name] = (mm, g.data_start + t.offset, t)

    def rows(self, name: str, r0: int, r1: int, plane: int = 0) -> np.ndarray:
        """rows [r0, r1) of 2-D plane `plane` (an expert), dequantized to float32 (n_rows, ne0)"""
        mm, base, t = self.t[name]
        ne0, ne1 = t.shape[0], t.shape[1]
        be, bb = G.BLOCK_GEOMETRY[t.type_name]
        rowb = ne0 // be * bb
        off = base + (plane * ne1 + r0) * rowb
        raw = np.asarray(mm[off: off + (r1 - r0) * rowb]).reshape(r1 - r0, rowb)
        if t.type_name == "BF16":
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        if t.type_name == "F32":
            return raw.view(np.float32).copy()
        if t.type_name == "F16":
            return raw.view(np.float16).astype(np.float32)
        return quants.dequantize(raw, Q[t.type_name]).reshape(r1 - r0, ne0)

    def pick_rows(self, name: str, idx: np.ndarray) -> np.ndarray:
        return np.concatenate([self.rows(name, int(i), int(i) + 1) for i in idx])


def tensor_bytes(t) -> int:
    return t.expected_bytes()


G_STATE = {}


def init(cfg):
    G_STATE["tiers"] = {k: Src(v, all_shards=False) for k, v in cfg["tiers"].items()}
    G_STATE["bf16"] = Src(cfg["bf16"])
    G_STATE["imat"] = Src(cfg["imatrix"], all_shards=False)


def imat(name: str):
    im = G_STATE["imat"]
    k = name + ".in_sum2"
    if k not in im.t:
        return None, None
    mm, base, t = im.t[k]
    n = 1
    for s in t.shape: n *= s
    s2 = np.frombuffer(mm[base: base + 4 * n], dtype=np.float32).reshape(list(reversed(t.shape)))
    mm, base, t = im.t[name + ".counts"]
    n = 1
    for s in t.shape: n *= s
    c = np.frombuffer(mm[base: base + 4 * n], dtype=np.float32).reshape(-1)
    return s2.astype(np.float64), c.astype(np.float64)


def err_pair(Wq: np.ndarray, W: np.ndarray, a: np.ndarray | None):
    D = (Wq - W).astype(np.float64)
    W = W.astype(np.float64)
    d2, w2 = (D * D).sum(0), (W * W).sum(0)        # per input column
    if a is None:
        return d2.sum(), w2.sum(), d2.sum(), w2.sum()
    return float(d2 @ a), float(w2 @ a), float(d2.sum()), float(w2.sum())


def job(item):
    name, variants = item           # variants: {label: tier key} (one tier per distinct byte content)
    T, B = G_STATE["tiers"], G_STATE["bf16"]
    t0 = time.time()
    tb = B.t[name][2]
    out = {"name": name, "variants": {}}
    s2, cnt = imat(name)
    if len(tb.shape) == 3:          # routed experts [ne0, ne1, n_expert]
        ne1, ne = tb.shape[1], tb.shape[2]
        use = cnt if cnt is not None and cnt.size == ne else np.ones(ne)
        order = np.argsort(-use, kind="stable")
        sample = order[8::16][:N_EXP_SAMPLE]
        for lab, tier in variants.items():
            ew = sw = eu = su = 0.0
            for e in sample:
                W = B.rows(name, 0, ne1, int(e))
                Wq = T[tier].rows(name, 0, ne1, int(e))
                a = None
                if s2 is not None and cnt is not None and cnt[e] > 0:
                    a = s2[e] / cnt[e]
                ewe, swe, eue, sue = err_pair(Wq, W, a)
                ew += use[e] * ewe; sw += use[e] * swe; eu += eue; su += sue
            t = T[tier].t[name][2]
            out["variants"][lab] = {"type": t.type_name, "bytes": tensor_bytes(t), "rel_w": ew / sw, "rel_u": eu / su}
        out["sampled"] = int(len(sample))
        out["usage_share"] = float(use[sample].sum() / use.sum())
    else:
        ne1 = tb.shape[1] if len(tb.shape) > 1 else 1
        a = None
        if s2 is not None:
            a = s2.reshape(-1) / max(cnt.reshape(-1)[0], 1.0)
        if ne1 > N_ROW_SAMPLE:
            idx = np.sort(np.random.default_rng(1234).choice(ne1, N_ROW_SAMPLE, replace=False))
            W = B.pick_rows(name, idx)
        else:
            idx = None
            W = B.rows(name, 0, ne1)
        for lab, tier in variants.items():
            Wq = T[tier].pick_rows(name, idx) if idx is not None else T[tier].rows(name, 0, ne1)
            ew, sw, eu, su = err_pair(Wq, W, a)
            t = T[tier].t[name][2]
            out["variants"][lab] = {"type": t.type_name, "bytes": tensor_bytes(t), "rel_w": ew / sw, "rel_u": eu / su}
        out["rows_sampled"] = int(len(idx)) if idx is not None else ne1
    out["imatrix"] = s2 is not None
    out["secs"] = round(time.time() - t0, 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", required=True)
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--tables", required=True, help="tcmp.py tables.json (byte hashes per tier)")
    ap.add_argument("--hash-keys", nargs="+", required=True, help="tier=tables key, e.g. iq2xs=qiq2xs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    cfg = {"tiers": dict(x.split("=", 1) for x in a.tiers), "bf16": a.bf16, "imatrix": a.imatrix}
    hk = dict(x.split("=", 1) for x in a.hash_keys)
    tab = json.load(open(a.tables))
    order = list(cfg["tiers"])
    names = [n for n, v in tab[hk[order[0]]].items() if v["type"] not in FLOAT and n != "per_layer_token_embd.weight"]
    items = []
    for n in names:
        if a.only and not re.search(a.only, n):
            continue
        seen, variants = {}, {}
        for tier in order:
            h = (tab[hk[tier]][n]["type"], tab[hk[tier]][n]["hash"])
            if h in seen:
                continue
            seen[h] = tier
            variants[tier] = tier
        if len(variants) > 1:
            items.append((n, variants))
    # heaviest first (experts), so the pool's tail is short
    items.sort(key=lambda it: (0 if "_exps" in it[0] else 1, it[0]))
    print(f"{len(items)} tensors with more than one variant", flush=True)
    with mp.get_context("fork").Pool(a.workers, initializer=init, initargs=(cfg,)) as pool, open(a.out, "w") as fo:
        for i, r in enumerate(pool.imap_unordered(job, items)):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if i % 20 == 0:
                print(f"{i + 1}/{len(items)} {r['name']} {r['secs']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
