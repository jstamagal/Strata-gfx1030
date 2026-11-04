"""tools/mtp_head.py - how many draft-vocabulary rows the MTP draft head needs.

The draft head scores the draft vocabulary (--mtp-draft-vocab, data/draft_vocab_en.bin: 40,525 ids) every drafter
step, through the fitted 2-bit proxy (~800 B a row) plus an exact rescore of its top rows; its bytes scale with the
rows.  A smaller vocabulary reads fewer bytes a step and misses the targets it leaves out.

    rank   order the base vocabulary: by the verifier's emitted tokens in --train captures, then by token counts
           in --text files (code and prose: a tie-break for tokens the captures never emitted), then by id
    study  replay the head on held-out captures (the recorded head input, `sample`, against the verifier's own
           Q6_K rows: the draft head's exact scores) for vocabularies of the first N ranked ids: out-of-vocabulary
           targets, accepted drafts, gated drafts (p >= --min-p over that vocabulary), per-depth acceptance on
           prefix-correct steps, E[L] and gated E[L]
    write  the first N ranked ids, sorted by id, as an --mtp-draft-vocab file

    python tools/mtp_head.py rank --train CAP[,CAP] --text DIR_OR_FILE[,...] --out rank.npz
    python tools/mtp_head.py study --rank rank.npz --cap CAP[,CAP] --sizes 8192,16384,24576,32768,40525
    python tools/mtp_head.py write --rank rank.npz --size 16384 --out draft_vocab_16k.bin
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_quant as mq  # noqa: E402
import mtp_score as ms  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HEAD_GGUF = Path.home() / "Strata-data/models/swift-abl-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf"
TEXT_EXT = {".cpp", ".hpp", ".h", ".cu", ".cuh", ".py", ".md", ".rs", ".ts", ".js", ".json", ".txt", ".sh", ".toml"}


def text_files(spec: str, limit_bytes: int):
    files = []
    for p in (Path(x) for x in spec.split(",") if x):
        files += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix in TEXT_EXT) if p.is_dir() else [p]
    out, tot = [], 0
    step = max(1, len(files) // 4000)   # spread over the tree, not the first directory
    for f in files[::step]:
        try:
            n = f.stat().st_size
        except OSError:
            continue
        if n > 512 * 1024:
            continue
        out.append(f); tot += n
        if tot >= limit_bytes:
            break
    return out, tot


def cmd_rank(a):
    t0 = time.time()
    base = np.fromfile(a.vocab, dtype="<i4")
    train = [Path(p) for p in a.train.split(",") if p]
    tc = Counter()
    for d in train:
        t = np.fromfile(d / "tokens.bin", dtype=ms.TOK_DT)
        t = t[t["cell"] >= 0]
        tc.update(int(x) for x in t["tok"])
    xc = Counter()
    nbytes = 0
    if a.text:
        import strata_tokenizer as ST
        tok = ST.Tokenizer.from_gguf(str(a.gguf))
        files, nbytes = text_files(a.text, a.text_bytes)
        for i, f in enumerate(files):
            try:
                xc.update(tok.encode(f.read_text(encoding="utf-8", errors="replace")))
            except Exception as e:   # (a file the tokenizer cannot take: skipped, counted)
                print(f"  skipped {f}: {e}", flush=True)
            if i % 200 == 0:
                print(f"  text {i}/{len(files)} files ({time.time() - t0:.0f} s)", flush=True)
    keys = np.array([(-tc.get(int(v), 0), -xc.get(int(v), 0), int(v)) for v in base],
                    dtype=[("t", "<i8"), ("x", "<i8"), ("id", "<i8")])
    order = np.argsort(keys, order=("t", "x", "id"))
    ranked = base[order]
    seen = int(sum(1 for v in base if tc.get(int(v), 0) > 0))
    np.savez(a.out, ranked=ranked, train_counts=np.array([tc.get(int(v), 0) for v in ranked], np.int64),
             text_counts=np.array([xc.get(int(v), 0) for v in ranked], np.int64),
             meta=json.dumps({"train": [str(p) for p in train], "text": a.text, "text_bytes": nbytes,
                              "train_tokens": int(sum(tc.values())), "base": str(a.vocab)}))
    bset = set(base.tolist())
    outside = sum(c for t, c in tc.items() if t not in bset)
    print(f"ranked {len(base)} ids: {seen} emitted in the training captures ({sum(tc.values())} tokens, {outside} of them "
          f"outside the base vocabulary), {sum(1 for v in base if xc.get(int(v), 0) > 0)} in {nbytes} bytes of text "
          f"({time.time() - t0:.0f} s) -> {a.out}")
    return 0


def cmd_study(a):
    t0 = time.time()
    gates = [float(g) for g in a.gates.split(",") if g]
    rk = np.load(a.rank)
    meta = json.loads(str(rk["meta"]))
    ranked = rk["ranked"]
    cap_dirs = [Path(p) for p in a.cap.split(",")]
    ms.check_disjoint([Path(p) for p in meta["train"]], {"the held-out caps": cap_dirs})
    src = mq.Src(Path(a.src))
    fx = ms.Fixed(src, Path(a.rt), Path(a.vocab), HEAD_GGUF, a.head_cache)
    base = fx.vocab
    pos = {int(t): i for i, t in enumerate(base)}
    rank_pos = np.array([pos[int(t)] for t in ranked])   # head row of the k-th ranked id
    cap = ms.Cap([str(p) for p in cap_dirs], a.offset, a.max_steps)
    n = len(cap)
    sizes = sorted({min(int(s), len(base)) for s in a.sizes.split(",")})
    in_n = {N: np.zeros(len(base), bool) for N in sizes}
    for N in sizes:
        in_n[N][rank_pos[:N]] = True
    tgt = cap.target
    ok = tgt >= 0
    ti = np.array([pos.get(int(t), -1) for t in tgt])
    res = {N: {"hit": np.zeros(n, bool), "ghit": np.zeros(n, bool), "p": np.zeros(n, np.float32), "oov": 0} for N in sizes}
    gpu_same = 0
    for s0 in range(0, n, a.chunk):
        idx = np.arange(s0, min(n, s0 + a.chunk))
        lg = fx.logits_top(cap.field(idx, "sample"))
        full_top = lg.argmax(axis=1)
        gpu_same += int((base[full_top] == cap.gpu_out[idx]).sum())
        for N in sizes:
            m = np.where(in_n[N][None, :], lg, -np.inf)
            top = m.argmax(axis=1)
            mx = m[np.arange(len(idx)), top]
            p = 1.0 / np.exp(m - mx[:, None]).sum(axis=1)
            t_ok = ok[idx]
            hit = t_ok & (ti[idx] == top)
            res[N]["hit"][idx] = hit
            res[N]["ghit"][idx] = hit & (p >= a.min_p)
            res[N]["p"][idx] = p
            res[N]["oov"] += int((t_ok & ((ti[idx] < 0) | ~in_n[N][np.maximum(ti[idx], 0)])).sum())
        print(f"  {idx[-1] + 1}/{n} steps ({time.time() - t0:.0f} s)", flush=True)
    md = int(cap.depth.max()) + 1
    nok = int(ok.sum())
    out = {"_meta": {"caps": [str(p) for p in cap_dirs], "steps": n, "targets": nok, "rank": a.rank, "rank_meta": meta,
                     "exact_head_top1_eq_gpu_draft": gpu_same / n, "min_p": a.min_p}}
    print(f"\n{n} steps, {nok} with an emitted target; the exact head's top-1 equals the GPU's (2-bit proxy + rescore) "
          f"draft on {gpu_same / n:.4f}")
    print(f"{'rows':>6s} {'MiB proxy':>9s}  {'oov':>6s}  {'accept':>6s}  {'gated':>6s}  {'E[L]':>6s}  {'gE[L]':>6s}  "
          f"gE[L] vs {sizes[-1]}  " + "".join(f"p>={g:<4} vs{sizes[-1]:<6d}" for g in gates) + " per-depth gated (prefix-correct)")
    ref = None
    refs = {}
    for N in reversed(sizes):
        r = res[N]
        g_k, a_k = [], []
        for k in range(md):
            sel = (cap.depth == k) & cap.pc & ok
            a_k.append(float(r["hit"][sel].mean()) if sel.any() else 0.0)
            g_k.append(float(r["ghit"][sel].mean()) if sel.any() else 0.0)
        el, eg = float(np.sum(np.cumprod(a_k))), float(np.sum(np.cumprod(g_k)))
        egs = {}
        for g in gates:
            gk = []
            for k in range(md):
                sel = (cap.depth == k) & cap.pc & ok
                gk.append(float((r["hit"][sel] & (r["p"][sel] >= g)).mean()) if sel.any() else 0.0)
            egs[str(g)] = float(np.sum(np.cumprod(gk)))
        ref = eg if ref is None else ref
        refs = refs or dict(egs)
        o = {"oov": r["oov"] / nok, "accept": float(r["hit"].sum()) / nok, "gated": float(r["ghit"].sum()) / nok, "EL": el,
             "EL_gated": eg, "EL_gated_at": egs, "gacc_depth_pc": g_k, "acc_depth_pc": a_k, "proxy_mib": N * 800 / 2 ** 20}
        out[str(N)] = o
    for N in sizes:
        o = out[str(N)]
        print(f"{N:6d} {o['proxy_mib']:9.1f}  {o['oov']:.4f}  {o['accept']:.4f}  {o['gated']:.4f}  {o['EL']:.3f}  "
              f"{o['EL_gated']:.3f}  {(o['EL_gated'] / ref - 1) * 100:+6.2f}%      "
              + "".join(f"{o['EL_gated_at'][str(g)]:.3f} {(o['EL_gated_at'][str(g)] / refs[str(g)] - 1) * 100:+6.2f}%  " for g in gates)
              + " ".join(f"{x:.3f}" for x in o["gacc_depth_pc"]))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


def cmd_write(a):
    rk = np.load(a.rank)
    ids = np.sort(rk["ranked"][: a.size]).astype("<i4")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: vocab files are never overwritten")
    ids.tofile(out)
    print(f"wrote {len(ids)} ids (sorted) -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rank")
    r.add_argument("--train", required=True)
    r.add_argument("--text", default="")
    r.add_argument("--text-bytes", type=int, default=4 << 20)
    r.add_argument("--gguf", default=str(HEAD_GGUF))
    r.add_argument("--vocab", default=str(ROOT / "data/draft_vocab_en.bin"))
    r.add_argument("--out", required=True)
    s = sub.add_parser("study")
    s.add_argument("--rank", required=True)
    s.add_argument("--cap", required=True)
    s.add_argument("--sizes", default="8192,12288,16384,20480,24576,32768,40525")
    s.add_argument("--min-p", type=float, default=0.7)
    s.add_argument("--gates", default="0.4,0.5,0.7")
    s.add_argument("--src", default=str(Path.home() / "Strata-data/mtp"))
    s.add_argument("--rt", default=str(Path.home() / "Strata-data/mtp/rt"))
    s.add_argument("--vocab", default=str(ROOT / "data/draft_vocab_en.bin"))
    s.add_argument("--head-cache", default=str(Path.home() / "inbox/agents/claude/mtpq/cache"))
    s.add_argument("--offset", type=int, default=None)
    s.add_argument("--max-steps", type=int, default=0)
    s.add_argument("--chunk", type=int, default=256)
    s.add_argument("--out", default="")
    w = sub.add_parser("write")
    w.add_argument("--rank", required=True)
    w.add_argument("--size", type=int, required=True)
    w.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"rank": cmd_rank, "study": cmd_study, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
