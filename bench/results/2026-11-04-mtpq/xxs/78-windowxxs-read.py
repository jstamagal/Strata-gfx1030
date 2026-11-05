#!/usr/bin/env python3
"""Window XXS reader (78-windowxxs.sh): target adoption, speed next to quality.

    78-windowxxs-read.py AB_DIR FAILS --requests requests.json [--kfd-episodes kfd_episodes.py] [--trace trace_t1.py]
    78-windowxxs-read.py selftest

Speed: agent + edit24, two mirrored passes per target (xx_<t>_<set>_<pass>): pooled tok/s, per-case median vs live,
tokens per round and per-step acceptance, pass-to-pass text; gates: 100% of the experts resident, zero-doorbell
graphs, kfd eviction episodes 0 (where the kfd log exists).  VRAM each target leaves free per card.  36K prompt
(xx_<t>_long).  Quality (xq_<t>): teacher-forced rows (STRATA_LOGPOS, top 256) on the same forced texts per target,
per pair (reference || run): argmax agreement, top-10 overlap, mean / median / p99 KL over the reference's top 256
plus one bucket for the rest (the 10-06 harness), KL64 (quant_quality.py: both top-64 renormalized), perplexity of
the forced text; groups agent / edit (all rows, reply rows) and the 10-06 code / doc / prose texts.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

TARGETS = ("live", "xxs", "iq2xs", "rco")
LONGSHOT = {"iq2xs"}
IM_END, THINK_END = 248046, 248069
V = 1 << 18   # > the vocabulary (248,320): row * V + id is a unique key
PAIRS = (("live", "xxs"), ("live", "iq2xs"), ("live", "rco"), ("ud4", "live"), ("ud4", "xxs"), ("ud4", "iq2xs"),
         ("ud4", "rco"), ("live", "live_ctl"))
GROUPS = ("agent", "agent:reply", "edit", "edit:reply", "text/code", "text/doc", "text/prose", "all")


# ------------------------------------------------------------------------------------------------ speed
def outs(D: Path, bad: list) -> dict:
    d = {}
    for f in sorted(D.glob("out_*.json")):
        try:
            j = json.loads(f.read_text()); t = j["timings"]
            d[f.name[4:-5]] = dict(md5=hashlib.md5(j["choices"][0]["message"]["content"].encode()).hexdigest(),
                                   n=t["predicted_n"], s=t["predicted_n"] / max(t["predicted_per_second"], 1e-9),
                                   acc=t.get("draft_n_accepted") or 0, dr=t.get("draft_n") or 0, pn=t.get("prompt_n"))
        except Exception as e:   # noqa: BLE001
            bad.append(f"{D.name} {f.name}: {str(e)[:80]}")
    return d


def log_of(D: Path) -> str:
    f = D / "engine.log"
    return f.read_text(errors="replace") if f.exists() else ""


def vram(log: str) -> dict:
    g = lambda rx: (re.findall(rx, log) or [None])[0]   # noqa: E731 - the first load's line
    return {"free0": g(r"strata serve: (\d+) MiB of VRAM free with everything loaded"),
            "free1": g(r"strata serve: CUDA1: (\d+) MiB of VRAM free with everything loaded"),
            "cache0": g(r"expert cache \d+ slots, ([\d.]+) GiB of VRAM"),
            "cache1": g(r"CUDA1 runs layers [\d-]+, expert cache \d+ slots \(([\d.]+) GiB\)"),
            "resident": "100% of the experts resident" in log, "zd": log.count("zero-doorbell graph")}


def kfd(D: Path, kep: str | None) -> tuple[str, int | None]:
    """window FAB's reading: the kfd log's eviction episodes of this arm's engine pids inside its span"""
    if not kep or not (D / "mem.log").exists() or not (D / "kfd.log").exists() or not (D / "span").exists():
        return "kfd ?", None
    pids = set()
    for l in open(D / "mem.log", errors="replace"):
        f = l.split()
        if len(f) == 4:
            pids |= {int(x) for x in f[3].split(",") if x.isdigit()}
    sp = [l.split() for l in open(D / "span")]
    if not pids or len(sp) < 2:
        return "kfd ? (no pids/span)", None
    o = subprocess.run([sys.executable, "-I", kep, str(D / "kfd.log"), "--pids", ",".join(map(str, sorted(pids))),
                        "--from-ns", sp[0][0], "--to-ns", sp[1][0]], capture_output=True, text=True).stdout
    ep = 0; lo = 0.0
    for l in o.splitlines():
        kv = dict(x.split("=", 1) for x in l.split()[1:] if "=" in x)
        if "episodes" in kv:
            ep += int(kv["episodes"]); lo = max(lo, float(kv["longest_ms"]))
    return f"kfd {ep} ep (longest {lo:.0f} ms)", ep


def speed(ab: Path, t1, kep, bad: list, notes: list) -> dict:
    present = [t for t in TARGETS if (ab / f"xx_{t}_agent_1").exists()]
    vr = {}
    for k in ("agent", "edit"):
        print(f"== speed {k} (pooled over cases; p1 / p2; tok/rd = tokens / rounds; accept = accepted / drafted)")
        per, pooled = {}, {}
        for t in present:
            N = S = A = DR = 0.0
            passes = {}
            for p in (1, 2):
                D = ab / f"xx_{t}_{k}_{p}"
                if not D.exists():
                    (notes if t in LONGSHOT else bad).append(f"{D.name}: missing"); continue
                o = outs(D, bad if t not in LONGSHOT else notes)
                passes[p] = o
                log = log_of(D)
                v = vram(log)
                if k == "agent" and p == 1: vr[t] = v
                kf, ep = kfd(D, kep)
                try: tl = t1.line(t1.summarize(D / "pipeline.trace")) if t1 else "trace ?"
                except Exception as e: tl = f"trace ? ({str(e)[:40]})"   # noqa: BLE001
                n = sum(x["n"] for x in o.values()); s = sum(x["s"] for x in o.values())
                print(f"  {D.name:18s} {n / max(s, 1e-9):6.1f} tok/s cases {len(o):2d} | {tl} | zero-doorbell {v['zd']} "
                      f"resident {'100%' if v['resident'] else 'NO'} | {kf}")
                gate = bad if t not in LONGSHOT else notes
                if not o: gate.append(f"{D.name}: no outputs")
                if not v["resident"]: gate.append(f"{D.name}: not 100% of the experts resident")
                if v["zd"] < 4: gate.append(f"{D.name}: zero-doorbell graphs {v['zd']} (< 4)")
                if ep: gate.append(f"{D.name}: {ep} kfd eviction episode(s)")
                for c, x in o.items():
                    per.setdefault(t, {}).setdefault(c, []).append(x["n"] / x["s"])
                    N += x["n"]; S += x["s"]; A += x["acc"]; DR += x["dr"]
            if 1 in passes and 2 in passes:
                diff = [c for c in passes[1] if c in passes[2] and passes[1][c]["md5"] != passes[2][c]["md5"]]
                if diff: notes.append(f"{t} {k}: pass 1 / pass 2 text differs in {len(diff)} case(s) {diff[:3]}")
            pooled[t] = (N / S if S else 0.0, N / (N - A) if N > A else 0.0, A / DR if DR else 0.0, N)
        base = pooled.get("live", (0,))[0]
        for t in present:
            if t not in pooled or not pooled[t][3]: continue
            ts, rd, ac, n = pooled[t]
            rs = [statistics.median(per[t][c]) / statistics.median(per["live"][c]) - 1
                  for c in per.get(t, {}) if c in per.get("live", {})] if "live" in per else []
            rel = f"{100 * (ts / base - 1):+6.2f}% vs live" if base and t != "live" else ""
            med = f"per-case median {100 * statistics.median(rs):+6.2f}% (faster {sum(r > 0 for r in rs)}, slower {sum(r < 0 for r in rs)})" if rs and t != "live" else ""
            print(f"SET {k:5s} {t:6s} {ts:6.1f} tok/s {rel} {med} | tok/rd {rd:.3f} accept {ac:.3f} | {int(n)} tok")
    print("== VRAM with everything loaded (xx_<t>_agent_1's engine.log): free per card, expert cache per card")
    b = vr.get("live")
    for t, v in vr.items():
        def dl(k):
            return f" ({int(v[k]) - int(b[k]):+d} vs live)" if b and v[k] and b[k] and t != "live" else ""
        print(f"VRAM {t:6s} CUDA0 free {v['free0']} MiB{dl('free0')}, CUDA1 free {v['free1']} MiB{dl('free1')} | "
              f"expert cache CUDA0 {v['cache0']} GiB, CUDA1 {v['cache1']} GiB")
    return vr


def longp(ab: Path, bad: list, notes: list) -> None:
    print("== 36K prompt (one load per target, two fresh reads)")
    res = {}
    for t in TARGETS:
        D = ab / f"xx_{t}_long"
        if not D.exists():
            (notes if t in LONGSHOT else bad).append(f"{D.name}: missing"); continue
        for r in (1, 2):
            try:
                j = json.loads((D / f"long{r}.json").read_text()); tm = j["timings"]
                if tm["prompt_n"] < 35000: raise ValueError(f"prompt_n {tm['prompt_n']} < 35000 (cached?)")
                res.setdefault(t, []).append(tm["prompt_per_second"])
                print(f"  {D.name:14s} run{r} prompt {tm['prompt_n']} {tm['prompt_per_second']:7.1f} tok/s "
                      f"{tm['prompt_ms'] / 1000:6.2f} s | gen {tm['predicted_per_second']:5.1f} tok/s")
            except Exception as e:   # noqa: BLE001
                (notes if t in LONGSHOT else bad).append(f"{D.name} long{r}: {str(e)[:80]}")
    base = statistics.mean(res["live"]) if res.get("live") else 0
    for t, v in res.items():
        print(f"LONG {t:6s} mean {statistics.mean(v):7.1f} tok/s over {len(v)} reads"
              + (f" ({100 * (statistics.mean(v) / base - 1):+.2f}% vs live)" if base and t != "live" else ""))


# ------------------------------------------------------------------------------------------------ quality
def read_logpos(path: Path) -> dict:
    """{request name: dict(pos, tgt, lpt, top, ids (n,K), lps (n,K))} from STRATA_LOGPOS rows and '# end' markers"""
    out, cur = {}, []
    for line in open(path, errors="replace"):
        if line.startswith("#"):
            f = line.split()
            if len(f) >= 3 and f[1] == "end":
                out[f[2]] = cur
            cur = []
            continue
        cur.append(line.rstrip("\n"))
    segs = {}
    for name, rows in out.items():
        if not rows:
            continue
        head = [r.split("\t", 8) for r in rows]
        k = len(head[0][8].split("\t"))
        tail = np.array("\t".join(h[8] for h in head).replace(":", "\t").split("\t"), dtype=np.float64).reshape(len(rows), k, 2)
        segs[name] = dict(pos=np.array([int(h[0]) for h in head]), tgt=np.array([int(h[1]) for h in head]),
                          lpt=np.array([float(h[2]) for h in head]), top=np.array([int(h[3]) for h in head]),
                          ids=tail[:, :, 0].astype(np.int32), lps=tail[:, :, 1].astype(np.float32))
    return segs


def lookup(ref_ids: np.ndarray, run_ids: np.ndarray, run_lps: np.ndarray) -> np.ndarray:
    """per row: run's log-probability of each reference id (NaN where run does not list it)"""
    n = ref_ids.shape[0]
    rows = np.arange(n, dtype=np.int64)[:, None]
    ka = (rows * V + run_ids).ravel()
    o = np.argsort(ka, kind="stable")
    ka, la = ka[o], run_lps.ravel()[o]
    q = (rows * V + ref_ids).ravel()
    i = np.clip(np.searchsorted(ka, q), 0, ka.size - 1)
    return np.where(ka[i] == q, la[i], np.nan).reshape(ref_ids.shape)


def pair_rows(r: dict, a: dict) -> dict | None:
    """per-position metrics of run `a` against reference `r` over their common positions (None: not the same text)"""
    _, ir, ia = np.intersect1d(r["pos"], a["pos"], return_indices=True)
    if ir.size == 0 or (r["tgt"][ir] != a["tgt"][ia]).any():
        return None
    R, A = r["ids"][ir].astype(np.int64), a["ids"][ia].astype(np.int64)
    LR, LA = r["lps"][ir].astype(np.float64), a["lps"][ia].astype(np.float64)
    # 10-06: KL(ref || run) over the reference's top K plus one bucket for the rest; an id run does not list gets
    # run's smallest listed probability
    q = lookup(R, A, LA)
    q = np.where(np.isnan(q), LA.min(axis=1, keepdims=True), q)
    p, qe = np.exp(LR), np.exp(q)
    prest = np.maximum(1e-12, 1 - p.sum(1)); qrest = np.maximum(1e-12, 1 - qe.sum(1))
    kl = (p * (LR - np.log(np.maximum(qe, 1e-12)))).sum(1) + prest * np.log(prest / qrest)
    # quant_quality.py: both top-64 renormalized, an id run's top 64 lacks gets run's 64th log-probability
    q64 = lookup(R[:, :64], A[:, :64], LA[:, :64])
    q64 = np.where(np.isnan(q64), LA[:, 63:64], q64)
    pr, pa = np.exp(LR[:, :64]), np.exp(q64)
    pr, pa = pr / pr.sum(1, keepdims=True), pa / pa.sum(1, keepdims=True)
    kl64 = (pr * np.log(pr / pa)).sum(1)
    ov = (R[:, :10, None] == A[:, None, :10]).any(2).sum(1) / 10.0
    return dict(pos=r["pos"][ir], tgt=r["tgt"][ir], agree=(r["top"][ir] == a["top"][ia]), ov=ov,
                kl=np.maximum(kl, 0.0), kl64=np.maximum(kl64, 0.0), nr=-r["lpt"][ir], na=-a["lpt"][ia])


def reply_mask(m: dict) -> np.ndarray:
    """rows predicting the forced reply: after the reply turn's '</think>' and its '\\n\\n', up to its <|im_end|>"""
    tg = m["tgt"]
    te = np.flatnonzero(tg == THINK_END)
    mask = np.zeros(tg.size, bool)
    if te.size:
        s = te[0] + 2
        e = np.flatnonzero((tg == IM_END) & (np.arange(tg.size) >= s))
        if e.size: mask[s:e[0]] = True
    return mask


def summary(ms: list) -> dict | None:
    if not ms: return None
    c = {k: np.concatenate([m[k] for m in ms]) for k in ("agree", "ov", "kl", "kl64", "nr", "na")}
    n = c["kl"].size
    if n == 0: return None
    kl = np.sort(c["kl"])
    return dict(n=n, agree=100 * c["agree"].mean(), ov=100 * c["ov"].mean(), kl=c["kl"].mean(), kl_med=kl[n // 2],
                kl_p99=kl[int(0.99 * (n - 1))], kl64=c["kl64"].mean(), ppl_r=math.exp(c["nr"].mean()),
                ppl_a=math.exp(c["na"].mean()))


def sub(m: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in m.items()}


def quality(ab: Path, requests: dict, bad: list, notes: list) -> dict:
    arms = {t: ab / f"xq_{t}" / "logpos.tsv" for t in ("live", "xxs", "iq2xs", "rco", "ud4", "live_ctl")}
    reply_n = {r["name"]: r.get("reply_n") or 0 for r in requests.get("requests", [])}
    data, out = {}, {}

    def get(t):
        if t not in data:
            data[t] = read_logpos(arms[t]) if arms[t].exists() else None
            if data[t] is None:
                (notes if t in LONGSHOT else bad).append(f"xq_{t}: no logpos.tsv")
            elif t == "live":
                want = set(reply_n)
                miss = sorted(want - set(data[t]))
                if miss: bad.append(f"xq_live: {len(miss)} forced request(s) unscored {miss[:3]}")
        return data[t]

    print("== quality: KL(reference || run), argmax / top-10 agreement, perplexity of the forced text")
    print(f"{'pair':16s} {'group':12s} {'rows':>6s} {'argmax':>7s} {'top-10':>7s} {'KL':>8s} {'median':>8s} {'p99':>7s} "
          f"{'KL64':>8s} {'ppl ref':>8s} {'ppl run':>8s}")
    for rt, at in PAIRS:
        r, a = get(rt), get(at)
        if r is None or a is None:
            continue
        groups = {g: [] for g in GROUPS}
        skipped, rdev = [], []
        for name, rs in r.items():
            if name not in a:
                continue
            m = pair_rows(rs, a[name])
            if m is None:
                skipped.append(name); continue
            g = name.split("/")[0] if not name.startswith("text/") else name
            groups.setdefault(g, []).append(m)
            groups["all"].append(m)
            if g in ("agent", "edit"):
                mk = reply_mask(m)
                groups[g + ":reply"].append(sub(m, mk))
                if reply_n.get(name): rdev.append(int(mk.sum()) - reply_n[name])
        if skipped: notes.append(f"{rt}->{at}: {len(skipped)} request(s) with different forced text skipped {skipped[:3]}")
        res = {g: summary(ms) for g, ms in groups.items()}
        out[(rt, at)] = res
        for g in GROUPS:
            s = res.get(g)
            if not s: continue
            print(f"{rt + '->' + at:16s} {g:12s} {s['n']:6d} {s['agree']:6.2f}% {s['ov']:6.2f}% {s['kl']:8.5f} "
                  f"{s['kl_med']:8.5f} {s['kl_p99']:7.4f} {s['kl64']:8.5f} {s['ppl_r']:8.3f} {s['ppl_a']:8.3f}")
        if rdev and (rt, at) == ("live", "xxs"):
            print(f"  (reply rows vs the original reply length: median {statistics.median(rdev):+d}, "
                  f"range {min(rdev):+d}..{max(rdev):+d} tokens)")
    c = out.get(("live", "live_ctl"), {}).get("all")
    if c:
        if c["agree"] < 99.9 or c["kl"] > 1e-3:
            notes.append(f"control live vs live_ctl: argmax {c['agree']:.2f}%, KL {c['kl']:.5f} (reads not exact: this is the floor)")
        else:
            print(f"CONTROL live vs live_ctl: argmax {c['agree']:.2f}%, KL {c['kl']:.6f} over {c['n']} rows (the reads repeat)")
    print("== quality summary (all rows | agent reply rows | edit reply rows | 10-06 code)")
    for t in ("xxs", "iq2xs", "rco", "live"):
        for rt in ("live", "ud4"):
            res = out.get((rt, t))
            if not res: continue
            f = lambda g: (f"{res[g]['agree']:.2f}% KL {res[g]['kl']:.4f}" if res.get(g) else "-")   # noqa: E731
            print(f"QUALITY {t:6s} vs {rt:4s}: all {f('all')} | agent reply {f('agent:reply')} | edit reply {f('edit:reply')} | code {f('text/code')}")
    return out


# ------------------------------------------------------------------------------------------------ main
def load(path: str | None, name: str):
    if not path or not Path(path).exists():
        return None
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def read(ab: Path, fails: int, requests: str | None, kep: str | None, tp: str | None) -> int:
    bad = [f"{fails} harness run(s) failed"] if fails else []
    notes: list[str] = []
    t1 = load(tp, "t1")
    speed(ab, t1, kep, bad, notes)
    longp(ab, bad, notes)
    rq = json.loads(Path(requests).read_text()) if requests and Path(requests).exists() else {}
    if not rq: bad.append("no requests.json: quality not read")
    else: quality(ab, rq, bad, notes)
    for n in notes: print("NOTE:", n)
    for b in bad: print("GATE FAIL:", b)
    print("WINDOWXXS " + ("CHECK FAILED" if bad else "COLLECTED"))
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------ selftest
def ref_kl_1006(ta: dict, tb: dict) -> float:
    """req8_kl.py's compare(), verbatim arithmetic"""
    pa = {k: math.exp(v) for k, v in ta.items()}
    qmin = math.exp(min(tb.values()))
    q = {k: (math.exp(tb[k]) if k in tb else qmin) for k in pa}
    prest, qrest = max(1e-12, 1 - sum(pa.values())), max(1e-12, 1 - sum(q.values()))
    kl = sum(p_ * math.log(p_ / max(q[k], 1e-12)) for k, p_ in pa.items() if p_ > 0)
    kl += prest * math.log(prest / qrest)
    return max(kl, 0.0)


def ref_kl64(kr: list, ka: list) -> float:
    """quant_quality.py's compare() per position, verbatim arithmetic (top 64)"""
    da = dict(ka)
    floor = min(b for _, b in ka)
    pr = [math.exp(b) for _, b in kr]
    pa = [math.exp(da.get(i, floor)) for i, _ in kr]
    sr, sa = sum(pr), sum(pa)
    return sum((x / sr) * math.log((x / sr) / (y / sa)) for x, y in zip(pr, pa) if x > 0)


def selftest() -> int:
    import tempfile
    base = Path("/home/ronald_rump/inbox/agents/claude/mtpq/xxs-selftest"); base.mkdir(parents=True, exist_ok=True)
    ab = Path(tempfile.mkdtemp(prefix="read-selftest-", dir=base))
    rng = np.random.default_rng(7)
    K = 256
    # ---- speed / long / VRAM fixtures
    cases = ["c1", "c2"]
    for t in TARGETS:
        for k in ("agent", "edit"):
            for p in (1, 2):
                D = ab / f"xx_{t}_{k}_{p}"; D.mkdir()
                tps = {"live": 150.0, "xxs": 165.0, "iq2xs": 175.0, "rco": 170.0}[t]
                for c in cases:
                    (D / f"out_{c}.json").write_text(json.dumps({"choices": [{"message": {"content": f"{t}{c}"}}],
                        "timings": {"predicted_n": 1200, "predicted_per_second": tps, "draft_n": 800, "draft_n_accepted": 700, "prompt_n": 300}}))
                free = {"live": (4000, 3000), "xxs": (7080, 4464), "iq2xs": (10058, 9636), "rco": (7080, 4464)}[t]
                resident = "100% of the experts resident" if t != "iq2xs" or p == 1 else "93% of the experts resident"
                (D / "engine.log").write_text(
                    f"strata generate: expert cache 12800 slots, 18.62 GiB of VRAM; policy is\n"
                    f"strata generate: layer split: CUDA1 runs layers 25-47, expert cache 11776 slots (21.35 GiB), x\n"
                    f"strata serve: layer split: {resident}, the prompt path's streamed ring 96 slots\n"
                    + "strata verify: window up to 8 tokens (100% VRAM resident: zero-doorbell graph)\n" * 4
                    + f"strata serve: {free[0]} MiB of VRAM free with everything loaded\n"
                      f"strata serve: CUDA1: {free[1]} MiB of VRAM free with everything loaded\n")
        D = ab / f"xx_{t}_long"; D.mkdir()
        for r in (1, 2):
            (D / f"long{r}.json").write_text(json.dumps({"timings": {"prompt_n": 36500, "prompt_per_second": 600 + 10 * r,
                                                                      "prompt_ms": 60000, "predicted_per_second": 50}}))
    # ---- quality fixtures: one forced agent request with a reply, one text; ref distributions and perturbed runs
    names = ["agent/c1", "text/code"]
    seqs = {}
    for nm in names:
        n = 40
        tgt = rng.integers(0, 1000, n)
        if nm.startswith("agent"):
            tgt[10] = THINK_END; tgt[11] = 271; tgt[30] = IM_END   # reply rows 12..29: 18 rows
        seqs[nm] = tgt
    def dist(n, noise, seed):
        g = np.random.default_rng(seed)
        logits = g.normal(0, 3, (n, 2000))
        return logits
    base_logits = {nm: dist(len(seqs[nm]), 0, 1 + i) for i, nm in enumerate(names)}
    rows_by_arm = {}
    for t, noise in (("live", 0.0), ("xxs", 0.3), ("iq2xs", 0.6), ("rco", 0.4), ("ud4", 0.2), ("live_ctl", 0.0)):
        D = ab / f"xq_{t}"; D.mkdir()
        lines, keep = [], {}
        for i, nm in enumerate(names):
            lg = base_logits[nm] + (np.random.default_rng(100 + i + int(noise * 10)).normal(0, noise, base_logits[nm].shape) if noise else 0)
            lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1)) + lg.max(1)
            lp = lg - lse[:, None]
            keep[nm] = lp
            for q in range(lp.shape[0]):
                o = np.argsort(-lp[q])[:K]
                tg = int(seqs[nm][q]) % 2000 if seqs[nm][q] < 2000 else int(seqs[nm][q])
                lpt = lp[q, tg] if tg < 2000 else -20.0
                lines.append("\t".join([str(q), str(int(seqs[nm][q])), f"{lpt:.9f}", str(int(o[0])), f"{lp[q, o[0]]:.9f}", "0", "-9", "-1"]
                                       + [f"{int(j)}:{lp[q, j]:.6f}" for j in o]))
            lines.append(f"# end {nm}")
        (D / "logpos.tsv").write_text("\n".join(lines) + "\n")
        rows_by_arm[t] = keep
    req = {"requests": [{"name": "agent/c1", "group": "agent", "reply_n": 18}, {"name": "text/code", "group": "text", "reply_n": 0}]}
    (ab / "requests.json").write_text(json.dumps(req))
    # ---- the vectorized metrics against the two harnesses' own per-position arithmetic
    r = read_logpos(ab / "xq_live" / "logpos.tsv"); a = read_logpos(ab / "xq_xxs" / "logpos.tsv")
    m = pair_rows(r["agent/c1"], a["agent/c1"])
    for q in (0, 5, 17, 39):
        ta = dict(zip(r["agent/c1"]["ids"][q].tolist(), r["agent/c1"]["lps"][q].tolist()))
        tb = dict(zip(a["agent/c1"]["ids"][q].tolist(), a["agent/c1"]["lps"][q].tolist()))
        k1 = ref_kl_1006(ta, tb)
        kr = list(zip(r["agent/c1"]["ids"][q][:64].tolist(), r["agent/c1"]["lps"][q][:64].tolist()))
        ka = list(zip(a["agent/c1"]["ids"][q][:64].tolist(), a["agent/c1"]["lps"][q][:64].tolist()))
        k2 = ref_kl64(kr, ka)
        assert abs(m["kl"][q] - k1) < 1e-9 * max(1, k1) + 1e-12, (q, m["kl"][q], k1)
        assert abs(m["kl64"][q] - k2) < 1e-9 * max(1, k2) + 1e-12, (q, m["kl64"][q], k2)
    assert int(reply_mask(m).sum()) == 18 and reply_mask(m)[12] and not reply_mask(m)[30]
    same = pair_rows(r["agent/c1"], read_logpos(ab / "xq_live_ctl" / "logpos.tsv")["agent/c1"])
    assert same["agree"].all() and float(same["kl"].max()) < 1e-6
    # ---- the whole reader over the fixtures
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = read(ab, 0, str(ab / "requests.json"), None, None)
    out = buf.getvalue()
    for want in ("SET agent xxs     165.0 tok/s +10.00% vs live", "VRAM xxs    CUDA0 free 7080 MiB (+3080 vs live)",
                 "LONG xxs    mean   615.0 tok/s", "QUALITY xxs    vs live", "CONTROL live vs live_ctl",
                 "NOTE: xx_iq2xs_agent_2: not 100% of the experts resident", "WINDOWXXS COLLECTED"):
        assert want in out, (want, out[-3000:])
    assert rc == 0
    # a missing live speed arm is a gate failure
    import shutil
    shutil.rmtree(ab / "xx_live_edit_2")
    with contextlib.redirect_stdout(io.StringIO()) as b2:
        rc = read(ab, 0, str(ab / "requests.json"), None, None)
    assert rc == 1 and "GATE FAIL: xx_live_edit_2: missing" in b2.getvalue()
    print(out)
    print(f"READER SELFTEST OK ({ab})")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        raise SystemExit(selftest())
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ab"); ap.add_argument("fails", type=int)
    ap.add_argument("--requests"); ap.add_argument("--kfd-episodes"); ap.add_argument("--trace")
    a = ap.parse_args()
    raise SystemExit(read(Path(a.ab), a.fails, a.requests, a.kfd_episodes, a.trace))
