#!/usr/bin/env python3
"""Window MIX reader (81-windowmix.sh): mixed Qwen-abl targets, speed next to quality.

    81-windowmix-read.py AB_DIR FAILS --requests requests.json [--kfd-episodes kfd_episodes.py] [--trace trace_t1.py]
    81-windowmix-read.py selftest

Targets (all the live model, SC117's abliterated ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO): live IQ3_S, iq3xxs and
iq2xs (the pure quant steps), mixa / mixb / mixc (IQ2_XS dense with promoted routed experts; mixc also the IQ3_S head)
and mixd (quality only: IQ3_S dense + head with IQ2_XS experts, the attribution arm); mixp (36K prompt only: IQ2_XS
with its three IQ1_M gate/up layers lifted - IQ1_M has no MMQ or Strata prompt tile on HIP, the prompt's FP16 path).
LONG lines carry run 2 next to the mean: run 1 of a target whose GGUF was cold in the page cache reads slower.
Speed: agent + edit24, two mirrored passes (mx_<t>_<set>_<pass>), 36K prompt (mx_<t>_long), VRAM free per card.
A target whose first arm did not load 100% resident has its other speed arms skipped (ab/mx_<t>.skipped): a note,
not a gate failure.  Quality (mq_<t>): the Window XXS forced texts and arithmetic (78-windowxxs-read.py's functions:
KL over the reference's top 256 + rest bucket, KL64, argmax / top-10, reply rows), per pair vs live and vs ud4.
MIX SUMMARY: per target the share of IQ2_XS's speed gain it keeps and the share of IQ2_XS's KL (vs ud4) it adds.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("xxsread", HERE / "78-windowxxs-read.py")
X = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(X)   # noqa: E702

SPEED = ("live", "iq3xxs", "iq2xs", "mixa", "mixb", "mixc")
QONLY = ("mixd",)
LONGONLY = ("mixp",)     # 36K prompt only: IQ2_XS with its three IQ1_M gate/up layers lifted (the prompt-path question)
QUAL = SPEED + QONLY
PAIRS = tuple(("live", t) for t in QUAL if t != "live") + tuple(("ud4", t) for t in QUAL) + (("live", "live_ctl"),)
GROUPS = X.GROUPS


def skipped(ab: Path, t: str) -> bool:
    return (ab / f"mx_{t}.skipped").exists()


# ------------------------------------------------------------------------------------------------ speed
def speed(ab: Path, t1, kep, bad: list, notes: list) -> tuple[dict, dict]:
    vr, res = {}, {}
    for k in ("agent", "edit"):
        print(f"== speed {k} (pooled over cases; tok/rd = tokens / rounds; accept = accepted / drafted)")
        per, pooled = {}, {}
        for t in SPEED:
            sk = skipped(ab, t)
            N = S = A = DR = 0.0
            passes = {}
            for p in (1, 2):
                D = ab / f"mx_{t}_{k}_{p}"
                if not D.exists():
                    (notes if sk else bad).append(f"{D.name}: missing" + (" (target skipped: not resident)" if sk else ""))
                    continue
                gate = bad if t == "live" or not sk else notes
                o = X.outs(D, gate)
                passes[p] = o
                v = X.vram(X.log_of(D))
                if k == "agent" and p == 1: vr[t] = v
                kf, ep = X.kfd(D, kep)
                try: tl = t1.line(t1.summarize(D / "pipeline.trace")) if t1 else "trace ?"
                except Exception as e: tl = f"trace ? ({str(e)[:40]})"   # noqa: BLE001
                n = sum(x["n"] for x in o.values()); s = sum(x["s"] for x in o.values())
                print(f"  {D.name:20s} {n / max(s, 1e-9):6.1f} tok/s cases {len(o):2d} | {tl} | zero-doorbell {v['zd']} "
                      f"resident {'100%' if v['resident'] else 'NO'} | {kf}")
                if not o: gate.append(f"{D.name}: no outputs")
                if not v["resident"]: (bad if t == "live" else notes).append(f"{D.name}: not 100% of the experts resident")
                if v["zd"] < 4: gate.append(f"{D.name}: zero-doorbell graphs {v['zd']} (< 4)")
                if ep: gate.append(f"{D.name}: {ep} kfd eviction episode(s)")
                if not v["resident"]:
                    continue                      # a non-resident arm's speed is not this target's speed
                for c, x in o.items():
                    per.setdefault(t, {}).setdefault(c, []).append(x["n"] / x["s"])
                    N += x["n"]; S += x["s"]; A += x["acc"]; DR += x["dr"]
            if 1 in passes and 2 in passes:
                diff = [c for c in passes[1] if c in passes[2] and passes[1][c]["md5"] != passes[2][c]["md5"]]
                if diff: notes.append(f"{t} {k}: pass 1 / pass 2 text differs in {len(diff)} case(s) {diff[:3]}")
            if N:
                pooled[t] = (N / S if S else 0.0, N / (N - A) if N > A else 0.0, A / DR if DR else 0.0, N)
        base = pooled.get("live", (0,))[0]
        for t in SPEED:
            if t not in pooled: continue
            ts, rd, ac, n = pooled[t]
            rs = [statistics.median(per[t][c]) / statistics.median(per["live"][c]) - 1
                  for c in per.get(t, {}) if c in per.get("live", {})] if "live" in per else []
            rel = f"{100 * (ts / base - 1):+6.2f}% vs live" if base and t != "live" else ""
            med = (f"per-case median {100 * statistics.median(rs):+6.2f}% (faster {sum(r > 0 for r in rs)}, slower "
                   f"{sum(r < 0 for r in rs)})") if rs and t != "live" else ""
            print(f"SET {k:5s} {t:6s} {ts:6.1f} tok/s {rel} {med} | tok/rd {rd:.3f} accept {ac:.3f} | {int(n)} tok")
            res.setdefault(t, {})[k] = ts
    print("== VRAM with everything loaded (mx_<t>_agent_1's engine.log): free per card, expert cache per card")
    b = vr.get("live")
    for t, v in vr.items():
        def dl(key):
            return f" ({int(v[key]) - int(b[key]):+d} vs live)" if b and v[key] and b[key] and t != "live" else ""
        print(f"VRAM {t:6s} CUDA0 free {v['free0']} MiB{dl('free0')}, CUDA1 free {v['free1']} MiB{dl('free1')} | "
              f"expert cache CUDA0 {v['cache0']} GiB, CUDA1 {v['cache1']} GiB | resident {'100%' if v['resident'] else 'NO'}")
        for key, card in (("free0", 0), ("free1", 1)):
            if v[key] is not None and int(v[key]) <= 0:
                (bad if t == "live" else notes).append(f"{t}: CUDA{card} VRAM free {v[key]} MiB (not positive)")
    return vr, res


def longp(ab: Path, bad: list, notes: list) -> dict:
    print("== 36K prompt (one load per target, two fresh reads; run 2: the GGUF warm in the page cache)")
    res = {}
    for t in SPEED + LONGONLY:
        D = ab / f"mx_{t}_long"
        sk = skipped(ab, t)
        if not D.exists():
            (notes if sk else bad).append(f"{D.name}: missing"); continue
        if not X.vram(X.log_of(D))["resident"]:
            (bad if t == "live" else notes).append(f"{D.name}: not 100% of the experts resident")
        for r in (1, 2):
            try:
                j = json.loads((D / f"long{r}.json").read_text()); tm = j["timings"]
                if tm["prompt_n"] < 35000: raise ValueError(f"prompt_n {tm['prompt_n']} < 35000 (cached?)")
                res.setdefault(t, []).append(tm["prompt_per_second"])
                print(f"  {D.name:16s} run{r} prompt {tm['prompt_n']} {tm['prompt_per_second']:7.1f} tok/s "
                      f"{tm['prompt_ms'] / 1000:6.2f} s | gen {tm['predicted_per_second']:5.1f} tok/s")
            except Exception as e:   # noqa: BLE001
                (notes if sk else bad).append(f"{D.name} long{r}: {str(e)[:80]}")
    base = statistics.mean(res["live"]) if res.get("live") else 0
    base2 = res["live"][-1] if len(res.get("live", [])) == 2 else 0
    out = {}
    for t, v in res.items():
        out[t] = statistics.mean(v)
        r2 = v[-1] if len(v) == 2 else None
        print(f"LONG {t:6s} mean {out[t]:7.1f} tok/s over {len(v)} reads"
              + (f" ({100 * (out[t] / base - 1):+.2f}% vs live)" if base and t != "live" else "")
              + (f" | run 2 {r2:7.1f} tok/s" + (f" ({100 * (r2 / base2 - 1):+.2f}% vs live's run 2)" if base2 and t != "live" else "")
                 if r2 else ""))
    return out


# ------------------------------------------------------------------------------------------------ quality
def quality(ab: Path, requests: dict, bad: list, notes: list) -> dict:
    arms = {t: ab / f"mq_{t}" / "logpos.tsv" for t in QUAL + ("ud4", "live_ctl")}
    reply_n = {r["name"]: r.get("reply_n") or 0 for r in requests.get("requests", [])}
    data, out = {}, {}

    def get(t):
        if t not in data:
            data[t] = X.read_logpos(arms[t]) if arms[t].exists() else None
            if data[t] is None:
                bad.append(f"mq_{t}: no logpos.tsv")
            elif t == "live":
                miss = sorted(set(reply_n) - set(data[t]))
                if miss: bad.append(f"mq_live: {len(miss)} forced request(s) unscored {miss[:3]}")
        return data[t]

    if (ab / "mq_ud4" / "REUSED").exists():
        notes.append("mq_ud4: " + (ab / "mq_ud4" / "REUSED").read_text().strip())
    print("== quality: KL(reference || run), argmax / top-10 agreement, perplexity of the forced text")
    print(f"{'pair':16s} {'group':12s} {'rows':>6s} {'argmax':>7s} {'top-10':>7s} {'KL':>8s} {'median':>8s} {'p99':>7s} "
          f"{'KL64':>8s} {'ppl ref':>8s} {'ppl run':>8s}")
    for rt, at in PAIRS:
        r, a = get(rt), get(at)
        if r is None or a is None:
            continue
        groups = {g: [] for g in GROUPS}
        skipped_, rdev = [], []
        for name, rs in r.items():
            if name not in a:
                continue
            m = X.pair_rows(rs, a[name])
            if m is None:
                skipped_.append(name); continue
            g = name.split("/")[0] if not name.startswith("text/") else name
            groups.setdefault(g, []).append(m)
            groups["all"].append(m)
            if g in ("agent", "edit"):
                mk = X.reply_mask(m)
                groups[g + ":reply"].append(X.sub(m, mk))
                if reply_n.get(name): rdev.append(int(mk.sum()) - reply_n[name])
        if skipped_: bad.append(f"{rt}->{at}: {len(skipped_)} request(s) with different forced text {skipped_[:3]}")
        missing = sorted(set(r) - set(a))
        if missing and at != "live_ctl":   # the control reads agent + texts only
            bad.append(f"{rt}->{at}: {len(missing)} request(s) unscored in {at} {missing[:3]}")
        res = {g: X.summary(ms) for g, ms in groups.items()}
        out[(rt, at)] = res
        for g in GROUPS:
            s = res.get(g)
            if not s: continue
            print(f"{rt + '->' + at:16s} {g:12s} {s['n']:6d} {s['agree']:6.2f}% {s['ov']:6.2f}% {s['kl']:8.5f} "
                  f"{s['kl_med']:8.5f} {s['kl_p99']:7.4f} {s['kl64']:8.5f} {s['ppl_r']:8.3f} {s['ppl_a']:8.3f}")
        if rdev and (rt, at) == PAIRS[0]:
            print(f"  (reply rows vs the original reply length: median {statistics.median(rdev):+.1f}, "
                  f"range {min(rdev):+d}..{max(rdev):+d} tokens)")
    c = out.get(("live", "live_ctl"), {}).get("all")
    if c:
        if c["agree"] < 99.9 or c["kl"] > 1e-3:
            notes.append(f"control live vs live_ctl: argmax {c['agree']:.2f}%, KL {c['kl']:.5f} (reads not exact: this is the floor)")
        else:
            print(f"CONTROL live vs live_ctl: argmax {c['agree']:.2f}%, KL {c['kl']:.6f} over {c['n']} rows (the reads repeat)")
    print("== quality summary (all rows | agent reply rows | edit reply rows | 10-06 code)")
    for t in QUAL:
        for rt in ("live", "ud4"):
            res = out.get((rt, t))
            if not res: continue
            f = lambda g: (f"{res[g]['agree']:.2f}% KL {res[g]['kl']:.4f}" if res.get(g) else "-")   # noqa: E731
            print(f"QUALITY {t:6s} vs {rt:4s}: all {f('all')} | agent reply {f('agent:reply')} | "
                  f"edit reply {f('edit:reply')} | code {f('text/code')}")
    return out


def mix_summary(sp: dict, lp: dict, vr: dict, q: dict) -> None:
    """per target: share of IQ2_XS's speed gain kept (agent, edit) and share of IQ2_XS's KL increase (vs ud4) taken"""
    print("== MIX SUMMARY: gain kept = (t - live) / (iq2xs - live) on tok/s; KL taken = (KL_t - KL_live) / "
          "(KL_iq2xs - KL_live), KL vs ud4 over all rows (and agent reply rows)")

    def kl(t, g="all"):
        r = q.get(("ud4", t), {}).get(g)
        return r["kl"] if r else None

    def share(x, lo, hi):
        return f"{100 * (x - lo) / (hi - lo):5.0f}%" if None not in (x, lo, hi) and hi != lo else "    -"

    for t in QUAL + LONGONLY:
        s = sp.get(t, {})
        parts = []
        for k in ("agent", "edit"):
            v = s.get(k)
            parts.append(f"{k} {v:6.1f} tok/s kept {share(v, sp.get('live', {}).get(k), sp.get('iq2xs', {}).get(k))}"
                         if v else f"{k}      - tok/s           ")
        lg = lp.get(t)
        parts.append(f"36K {lg:6.0f} tok/s" if lg else "36K      - tok/s")
        v = vr.get(t)
        parts.append(f"free {v['free0']}/{v['free1']} MiB" if v else "free -/- MiB")
        ka, kr = kl(t), kl(t, "agent:reply")
        ag = q.get(("ud4", t), {}).get("all")
        parts.append((f"vs ud4 argmax {ag['agree']:.2f}% KL {ka:.4f} taken {share(ka, kl('live'), kl('iq2xs'))}"
                      f" | agent reply KL {kr:.4f} taken {share(kr, kl('live', 'agent:reply'), kl('iq2xs', 'agent:reply'))}")
                     if ka is not None else "vs ud4 -")
        print(f"MIX {t:6s} " + " | ".join(parts))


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
    for t in SPEED:
        if skipped(ab, t):
            notes.append(f"{t}: speed arms skipped after its first arm ({(ab / f'mx_{t}.skipped').read_text().strip()})")
    t1 = load(tp, "t1")
    vr, sp = speed(ab, t1, kep, bad, notes)
    lp = longp(ab, bad, notes)
    rq = json.loads(Path(requests).read_text()) if requests and Path(requests).exists() else {}
    q = {}
    if not rq: bad.append("no requests.json: quality not read")
    else: q = quality(ab, rq, bad, notes)
    mix_summary(sp, lp, vr, q)
    for n in notes: print("NOTE:", n)
    for b in bad: print("GATE FAIL:", b)
    print("WINDOWMIX " + ("CHECK FAILED" if bad else "COLLECTED"))
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------ selftest
def selftest() -> int:
    import contextlib
    import io
    import shutil
    import tempfile
    import numpy as np
    base = Path("/home/ronald_rump/inbox/agents/claude/mtpq/mix/read-selftest"); base.mkdir(parents=True, exist_ok=True)
    ab = Path(tempfile.mkdtemp(prefix="mix-", dir=base))
    K = 256
    tps = {"live": 150.0, "iq3xxs": 165.0, "iq2xs": 190.0, "mixa": 180.0, "mixb": 170.0, "mixc": 165.0}
    free = {"live": (2182, 1712), "iq3xxs": (7158, 4582), "iq2xs": (8848, 10104), "mixa": (4000, 3000),
            "mixb": (1600, 1080), "mixc": (1600, 0)}
    for t in SPEED:
        for k in ("agent", "edit"):
            for p in (1, 2):
                if t == "mixc" and (k, p) != ("agent", 1):
                    continue                     # mixc: not resident at its first arm, the rest skipped
                D = ab / f"mx_{t}_{k}_{p}"; D.mkdir()
                for c in ("c1", "c2"):
                    (D / f"out_{c}.json").write_text(json.dumps({"choices": [{"message": {"content": f"{t}{c}"}}],
                        "timings": {"predicted_n": 1200, "predicted_per_second": tps[t] * (1 if k == "agent" else 2),
                                    "draft_n": 800, "draft_n_accepted": 700, "prompt_n": 300}}))
                res = "93% of the experts resident" if t == "mixc" else "100% of the experts resident"
                (D / "engine.log").write_text(
                    "strata generate: expert cache 12800 slots, 18.62 GiB of VRAM; policy is\n"
                    "strata generate: layer split: CUDA1 runs layers 25-47, expert cache 11776 slots (21.35 GiB), x\n"
                    f"strata serve: layer split: {res}, the prompt path's streamed ring 96 slots\n"
                    + "strata verify: window up to 8 tokens (100% VRAM resident: zero-doorbell graph)\n" * 4
                    + f"strata serve: {free[t][0]} MiB of VRAM free with everything loaded\n"
                      f"strata serve: CUDA1: {free[t][1]} MiB of VRAM free with everything loaded\n")
        if t == "mixc":
            (ab / "mx_mixc.skipped").write_text("mx_mixc_agent_1 not 100% resident")
            continue
    for t in [x for x in SPEED if x != "mixc"] + list(LONGONLY):
        D = ab / f"mx_{t}_long"; D.mkdir()
        (D / "engine.log").write_text("strata serve: layer split: 100% of the experts resident, the ring\n")
        for r in (1, 2):
            pps = (2700 if t == "live" else 2500 + 100 * r) if t != "mixp" else 2600 + 50 * r
            (D / f"long{r}.json").write_text(json.dumps({"timings": {"prompt_n": 36500, "prompt_per_second": pps,
                                                                      "prompt_ms": 14000, "predicted_per_second": 50}}))
    # quality fixtures: noise grows with the quant step; ud4 is the reference
    names = ["agent/c1", "text/code"]
    rng = np.random.default_rng(7)
    seqs = {}
    for nm in names:
        tgt = rng.integers(0, 1000, 40)
        if nm.startswith("agent"):
            tgt[10] = X.THINK_END; tgt[11] = 271; tgt[30] = X.IM_END
        seqs[nm] = tgt
    base_logits = {nm: np.random.default_rng(1 + i).normal(0, 3, (40, 2000)) for i, nm in enumerate(names)}
    noise = {"ud4": 0.0, "live": 0.2, "live_ctl": 0.2, "iq3xxs": 0.35, "iq2xs": 0.6, "mixa": 0.45, "mixb": 0.3,
             "mixc": 0.28, "mixd": 0.55}
    for t, nz in noise.items():
        D = ab / f"mq_{t}"; D.mkdir()
        lines = []
        for i, nm in enumerate(names):
            # live and live_ctl draw the same noise (the control repeats exactly)
            seed = 100 + i + (0 if t == "live_ctl" else 0) + int(nz * 100)
            lg = base_logits[nm] + (np.random.default_rng(seed).normal(0, nz, base_logits[nm].shape) if nz else 0)
            lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1)) + lg.max(1)
            lp = lg - lse[:, None]
            for qq in range(lp.shape[0]):
                o = np.argsort(-lp[qq])[:K]
                tg = int(seqs[nm][qq])
                lpt = lp[qq, tg] if tg < 2000 else -20.0
                lines.append("\t".join([str(qq), str(tg), f"{lpt:.9f}", str(int(o[0])), f"{lp[qq, o[0]]:.9f}", "0", "-9", "-1"]
                                       + [f"{int(j)}:{lp[qq, j]:.6f}" for j in o]))
            lines.append(f"# end {nm}")
        (D / "logpos.tsv").write_text("\n".join(lines) + "\n")
    (ab / "mq_ud4" / "REUSED").write_text("reused from Window XXS (same binary, live config and requests)")
    req = {"requests": [{"name": "agent/c1", "group": "agent", "reply_n": 18}, {"name": "text/code", "group": "text", "reply_n": 0}]}
    (ab / "requests.json").write_text(json.dumps(req))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = read(ab, 0, str(ab / "requests.json"), None, None)
    out = buf.getvalue()
    for want in ("SET agent iq2xs   190.0 tok/s +26.67% vs live", "SET edit  mixa    360.0 tok/s +20.00% vs live",
                 "VRAM mixb   CUDA0 free 1600 MiB (-582 vs live), CUDA1 free 1080 MiB (-632 vs live)",
                 "LONG mixb   mean  2650.0 tok/s over 2 reads (-1.85% vs live) | run 2  2700.0 tok/s (+0.00% vs live's run 2)",
                 "LONG mixp   mean  2675.0 tok/s over 2 reads (-0.93% vs live) | run 2  2700.0 tok/s", "MIX mixp   agent      - tok/s", "QUALITY mixd   vs ud4 ", "QUALITY mixa   vs live",
                 "CONTROL live vs live_ctl", "MIX mixa   agent  180.0 tok/s kept    75%", "MIX mixb   agent  170.0 tok/s kept    50%",
                 "NOTE: mixc: speed arms skipped after its first arm", "NOTE: mx_mixc_agent_1: not 100% of the experts resident",
                 "NOTE: mixc: CUDA1 VRAM free 0 MiB (not positive)", "NOTE: mq_ud4: reused from Window XXS",
                 "WINDOWMIX COLLECTED"):
        assert want in out, (want, out[-4000:])
    assert "SET agent mixc" not in out           # a non-resident arm's speed is not reported as the target's
    assert rc == 0, out[-2000:]
    # KL taken: mixd's share must sit between live's (0%) and iq2xs's (100%) for these noise levels
    line = [l for l in out.splitlines() if l.startswith("MIX iq2xs ")][0]
    assert "taken   100%" in line, line
    line = [l for l in out.splitlines() if l.startswith("MIX live ")][0]
    assert "taken     0%" in line, line
    # a missing live speed arm and a missing quality arm are gate failures
    (ab / "mx_live_edit_2").rename(ab / "gone-mx_live_edit_2"); (ab / "mq_mixb").rename(ab / "gone-mq_mixb")
    with contextlib.redirect_stdout(io.StringIO()) as b2:
        rc = read(ab, 0, str(ab / "requests.json"), None, None)
    o2 = b2.getvalue()
    assert rc == 1 and "GATE FAIL: mx_live_edit_2: missing" in o2 and "GATE FAIL: mq_mixb: no logpos.tsv" in o2, o2[-1500:]
    # a missing speed arm of a target that was not skipped is a gate failure too
    (ab / "mx_mixa_agent_2").rename(ab / "gone-mx_mixa_agent_2")
    with contextlib.redirect_stdout(io.StringIO()) as b3:
        read(ab, 0, str(ab / "requests.json"), None, None)
    assert "GATE FAIL: mx_mixa_agent_2: missing" in b3.getvalue()
    print(out)
    trash = Path.home() / "inbox/agents/claude/trash/1105"; trash.mkdir(parents=True, exist_ok=True)
    shutil.move(str(ab), str(trash / ab.name))      # no deletes: the fixtures go to the trash folder
    print("READER SELFTEST OK")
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
