"""read an edit-set A/B (two passes per arm, one prompt set): per arm pooled tok/s with stall-dropping (a case whose
one pass is >= 20% slower than its other pass with the same text and drafts within 3% is a pipeline-window stall and
that pass is dropped), accepted, ms/round, tokens/round, gates, CUDA1 free, >300 ms trace gaps per pass; then per-case
paired acceptance for each pair (arm vs control): per case the mean accepted tokens over the passes; a case is won or
lost only when the arm and control differ by more than TOL (2) tokens, else tied; two-sided sign test on won/lost and
the pooled delta.  Acceptance in the pipelined engine is deterministic only to ~0.1% (a chain that lands late or under
the gate changes which drafts get verified), so pass-to-pass drift is listed, never failed on.
usage: ab_edit_read.py AB_ROOT PREFIX SET arm[,arm...] [arm:ctrl[,arm:ctrl...]] [held-out case ids, comma list]
(dirs: PREFIX_arm_SET_p1/p2; with a held-out list each pair also gets its paired line over those cases only)"""
import glob, hashlib, json, os, re, sys
from math import comb
root, pfx, st = sys.argv[1:4]
arms = sys.argv[4].split(",")
TOL = 2
HELD = set(sys.argv[6].split(",")) if len(sys.argv) > 6 and sys.argv[6] else set()
pairs = [p.split(":") for p in sys.argv[5].split(",")] if len(sys.argv) > 5 and sys.argv[5] else []
def cases(D):
    out = {}
    for f in sorted(glob.glob(D + "/out_*.json")):
        cid = os.path.basename(f)[4:-5]
        try:
            d = json.load(open(f)); t = d["timings"]; txt = d["choices"][0]["message"]["content"]
        except Exception:
            out[cid] = None; continue
        n = t["predicted_n"]
        out[cid] = {"n": n, "ms": n / t["predicted_per_second"] * 1000, "acc": t.get("draft_n_accepted") or 0,
                    "dr": t.get("draft_n") or 0, "md5": hashlib.md5(txt.encode()).hexdigest()}
    return out
def info(D):
    log = open(D + "/engine.log", errors="replace").read() if os.path.exists(D + "/engine.log") else ""
    slots = re.findall(r"CUDA1 runs layers \S+, expert cache (\d+) slots", log)
    ok = slots == ["11776"] and log.count("zero-doorbell graph") == 4 and "100% of the experts resident" in log
    free = re.findall(r"CUDA1: (\d+) MiB of VRAM free with everything loaded", log)
    mib = re.findall(r"draft layer loaded, (\d+) MiB of VRAM", log)
    gaps, prev = [], None
    tr = D + "/pipeline.trace"
    if os.path.exists(tr):
        for l in open(tr):
            if l.startswith("#"):
                prev = None; continue
            try:
                t = float(l.split()[0])
            except Exception:
                continue
            if prev is not None and t - prev > 300:
                gaps.append(round(t - prev))
            prev = t
    return {"ok": ok, "slots": slots, "zd": log.count("zero-doorbell graph"), "free": free, "mib": mib,
            "gaps": gaps if os.path.exists(tr) else "no trace"}
R, stalls, drift = {}, [], []
for a in arms:
    ps = {p: cases(f"{root}/{pfx}_{a}_{st}_{p}") for p in ("p1", "p2") if os.path.isdir(f"{root}/{pfx}_{a}_{st}_{p}")}
    inf = {p: info(f"{root}/{pfx}_{a}_{st}_{p}") for p in ps}
    keep, acc1, accm = [], {}, {}
    for cid in sorted(set().union(*[set(c) for c in ps.values()]) if ps else []):
        runs = [(p, c[cid]) for p, c in ps.items() if c.get(cid)]
        if runs:
            acc1[cid] = runs[0][1]
            accm[cid] = sum(r["acc"] for _, r in runs) / len(runs)
        if len(runs) == 2:
            (p1, r1), (p2, r2) = runs
            if r1["acc"] != r2["acc"] or r1["md5"] != r2["md5"]:
                drift.append(f"{a} {cid}: accepted {r1['acc']} / {r2['acc']}, text {'same' if r1['md5'] == r2['md5'] else 'DIFFERS'}")
            t1, t2 = r1["n"] / r1["ms"], r2["n"] / r2["ms"]
            if r1["md5"] == r2["md5"] and abs(r1["acc"] - r2["acc"]) <= 0.03 * max(r1["acc"], 1) and min(t1, t2) < 0.8 * max(t1, t2):
                slow = p1 if t1 < t2 else p2
                stalls.append(f"{a} {cid} {slow}: {min(t1, t2) * 1000:.1f} vs {max(t1, t2) * 1000:.1f} tok/s")
                runs = [x for x in runs if x[0] != slow]
        keep += [r for _, r in runs]
    n = sum(r["n"] for r in keep); ms = sum(r["ms"] for r in keep); acc = sum(r["acc"] for r in keep); dr = sum(r["dr"] for r in keep)
    rd = n - acc
    R[a] = {"tps": n / ms * 1000 if ms else 0, "ms_rd": ms / rd if rd else 0, "tok_rd": n / rd if rd else 0,
            "rate": acc / dr if dr else 0, "acc1": acc1, "accm": accm, "inf": inf, "passes": {p: sum(r["n"] for r in c.values() if r) / max(sum(r["ms"] for r in c.values() if r), 1e-9) * 1000 for p, c in ps.items()}}
ctl = arms[0]
rel = lambda x, b: (x / b - 1) * 100 if b else 0
print(f"== {st}: per arm, both passes, stall-free (vs {ctl})")
for a in arms:
    A, B = R[a], R[ctl]
    if not A["acc1"]:
        print(f"{a:10s} MISSING"); continue
    same = sum(1 for k, v in A["acc1"].items() if v and B["acc1"].get(k) and v["md5"] == B["acc1"][k]["md5"])
    acc = sum(v["acc"] for v in A["acc1"].values() if v)
    print(f"{a:10s} {A['tps']:7.2f} tok/s ({rel(A['tps'], B['tps']):+5.1f}%)  {A['ms_rd']:6.2f} ms/rd ({rel(A['ms_rd'], B['ms_rd']):+5.1f}%)  "
          f"{A['tok_rd']:5.3f} tok/rd ({rel(A['tok_rd'], B['tok_rd']):+5.1f}%)  accepted/pass {acc}  draft acc rate {A['rate']:.3f}  "
          f"passes " + " ".join(f"{v:.1f}" for v in A["passes"].values()) + f"  text {same}/{len(A['acc1'])} same as {ctl}  gates "
          + " ".join("OK" if i["ok"] else f"FAIL{i['slots']}/zd{i['zd']}" for i in A["inf"].values())
          + "  drafter " + "/".join(",".join(i["mib"]) or "?" for i in A["inf"].values()) + " MiB  CUDA1 free "
          + "/".join(",".join(i["free"]) or "?" for i in A["inf"].values()) + "  gaps>300ms " + " ".join(str(i["gaps"]) for i in A["inf"].values()))
print(f"\n== per-case paired acceptance (mean accepted tokens over passes; same text => fewer rounds; |delta| <= {TOL} is a tie)")
def paired(a, c, ks, tag=""):
    d = {k: R[a]["accm"][k] - R[c]["accm"][k] for k in ks}
    w = sum(1 for v in d.values() if v > TOL); l = sum(1 for v in d.values() if v < -TOL); t = len(d) - w - l
    m = w + l; k = min(w, l)
    p = min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    ta, tc = sum(R[a]["accm"][k] for k in ks), sum(R[c]["accm"][k] for k in ks)
    print(f"{a} vs {c}{tag}: {w} won / {l} lost / {t} tied, sign test p = {p:.3f}; accepted {ta:.1f} vs {tc:.1f} ({rel(ta, tc):+.2f}%)")
    return d
for a, c in pairs:
    if not R.get(a, {}).get("accm") or not R.get(c, {}).get("accm"):
        print(f"{a} vs {c}: missing"); continue
    ks = [k for k in R[a]["accm"] if k in R[c]["accm"]]
    d = paired(a, c, ks)
    print("   " + "  ".join(f"{k.replace('wedit_', '')}:{v:+g}" for k, v in sorted(d.items())))
    if HELD:
        paired(a, c, [k for k in ks if k in HELD], " (held-out cases)")
print("\npass-to-pass acceptance/text drift:" + ("".join("\n  " + x for x in drift) if drift else " none"))
print("stalls dropped:" + ("".join("\n  " + x for x in stalls) if stalls else " none"))
