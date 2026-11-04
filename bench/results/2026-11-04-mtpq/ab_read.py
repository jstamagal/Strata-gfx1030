"""read mtpq_ab1: per arm and prompt set, both passes; a case whose one pass is >= 20% slower than its other pass with
the same text and drafts within 3% is a pipeline-window stall (it hits every binary) and that pass is dropped for
the case.  Reports tok/s (stall-free), accepted, ms/round, tokens/round, against the first arm; then the profile arms'
draft timing / stage profile lines.
usage: ab_read.py AB_ROOT arm[,arm...] prof[,prof...]"""
import glob
import hashlib
import json
import os
import re
import sys

root = sys.argv[1]
arms = sys.argv[2].split(",")
prof = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else []
HELD = {"code_async_batcher", "code_typescript_tool_dispatch", "json_parallel_tool_plan", "json_patch_tool_payload"}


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


def gates(D):
    log = open(D + "/engine.log", errors="replace").read() if os.path.exists(D + "/engine.log") else ""
    s = re.findall(r"CUDA1 runs layers \S+, expert cache (\d+) slots", log)
    return s == ["11776"] and log.count("zero-doorbell graph") == 4 and "100% of the experts resident" in log, log


stalls = []
summary = {}
for s in ("agent", "edit"):
    print(f"\n== {s} (stall-free per case; vs {arms[0]})")
    base = None
    for a in arms:
        ps = {p: cases(f"{root}/mtpq1_{a}_{s}_{p}") for p in ("p1", "p2") if os.path.isdir(f"{root}/mtpq1_{a}_{s}_{p}")}
        g = {p: gates(f"{root}/mtpq1_{a}_{s}_{p}")[0] for p in ps}
        keep = []
        for cid in sorted(set().union(*[set(c) for c in ps.values()])):
            runs = [(p, c[cid]) for p, c in ps.items() if c.get(cid)]
            if len(runs) == 2:
                (p1, r1), (p2, r2) = runs
                t1, t2 = r1["n"] / r1["ms"], r2["n"] / r2["ms"]
                same = r1["md5"] == r2["md5"] and abs(r1["acc"] - r2["acc"]) <= 0.03 * max(r1["acc"], 1)
                if same and min(t1, t2) < 0.8 * max(t1, t2):
                    slow = p1 if t1 < t2 else p2
                    stalls.append(f"{a} {s} {cid} {slow}: {min(t1, t2) * 1000:.1f} vs {max(t1, t2) * 1000:.1f} tok/s")
                    runs = [x for x in runs if x[0] != slow]
            keep += [(cid, r) for _, r in runs]
        def agg(sel):
            rs = [r for c, r in keep if sel(c)]
            n = sum(r["n"] for r in rs); ms = sum(r["ms"] for r in rs); acc = sum(r["acc"] for r in rs); dr = sum(r["dr"] for r in rs)
            rd = n - acc
            return {"tps": n / ms * 1000 if ms else 0, "acc_per_tok": acc / n if n else 0, "ms_rd": ms / rd if rd else 0,
                    "tok_rd": n / rd if rd else 0, "acc_rate": acc / dr if dr else 0}
        A = agg(lambda c: True)
        Ah = agg(lambda c: c in HELD) if s == "agent" else None
        if base is None:
            base = (A, Ah)
        rel = lambda x, b: (x / b - 1) * 100 if b else 0
        summary[(a, s)] = A
        line = (f"{a:8s} {A['tps']:7.2f} tok/s ({rel(A['tps'], base[0]['tps']):+5.1f}%)  {A['ms_rd']:6.2f} ms/rd "
                f"({rel(A['ms_rd'], base[0]['ms_rd']):+5.1f}%)  {A['tok_rd']:5.3f} tok/rd ({rel(A['tok_rd'], base[0]['tok_rd']):+5.1f}%)  "
                f"draft acc rate {A['acc_rate']:.3f}  gates {'OK' if all(g.values()) else g}")
        if Ah:
            line += f"  | held-out cases {Ah['tps']:.2f} tok/s ({rel(Ah['tps'], base[1]['tps']):+5.1f}%), {Ah['tok_rd']:.3f} tok/rd ({rel(Ah['tok_rd'], base[1]['tok_rd']):+5.1f}%)"
        print(line)
print("\nstalls dropped:" + ("".join("\n  " + x for x in stalls) if stalls else " none"))
if prof:
    print("\n== profile arms (agent, one pass)")
    for a in prof:
        D = f"{root}/mtpq1_prof_{a}"
        if not os.path.isdir(D):
            print(f"{a}: missing"); continue
        c = {k: v for k, v in cases(D).items() if v}
        n = sum(r["n"] for r in c.values()); ms = sum(r["ms"] for r in c.values()); acc = sum(r["acc"] for r in c.values())
        ok, log = gates(D)
        print(f"{a}: {n / ms * 1000:.2f} tok/s, {ms / (n - acc):.2f} ms/rd, {n / (n - acc):.3f} tok/rd, gates {'OK' if ok else 'FAIL'}")
        tl = [l for l in log.splitlines() if "draft timing" in l or "mtp profile" in l]
        for l in tl[-4:]:
            print("   ", l.split("strata mtp ")[-1])
        tr = D + "/pipeline.tsv"
        if os.path.exists(tr):
            gaps = []
            prev = None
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
            print(f"    pipeline.tsv gaps > 300 ms: {gaps[:10]}{' ...' if len(gaps) > 10 else ''}")
