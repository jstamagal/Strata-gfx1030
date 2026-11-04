#!/bin/bash
# mtpq A/B IQ2: the IQ2_XXS gate/up drafter (importance-weighted IQ2_XXS gate/up + GPTQ'd Q2_0 down, built from BF16,
# 637.5 MiB of experts: 37.5 MiB UNDER live's S2 table) against live and s2gptq-a on the live IQ3_S config, agent AND
# edit prompts, two passes (the second in reverse arm order).  Offline (held-out agent B) gated E[L] p>=0.7: live 2.959,
# s2gptq-a 2.979, iq2g 3.043 (+2.8%); edit 5.029 / 5.066 / 5.149.  The engine loads it as an all-native table
# (rt/experts.txt "format native 16 42"): no runtime change.
# Binary: strata-q38-mtpq build-hip/strata (main + native/mixed drafter experts + capture hook, capture off here).
# Every arm: STRATA_KV_PF_SLOTS=1 (live), pipeline trace on (>300 ms gaps mark window stalls; listed per pass).
# Gates per run: CUDA1 11776 expert slots, 100% resident, 4 zero-doorbell verify graphs; CUDA1 free VRAM printed.
# Text: md5 per case against the live arm (exact verify: a changed draft changes only which tokens are verified together).
# Both GPTQ variants are calibrated on agent requests 0/2/4 only: the other four agent cases and all edit cases are held out.
H=/home/ronald_rump/inbox/agents/claude/strata-ab
E=/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/build-hip/strata
EDIT=$H/edit-prompts.json
AGENT=/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json
M=/home/ronald_rump/Strata-data/mtp
# name|rt dir   (the first is the control)
ARMS=(
    "live|$M/rt"
    "s2gptq|$M/q38-s2-gptq-a"
    "iq2g|$M/q38-native-iq2xxs-gptq-a"
)
# name|rt dir   drafter profile (STRATA_DRAFT_TIMING=1 STRATA_MTP_PROFILE=1 STRATA_PIPELINE_TRACE=pipeline.trace), agent prompts, one pass
PROF=(

)
cd "$H" || exit 1
[ -x "$E" ] || { echo "GATE FAIL: $E missing"; exit 1; }
sha256sum "$E"
for a in "${ARMS[@]}" "${PROF[@]}"; do
    d=${a#*|}
    [ -f "$d/experts.bin" ] && [ -f "$d/dense.bin" ] || { echo "GATE FAIL: $d incomplete"; exit 1; }
done
for a in "${ARMS[@]}"; do for s in agent edit; do for p in p1 p2; do
    [ -e "$H/ab/mtpqi_${a%%|*}_${s}_$p" ] && { echo "GATE FAIL: $H/ab/mtpqi_${a%%|*}_${s}_$p exists"; exit 1; }
done; done; done
for a in "${PROF[@]}"; do [ -e "$H/ab/mtpqi_prof_${a%%|*}" ] && { echo "GATE FAIL: $H/ab/mtpqi_prof_${a%%|*} exists"; exit 1; }; done
unset STRATA_MTP_CAPTURE STRATA_DRAFT_TIMING STRATA_MTP_PROFILE STRATA_PIPELINE_TRACE
run() {
    local name=$1 prompts=$2 dir=$3
    shift 3
    env CFG="$H/qwen-iq3s.json" MODEL=qwen3.8-abl-iq3_s PROMPTS="$prompts" "$H/agab2.sh" "$name" "EXE=$E" \
        "STRATA_KV_PF_SLOTS=1" "ARG=--mtp $dir" "STRATA_PIPELINE_DEBUG=1" "STRATA_PIPELINE_TRACE=pipeline.trace" "$@"
    echo "HARNESS_STATUS $name $?"
}
echo "mtpq_abi start $(date +%H:%M)"
for a in "${ARMS[@]}"; do run "mtpqi_${a%%|*}_agent_p1" "$AGENT" "${a#*|}"; run "mtpqi_${a%%|*}_edit_p1" "$EDIT" "${a#*|}"; done
for (( i=${#ARMS[@]}-1; i>=0; i-- )); do a=${ARMS[$i]}
    run "mtpqi_${a%%|*}_edit_p2" "$EDIT" "${a#*|}"; run "mtpqi_${a%%|*}_agent_p2" "$AGENT" "${a#*|}"; done
for a in "${PROF[@]}"; do run "mtpqi_prof_${a%%|*}" "$AGENT" "${a#*|}" "STRATA_DRAFT_TIMING=1" "STRATA_MTP_PROFILE=1" "STRATA_PIPELINE_DEBUG=1" "STRATA_PIPELINE_TRACE=pipeline.trace"; done
python3 -I - "$H/ab" "${#ARMS[@]}" "${ARMS[@]}" "${PROF[@]}" <<'PY'
import glob, hashlib, json, os, re, sys
root = sys.argv[1]; na = int(sys.argv[2])
arms = [a.split("|", 1)[0] for a in sys.argv[3: 3 + na]]
prof = [a.split("|", 1)[0] for a in sys.argv[3 + na:]]
HELD = {"code_async_batcher", "code_typescript_tool_dispatch", "json_parallel_tool_plan", "json_patch_tool_payload"}
def run(name):
    D = f"{root}/{name}"
    if not os.path.isdir(D):
        return None
    cases = {}
    for f in sorted(glob.glob(D + "/out_*.json")):
        cid = os.path.basename(f)[4:-5]
        try:
            d = json.load(open(f)); t = d["timings"]; txt = d["choices"][0]["message"]["content"]
        except Exception as e:
            cases[cid] = {"error": str(e)}; continue
        n = t["predicted_n"]; ms = n / t["predicted_per_second"] * 1000; acc = t.get("draft_n_accepted") or 0
        cases[cid] = {"n": n, "ms": ms, "acc": acc, "dr": t.get("draft_n") or 0, "md5": hashlib.md5(txt.encode()).hexdigest()}
    log = open(D + "/engine.log", errors="replace").read() if os.path.exists(D + "/engine.log") else ""
    gate = {"slots": re.findall(r"CUDA1 runs layers \S+, expert cache (\d+) slots", log), "zd": log.count("zero-doorbell graph"),
            "resident": "100% of the experts resident" in log,
            "mtp_mib": re.findall(r"draft layer loaded, (\d+) MiB of VRAM", log),
            "cuda1_free": re.findall(r"CUDA1: (\d+) MiB of VRAM free with everything loaded", log),
            "timing": [l for l in log.splitlines() if "draft timing" in l or "mtp profile" in l][-4:]}
    gaps = []
    tr = D + "/pipeline.trace"
    if os.path.exists(tr):
        prev = None
        for l in open(tr):
            if l.startswith("#"):
                prev = None; continue
            try:
                tt = float(l.split()[0])
            except Exception:
                continue
            if prev is not None and tt - prev > 300:
                gaps.append(round(tt - prev))
            prev = tt
    gate["gaps"] = gaps if os.path.exists(tr) else "no trace"
    gate["ok"] = gate["slots"] == ["11776"] and gate["zd"] == 4 and gate["resident"] and not any("error" in c for c in cases.values())
    return cases, gate
def agg(cases, keep=lambda c: True):
    c = [v for k, v in cases.items() if keep(k) and "error" not in v]
    n = sum(x["n"] for x in c); ms = sum(x["ms"] for x in c); acc = sum(x["acc"] for x in c); dr = sum(x["dr"] for x in c)
    r = n - acc
    return {"tps": n / ms * 1000 if ms else 0, "ms_rd": ms / r if r else 0, "tok_rd": n / r if r else 0, "acc": acc, "dr": dr}
res = {}
for s in ("agent", "edit"):
    print(f"\n== {s}: both passes pooled (tok/s, accepted, ms/round, tokens/round); per pass tok/s; gates")
    base = None
    for a in arms:
        rs = [run(f"mtpqi_{a}_{s}_{p}") for p in ("p1", "p2")]
        rs = [r for r in rs if r]
        if not rs:
            print(f"{a:24s} MISSING"); continue
        pooled = {}
        for i, (cases, g) in enumerate(rs):
            for k, v in cases.items():
                pooled[f"{k}#{i}"] = v
        A = agg(pooled)
        Ah = agg(pooled, lambda k: k.split("#")[0] in HELD) if s == "agent" else None
        Ac = agg(pooled, lambda k: k.split("#")[0] not in HELD) if s == "agent" else None
        if base is None:
            base = (A, Ah, Ac, rs[0][0])
        same = sum(1 for k, v in rs[0][0].items() if "md5" in v and base[3].get(k, {}).get("md5") == v["md5"])
        rel = lambda x, b: (x / b - 1) * 100 if b else 0
        line = (f"{a:24s} {A['tps']:7.2f} tok/s ({rel(A['tps'], base[0]['tps']):+5.1f}%)  accepted {A['acc']:5d} "
                f"({rel(A['acc'], base[0]['acc']):+5.1f}%)  {A['ms_rd']:6.2f} ms/rd ({rel(A['ms_rd'], base[0]['ms_rd']):+5.1f}%)  "
                f"{A['tok_rd']:5.3f} tok/rd ({rel(A['tok_rd'], base[0]['tok_rd']):+5.1f}%)  passes "
                + " ".join(f"{agg(r[0])['tps']:.1f}" for r in rs) + f"  text {same}/{len(rs[0][0])} same  gates "
                + " ".join(("OK" if r[1]["ok"] else f"FAIL{r[1]['slots']}/zd{r[1]['zd']}/res{r[1]['resident']}") for r in rs)
                + f"  drafter {rs[0][1]['mtp_mib']} MiB, CUDA1 free {rs[0][1]['cuda1_free']}"
                + "  >300 ms gaps per pass " + " ".join(str(r[1]["gaps"]) for r in rs))
        if Ah:
            line += (f"\n{'':24s} held-out cases {Ah['tps']:7.2f} tok/s ({rel(Ah['tps'], base[1]['tps']):+5.1f}%), "
                     f"calibration cases {Ac['tps']:7.2f} tok/s ({rel(Ac['tps'], base[2]['tps']):+5.1f}%)")
        print(line)
print("\n== drafter profile arms (agent, one pass)")
for a in prof:
    r = run(f"mtpqi_prof_{a}")
    if not r:
        print(f"{a}: MISSING"); continue
    A = agg(r[0])
    print(f"{a}: {A['tps']:.2f} tok/s, {A['ms_rd']:.2f} ms/rd, {A['tok_rd']:.3f} tok/rd, gates {'OK' if r[1]['ok'] else 'FAIL'}")
    for l in r[1]["timing"]:
        print("   ", l)
PY
echo "mtpq_abi end $(date +%H:%M)"
