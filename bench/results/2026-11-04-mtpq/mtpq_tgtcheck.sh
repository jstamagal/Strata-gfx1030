#!/bin/bash
# mtpq target-mismatch check: does the SAME drafter get more tokens per round on other targets than on the live
# abliterated IQ3_S?  Old single runs said rt drafter 2.48-2.49 tok/rd on UD-Q4_K_XL vs 2.27-2.28 on abl IQ3_S (+9%), on
# an older build with other drafter flags.  Four targets separate abliteration from quant level:
#   abl     SC117 Swift-1.5 GSQ-RCO abliterated IQ3_S   (live target)
#   ablxxs  SC117 Swift-1.5 GSQ-RCO abliterated IQ3_XXS (same abliteration, lower quant)
#   rco     ukisai Swift-1.5 GSQ-RCO IQ3_XXS             (NOT abliterated, same quant as ablxxs: rco vs ablxxs = abliteration only)
#   ud4     unsloth Qwen3.8-Flash-Next UD-Q4_K_XL        (original Qwen at a higher quant: ud4 vs rco = GSQ-RCO recipe + quant)
# Drafters: s2gptq-a (live) on all four; rt on abl and ud4 as well.  Same drafter flags everywhere: main build-hip,
# --spec 8 --spec-min-p 0.7 --mtp-max-t 3, en draft vocab, head proxy, STRATA_KV_PF_SLOTS=1, pipeline-windows 2.
# Residency: default expert cache on every arm (no --resident-experts): UD-Q4_K_XL is 111 GB of weights against 97 GB
# of RAM, so it cannot be fully resident; each arm's residency line is printed.  Each target keeps its model flags.
# Agent set (6 cases), 2 passes, targets interleaved (p1 abl ud4 rco ablxxs, p2 reversed).  Texts differ between
# targets: per case tok/rd and per-step accept (accepted / drafted) are compared by prompt, not by text.
# 12 runs, ~30-35 min (the UD-Q4 arms read experts from RAM/disk: slower decode, same acceptance metric).
H=/home/ronald_rump/inbox/agents/claude/strata-ab
E=/home/ronald_rump/Strata_donttouch/build-hip/strata
AGENT=/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json
M=/home/ronald_rump/Strata-data/mtp
P=/home/ronald_rump/Strata-data/packs
RCO=/home/ronald_rump/.cache/huggingface/models/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS
AXX=/home/ronald_rump/Strata-data/models/swift-abl-IQ3_XXS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS
cd "$H" || exit 1
pgrep -f '[l]lama-cli|[l]lama-server' >/dev/null && { echo "GATE FAIL: a llama-cli / llama-server process is running"; pgrep -af '[l]lama-cli|[l]lama-server' | cut -c1-120; exit 1; }
[ -x "$E" ] && [ -f "$H/qwen-iq3s.json" ] && [ -f "$H/qwen-ud4-live.json" ] && [ -f "$AGENT" ] || { echo "GATE FAIL: binary, config or prompts missing"; exit 1; }
for f in "$RCO-00001-of-00002.gguf" "$RCO-00002-of-00002.gguf" "$AXX-00001-of-00002.gguf" "$AXX-00002-of-00002.gguf"; do [ -s "$f" ] || { echo "GATE FAIL: $f missing"; exit 1; }; done
for d in $P/swift-iq3_xxs $P/sc117-swift-abl-iq3_xxs $M/rt $M/q38-s2-gptq-a; do [ -d "$d" ] || { echo "GATE FAIL: $d missing"; exit 1; }; done
ARMS=(abl_s2g ud4_s2g abl_rt ud4_rt rco_s2g ablxxs_s2g)
for a in "${ARMS[@]}"; do for p in p1 p2; do [ -e "$H/ab/mtpqt_${a}_$p" ] && { echo "GATE FAIL: $H/ab/mtpqt_${a}_$p exists"; exit 1; }; done; done
sha256sum "$E"
unset STRATA_MTP_CAPTURE STRATA_DRAFT_TIMING STRATA_MTP_PROFILE STRATA_PIPELINE_TRACE
run() {   # target drafter pass
    local t=$1 dr=$2 p=$3 cfg model extra=()
    case $t in
        abl) cfg=$H/qwen-iq3s.json; model=qwen3.8-abl-iq3_s ;;
        ud4) cfg=$H/qwen-ud4-live.json; model=qwen3.8-flash-next-unsloth-ud-q4_k_xl ;;
        rco) cfg=$H/qwen-iq3s.json; model=qwen3.8-rco-iq3_xxs
             extra=("ARG=--pack $P/swift-iq3_xxs" "ARG=--native $RCO-00001-of-00002.gguf" "ARG=--ple-gguf $RCO-00002-of-00002.gguf"
                    "CFG.tokenizer=$P/swift-iq3_xxs/tokenizer" "CFG.model_name=qwen3.8-rco-iq3_xxs") ;;
        ablxxs) cfg=$H/qwen-iq3s.json; model=qwen3.8-abl-iq3_xxs
             extra=("ARG=--pack $P/sc117-swift-abl-iq3_xxs" "ARG=--native $AXX-00001-of-00002.gguf" "ARG=--ple-gguf $AXX-00002-of-00002.gguf"
                    "CFG.tokenizer=$P/sc117-swift-abl-iq3_xxs/tokenizer" "CFG.model_name=qwen3.8-abl-iq3_xxs") ;;
    esac
    case $dr in s2g) d=$M/q38-s2-gptq-a ;; rt) d=$M/rt ;; esac
    env CFG="$cfg" MODEL=$model PROMPTS="$AGENT" "$H/agab2.sh" "mtpqt_${t}_${dr}_$p" "EXE=$E" "ARG=--mtp $d" "${extra[@]}" \
        "STRATA_KV_PF_SLOTS=1" "STRATA_MTP_HEAD_PROXY=1" "STRATA_PIPELINE_DEBUG=1" "STRATA_PIPELINE_TRACE=pipeline.trace"
    echo "HARNESS_STATUS mtpqt_${t}_${dr}_$p $?"
}
echo "mtpq_tgtcheck start $(date +%H:%M)"
for t in abl ud4 rco ablxxs; do run $t s2g p1; case $t in abl|ud4) run $t rt p1 ;; esac; done
for t in ablxxs rco ud4 abl; do case $t in abl|ud4) run $t rt p2 ;; esac; run $t s2g p2; done
python3 -I - "$H/ab" "${ARMS[@]}" <<'PY'
import glob, json, os, re, sys
root, arms = sys.argv[1], sys.argv[2:]
def run(D):
    out = {}
    for f in sorted(glob.glob(D + "/out_*.json")):
        try:
            t = json.load(open(f))["timings"]
        except Exception:
            continue
        out[os.path.basename(f)[4:-5]] = (t["predicted_n"], t.get("draft_n_accepted") or 0, t.get("draft_n") or 0, t["predicted_per_second"])
    log = open(D + "/engine.log", errors="replace").read() if os.path.exists(D + "/engine.log") else ""
    res = [l.strip()[:150] for l in log.splitlines() if "experts resident" in l or "plain mmap" in l or "resident mode" in l][:2]
    return out, res
R = {a: {p: run(f"{root}/mtpqt_{a}_{p}") for p in ("p1", "p2") if os.path.isdir(f"{root}/mtpqt_{a}_{p}")} for a in arms}
cases = sorted({c for a in R for p in R[a] for c in R[a][p][0]})
print("== per case: tok/rd (tokens / rounds) and per-step accept (accepted / drafted), pass 1 / pass 2")
print(f"{'case':32s} " + " ".join(f"{a:>22s}" for a in arms))
for c in cases:
    cells = []
    for a in arms:
        xs = [R[a][p][0].get(c) for p in ("p1", "p2") if p in R[a]]
        cells.append("/".join(f"{x[0] / (x[0] - x[1]):.3f}" for x in xs if x) + " " + "/".join(f"{x[1] / max(x[2], 1):.3f}" for x in xs if x))
    print(f"{c:32s} " + " ".join(f"{s:>22s}" for s in cells))
print("\n== pooled over cases and passes (vs abl with the same drafter)")
pool = {}
for a in arms:
    n = acc = dr = 0
    for p in R[a]:
        for x in R[a][p][0].values():
            n += x[0]; acc += x[1]; dr += x[2]
    pool[a] = (n / (n - acc) if n > acc else 0, acc / max(dr, 1))
for a in arms:
    ref = pool.get("abl_" + a.split("_")[1])
    rel = (pool[a][0] / ref[0] - 1) * 100 if ref and ref[0] else 0
    print(f"{a:12s} tok/rd {pool[a][0]:.3f} ({rel:+.1f}% vs abl)  per-step accept {pool[a][1]:.3f}  residency: " + " | ".join(R[a][p][1][0] if R[a][p][1] else "?" for p in R[a]))
PY
echo "mtpq_tgtcheck end $(date +%H:%M)"
