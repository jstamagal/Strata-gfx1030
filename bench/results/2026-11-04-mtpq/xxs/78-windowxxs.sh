#!/bin/bash
# Window XXS (coordinator 11-05 01:46): the target adoption decision, speed next to quality.
# Targets on the same main binary and a copy of the LIVE config taken at the window's start; only what the target needs
# changes (pack, native, ple-gguf, tokenizer, model_name):
#   live   SC117 GSQ-RCO abliterated IQ3_S (the live target)
#   xxs    SC117 GSQ-RCO abliterated IQ3_XXS (the candidate: same abliteration, lower quant)
#   iq2xs  SC117 GSQ-RCO abliterated IQ2_XS (longshot: kept only if it loads 100% resident; else its arms are skipped)
#   rco    ukisai GSQ-RCO IQ3_XXS, NOT abliterated (KING's model choice: measured and reported, never switched)
#   ud4    unsloth UD-Q4_K_XL (original Qwen; quality reference only: 111 GB cannot be resident, so no speed arms)
# 1. speed: agent + edit24, 2 passes mirrored (xx_<t>_<set>_<pass>), pipeline trace on all; per arm the kfd event log
#    (window FAB's hook, main's tools/hip/kfd). Gates: 100% experts resident, zero-doorbell graphs, 0 kfd episodes.
# 2. 36K prompt: one load per target, two fresh reads (pab2.sh + long-prompt.json, RUNS=2, as window PFX).
# 3. quality: one load per target + ud4, teacher-forced through the verify windows (the 10-06 harness method:
#    STRATA_LOGPOS, top 256, --short-read covering every prompt, no expert adaptation, no prompt reuse): each agent and
#    edit24 case's messages + the live target's own pass-1 reply (the same forced text for every target), and the
#    10-06 code / doc / prose texts; a second live load on agent + texts is the control (the reads must repeat).
# Readout: 78-windowxxs-read.py (speed, VRAM free per card, 36K prompt, KL / argmax / top-10 per pair and group).
# Expected length (inferred, not measured): ~2 h: 16 speed + 4 long-prompt loads ~50 min; 5 quality loads of ~74K forced
# rows (36K prompt + 34K reply + 3.3K text) at an estimated ~85 ms per 8-row window (the engine's per-row full-vocab
# log-softmax and top-256 sort on one CPU thread) ~13 min each, the control ~3 min. XXS_QEDIT=N scores only the first
# N edit24 cases in the quality step (default all 24; 12 saves ~25 min).
# Prepared only. The coordinator queues it.
set -uo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
E=$R/build-hip/strata
P=/home/ronald_rump/Strata-data/packs
MD=/home/ronald_rump/Strata-data/models
K=$R/tools/hip/kfd
AGENT=/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json
EDIT24=/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json
TP=$H/staging/trace_t1.py
QF=$H/staging/78-xxs-qforce.py
RD=$H/staging/78-windowxxs-read.py
TX=$H/staging/78-texts
AXX=$MD/swift-abl-IQ3_XXS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf
AI2=$MD/swift-abl-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00001-of-00002.gguf
RCO=/home/ronald_rump/.cache/huggingface/models/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
UD4=$MD/unsloth-UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL
unset STRATA_MTP_CAPTURE STRATA_DRAFT_TIMING STRATA_MTP_PROFILE STRATA_PIPELINE_TRACE STRATA_LOGPOS STRATA_MTP_TOP4
cd "$H" || exit 1
echo "window XXS start $(date -Is)"
declare -A NAME=([live]=qwen3.8-abl-iq3_s [xxs]=qwen3.8-abl-iq3_xxs [iq2xs]=qwen3.8-abl-iq2_xs [rco]=qwen3.8-rco-iq3_xxs
                 [ud4]=qwen3.8-flash-next-unsloth-ud-q4_k_xl)
(
    fail() { echo "GATE FAIL: $*"; echo 'WINDOWXXS CHECK FAILED'; exit 1; }
    pgrep -f '[l]lama-cli|[l]lama-server' >/dev/null && fail "a llama-cli / llama-server process is running"
    for f in "$E" "$AGENT" "$EDIT24" "$TP" "$QF" "$RD" "$TX/code.txt" "$TX/doc.txt" "$TX/prose.txt" "$H/agab2.sh" "$H/pab2.sh" \
             "$H/long-prompt.json" "$K/kfd_events.py" "$K/kfd_episodes.py" "$AXX" "$AI2" "$RCO" "$UD4-00001-of-00004.gguf" \
             "$UD4-00002-of-00004.gguf" "$P/sc117-swift-abl-iq3_xxs/tokenizer" "$P/sc117-swift-abl-iq2_xs/tokenizer" \
             "$P/swift-iq3_xxs/tokenizer" "$P/unsloth-ud-q4_k_xl/tokenizer"; do
        [ -e "$f" ] || fail "missing $f"
    done
    for n in "$H"/ab/xx_* "$H"/ab/xq_* "$H"/ab/xxs-*; do [ -e "$n" ] && fail "$n exists"; done
    KFD=1; sudo -n true 2>/dev/null || { KFD=0; echo "NOTE: no passwordless sudo: no kfd event logs (gate not applied)"; }
    mkdir -p "$H/ab"
    LIVE=$H/ab/xxs-live-cfg.json
    cp "$R/strata-sc117-IQ3_S-qwen-abliterated.json" "$LIVE"
    # the targets' configs: the live copy with only the target's files swapped (ud4: not resident, it cannot be)
    python3 -I - "$LIVE" "$H/ab" "$P" "$AXX" "$AI2" "$RCO" "$UD4" <<'PY' || fail "target configs"
import json, sys
live, ab, P, axx, ai2, rco, ud4 = sys.argv[1:]
T = {"live": None,
     "xxs": (f"{P}/sc117-swift-abl-iq3_xxs", axx, axx, "qwen3.8-abl-iq3_xxs"),
     "iq2xs": (f"{P}/sc117-swift-abl-iq2_xs", ai2, ai2, "qwen3.8-abl-iq2_xs"),
     "rco": (f"{P}/swift-iq3_xxs", rco, rco, "qwen3.8-rco-iq3_xxs"),
     "ud4": (f"{P}/unsloth-ud-q4_k_xl", f"{ud4}-00001-of-00004.gguf", f"{ud4}-00002-of-00004.gguf",
             "qwen3.8-flash-next-unsloth-ud-q4_k_xl")}
for t, sw in T.items():
    d = json.load(open(live))
    if sw:
        pack, nat, ple, name = sw
        a = d["args"]
        for flag, v in (("--pack", pack), ("--native", nat), ("--ple-gguf", ple)):
            a[a.index(flag) + 1] = v
        if t == "ud4":
            a.remove("--resident-experts")
        d["tokenizer"] = f"{pack}/tokenizer"
        d["model_name"] = name
    json.dump(d, open(f"{ab}/xxs-cfg-{t}.json", "w"), indent=1)
    print(f"cfg {t}: {' '.join(x for x in d['args'] if '/' in x and ('gguf' in x or 'packs' in x))} | {d['model_name']}")
PY
    sha256sum "$E" "$LIVE" "$H"/ab/xxs-cfg-*.json | tee "$H/ab/xxs-inputs.sha256"
    python3 -I -c 'import json,sys; e=json.load(open(sys.argv[1]))["env"]; print("live env IMMUNE/HC_DOWN2/HEAD_PROXY:", {k: e.get(k) for k in ("STRATA_HOST_IMMUNE","STRATA_HC_DOWN2","STRATA_MTP_HEAD_PROXY")})' "$LIVE"
    boot_ns() { python3 -I -c 'import time; print(time.clock_gettime_ns(time.CLOCK_BOOTTIME))'; }
    watch_start() {   # D: window FAB's memory/pid poller and kfd event log
        ( while true; do
              pids=""
              for q in /sys/class/kfd/kfd/proc/*; do q=${q##*/}; c=$(cat /proc/$q/comm 2>/dev/null)
                  [ "$c" = strata-host ] || [ "$c" = strata ] && pids="$pids,$q"; done
              echo "$(date +%s%3N) $(awk '/^MemAvailable/{print $2}' /proc/meminfo) 0 ${pids#,}"; sleep 2
          done ) > "$1/mem.log" &
        WSP=$!
        WKP=
        if [ "$KFD" = 1 ]; then sudo -n python3 -I "$K/kfd_events.py" "$1/kfd.log" --all --secs 5400 & WKP=$!; fi
        echo "$(boot_ns) $(date +%s%3N)" > "$1/span"
    }
    watch_stop() {
        echo "$(boot_ns) $(date +%s%3N)" >> "$1/span"
        sleep 1
        [ -n "$WKP" ] && { sudo -n kill "$WKP" 2>/dev/null; wait "$WKP" 2>/dev/null; }
        kill "$WSP" 2>/dev/null; wait "$WSP" 2>/dev/null
    }
    fails=0; IQ2_SKIP=0
    resident() { grep -q '100% of the experts resident' "$1/engine.log" 2>/dev/null; }
    arm() {   # target set pass
        local t=$1 k=$2 p=$3 n=xx_$1_$2_$3 pr=$AGENT rc D
        D=$H/ab/$n
        [ "$k" = edit ] && pr=$EDIT24
        if [ "$t" = iq2xs ] && [ "$IQ2_SKIP" = 1 ]; then echo "arm $n skipped (IQ2_XS did not load resident)"; return; fi
        [ -e "$D" ] && { echo "GATE FAIL: ab/$n exists"; fails=$((fails + 1)); return; }
        mkdir -p "$D"; watch_start "$D"
        echo "arm $n start $(date +%H:%M:%S)"
        env CFG="$H/ab/xxs-cfg-$t.json" MODEL=${NAME[$t]} PROMPTS="$pr" "$H/agab2.sh" "$n" "EXE=$E" "CFG.host=127.0.0.1" \
            "STRATA_PIPELINE_DEBUG=1" "STRATA_PIPELINE_TRACE=pipeline.trace" > "$D/harness.out" 2>&1
        rc=$?; watch_stop "$D"
        echo "HARNESS_STATUS $n $rc"
        if [ "$t" = iq2xs ]; then
            if ! resident "$D"; then IQ2_SKIP=1; echo "NOTE: IQ2_XS did not load 100% resident ($n): its other arms are skipped"; fi
        elif [ "$rc" -ne 0 ]; then fails=$((fails + 1)); fi
    }
    for k in agent edit; do for t in live xxs iq2xs rco; do arm $t $k 1; done; done
    for k in edit agent; do for t in rco iq2xs xxs live; do arm $t $k 2; done; done
    longarm() {   # target
        local t=$1 n=xx_$1_long rc D
        D=$H/ab/$n
        if [ "$t" = iq2xs ] && [ "$IQ2_SKIP" = 1 ]; then echo "arm $n skipped"; return; fi
        [ -e "$D" ] && { echo "GATE FAIL: ab/$n exists"; fails=$((fails + 1)); return; }
        mkdir -p "$D"; watch_start "$D"
        echo "arm $n start $(date +%H:%M:%S)"
        env CFG="$H/ab/xxs-cfg-$t.json" MODEL=${NAME[$t]} PROMPT="$H/long-prompt.json" RUNS=2 MAXTOK=32 \
            "$H/pab2.sh" "$n" "EXE=$E" "CFG.host=127.0.0.1" > "$D/harness.out" 2>&1
        rc=$?; watch_stop "$D"
        echo "HARNESS_STATUS $n $rc"   # pab2 ends waiting for the server it stopped: 143 is its normal end
        if [ "$rc" -ne 0 ] && [ "$rc" -ne 143 ] && [ "$t" != iq2xs ]; then fails=$((fails + 1)); fi
    }
    for t in live xxs iq2xs rco; do longarm $t; done
    RQ=$H/ab/xxs-requests.json
    if python3 -I "$QF" build --agent "$AGENT" --agent-outs "$H/ab/xx_live_agent_1" --edit "$EDIT24" \
        --edit-outs "$H/ab/xx_live_edit_1" --texts "$TX" --out "$RQ" --edit-limit "${XXS_QEDIT:-0}"; then
        qarm() {   # target [groups]
            local t=$1 n=xq_$1 only=${2:-} cfgt=$1 rc
            [ "$t" = live_ctl ] && cfgt=live
            if [ "$t" = iq2xs ] && [ "$IQ2_SKIP" = 1 ]; then echo "arm $n skipped"; return; fi
            echo "arm $n start $(date +%H:%M:%S) ${only:+(only $only)}"
            python3 -I "$QF" run --name "$n" --cfg "$H/ab/xxs-cfg-$cfgt.json" --model "${NAME[$cfgt]}" --exe "$E" \
                --requests "$RQ" ${only:+--only "$only"} > "$H/ab/.xq-$n.out" 2>&1
            rc=$?; mkdir -p "$H/ab/$n"; mv "$H/ab/.xq-$n.out" "$H/ab/$n/harness.out"
            tail -1 "$H/ab/$n/harness.out"
            echo "HARNESS_STATUS $n $rc"
            if [ "$rc" -ne 0 ] && [ "$t" != iq2xs ]; then fails=$((fails + 1)); fi
        }
        qarm live; qarm xxs; qarm iq2xs; qarm rco; qarm ud4; qarm live_ctl agent,text
    else
        echo "GATE FAIL: the forced requests could not be built (live pass-1 outputs missing?)"; fails=$((fails + 1))
    fi
    sha256sum -c --quiet "$H/ab/xxs-inputs.sha256" || { echo "GATE FAIL: binary or configs changed during the window"; fails=$((fails + 1)); }
    python3 -I "$RD" "$H/ab" "$fails" --requests "$RQ" --kfd-episodes "$K/kfd_episodes.py" --trace "$TP"
) > "$H/windowxxs.out" 2>&1
echo "WINDOWXXS DONE $(date -Is)"
