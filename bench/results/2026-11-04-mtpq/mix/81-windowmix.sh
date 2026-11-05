#!/bin/bash
# Window MIX (coordinator 11-05 04:20): mixed Qwen-abl target packs - most of IQ2_XS's speed for less of its KL.
# Every target is KING's live model (SC117's abliterated ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO), on the same main
# binary and a copy of the LIVE config taken at the window's start; only the target's files change:
#   live    IQ3_S (the live target)
#   iq3xxs  SC117 Qwen-abl IQ3_XXS (pure quant step, never measured before on KING's model)
#   iq2xs   SC117 Qwen-abl IQ2_XS (pure quant step)
#   mixa    IQ2_XS + ffn_down_exps IQ4_NL on the 40 layers any tier has it + mixp's IQ1_M lift (sc117-abl-mix-a)
#   mixb    IQ2_XS dense + head; per layer the lowest-error gate+up of the three tiers, down as mixa (sc117-abl-mix-b)
#   mixc    mixb + the IQ3_S head (output.weight Q6_K, --native-head-gguf the live shard 1)
#   mixd    quality only, attribution: IQ3_S dense + head with IQ2_XS experts (sc117-abl-mix-d)
#   mixp    36K prompt only: IQ2_XS with its three IQ1_M gate/up layers (8, 13, 37) lifted to IQ2_S / IQ2_S / IQ3_XXS
#           (sc117-abl-mix-p).  IQ1_M has no MMQ or Strata prompt tile on HIP (the prompt's FP16 path): does lifting
#           them recover IQ2_XS's 36K-prompt loss?  (mixa carries the same lift.)
#   ud4     unsloth UD-Q4_K_XL, quality reference only (reused from Window XXS when binary, live config and requests
#           are Window XXS's: MIX_UD4=auto, the default; MIX_UD4=run always runs it, ~12 min)
# Mixed packs: ~/inbox/agents/claude/mtpq/mix/mixpack.py (no weight copies: native_experts.txt v4 names per role a
# tier file symlinked beside the --native shard).  Each pack is re-checked here (the engine's native_experts.txt
# checks, in Python) before anything runs.
# 1. speed: agent + edit24, MIX_PASSES (default 2) mirrored passes (mx_<t>_<set>_<pass>), pipeline trace on all, kfd
#    event log per arm.  Gates: 100% experts resident, zero-doorbell graphs, 0 kfd episodes.  A non-live target whose
#    first arm is not 100% resident keeps its quality arm but skips its other speed arms (ab/mx_<t>.skipped).
# 2. 36K prompt: one load per speed target and mixp, two fresh reads (pab2.sh + long-prompt.json, RUNS=2); the reader
#    shows run 2 next to the mean (a target's run 1 reads its GGUF cold from the page cache: Window XXS, xxs 2356 -> 2641).
# 3. quality: Window XXS's forced texts (its requests.json, staged copy, sha-pinned) through 78-xxs-qforce.py, one
#    load per target + the attribution arm, ud4, and a second live load on agent + texts as the control.
#    MIX_QONLY=agent,text skips the edit24 rows (~5 of ~7.5 min per quality load).
# Readout: 81-windowmix-read.py (speed, VRAM free per card, 36K, KL / argmax per pair vs live and vs ud4, MIX SUMMARY).
# Expected length (inferred from Window XXS's timeline, not measured): speed 24 arms x ~2.6 min + 7 long x ~1.8 min
# ~75 min (MIX_PASSES=1: ~44); quality 7 loads x ~7.5 min + control ~2 min ~55 min, + ud4 ~12 min when not reused.
# ~2.2 h in all with ud4 reused.  MIX_DRYRUN=1: the checks and configs only, no engine.
# Prepared only. The coordinator queues it.
set -uo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
E=$R/build-hip/strata
P=/home/ronald_rump/Strata-data/packs
MD=/home/ronald_rump/Strata-data/models
K=$R/tools/hip/kfd
S=$H/staging
AGENT=/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json
EDIT24=/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json
TP=$S/trace_t1.py
QF=$S/78-xxs-qforce.py
RD=$S/81-windowmix-read.py
RD78=$S/78-windowxxs-read.py
MP=$S/81-mix/mixpack.py
RQ=$S/81-mix/requests.json
RQ_SHA=75c465d593ab3c592ae45f767c13403e1c5c0192e13fad5a1d45fcb7a495f5fa      # Window XXS's ab/xxs-requests.json
XXS_EXE_SHA=063bf7542446d28ca8f2c4fda4de8c794ce75c59c9bf71b44b6a223b94a743cc # Window XXS's binary
XXS_CFG_SHA=0516e3f77e86a95523d07b009479d77b09e3f979b7a5f3e398a09fb81108ae6e # Window XXS's live config copy
XXS_UD4=$H/ab/xq_ud4/logpos.tsv
XXS_UD4_SHA=4552239e8ee1b4dffb91be1360a986284bc267598a440c787646ac3f75af2fef
LIVE1=$MD/swift-abl-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf
Q=Qwen3.8-Flash-Next-GSQ-RCO-abliterated
UD4=$MD/unsloth-UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL
SPEED="live iq3xxs iq2xs mixa mixb mixc"
QUAL="live iq3xxs iq2xs mixa mixb mixc mixd"
AB=$H/ab; OUT=$H/windowmix.out
if [ "${MIX_DRYRUN:-0}" = 1 ]; then AB=${MIX_DRYRUN_DIR:?MIX_DRYRUN needs MIX_DRYRUN_DIR}; OUT=$AB/windowmix-dryrun.out; mkdir -p "$AB"; fi
unset STRATA_MTP_CAPTURE STRATA_DRAFT_TIMING STRATA_MTP_PROFILE STRATA_PIPELINE_TRACE STRATA_LOGPOS STRATA_MTP_TOP4
cd "$H" || exit 1
echo "window MIX start $(date -Is)"
declare -A NAME=([live]=qwen3.8-abl-iq3_s [iq3xxs]=qwen3.8-abl-q-iq3_xxs [iq2xs]=qwen3.8-abl-q-iq2_xs
                 [mixa]=qwen3.8-abl-mix-a [mixb]=qwen3.8-abl-mix-b [mixc]=qwen3.8-abl-mix-c [mixd]=qwen3.8-abl-mix-d
                 [mixp]=qwen3.8-abl-mix-p
                 [ud4]=qwen3.8-flash-next-unsloth-ud-q4_k_xl)
(
    fail() { echo "GATE FAIL: $*"; echo 'WINDOWMIX CHECK FAILED'; exit 1; }
    pgrep -f '[l]lama-cli|[l]lama-server' >/dev/null && fail "a llama-cli / llama-server process is running"
    for f in "$E" "$AGENT" "$EDIT24" "$TP" "$QF" "$RD" "$RD78" "$MP" "$RQ" "$H/agab2.sh" "$H/pab2.sh" "$H/long-prompt.json" \
             "$K/kfd_events.py" "$K/kfd_episodes.py" "$LIVE1" "$UD4-00001-of-00004.gguf" "$UD4-00002-of-00004.gguf" \
             "$MD/qwen-abl-IQ3_XXS/$Q-IQ3_XXS-00001-of-00002.gguf" "$MD/qwen-abl-IQ2_XS/$Q-IQ2_XS-00001-of-00002.gguf" \
             "$MD/qwen-abl-mix-a/$Q-IQ2_XS-00001-of-00002.gguf" "$MD/qwen-abl-mix-b/$Q-IQ2_XS-00001-of-00002.gguf" \
             "$MD/qwen-abl-mix-d/$Q-IQ3_S-00001-of-00002.gguf" "$MD/qwen-abl-mix-p/$Q-IQ2_XS-00001-of-00002.gguf" \
             "$P/unsloth-ud-q4_k_xl/tokenizer"; do
        [ -e "$f" ] || fail "missing $f"
    done
    echo "$RQ_SHA  $RQ" | sha256sum -c --quiet || fail "the staged requests are not Window XXS's"
    for n in "$H"/ab/mx_* "$H"/ab/mq_* "$AB"/mix-*; do [ -e "$n" ] && fail "$n exists"; done
    # the packs: the engine's native_experts.txt checks (Python port), and the base files identical to the live pack's
    for m in iq3_xxs:IQ3_XXS:qwen-abl-IQ3_XXS iq2_xs:IQ2_XS:qwen-abl-IQ2_XS mix-a:IQ2_XS:qwen-abl-mix-a \
             mix-b:IQ2_XS:qwen-abl-mix-b mix-d:IQ3_S:qwen-abl-mix-d mix-p:IQ2_XS:qwen-abl-mix-p; do
        IFS=: read -r pk ty dir <<< "$m"
        o=$(python3 -I "$MP" check --pack "$P/sc117-abl-$pk" --native "$MD/$dir/$Q-$ty-00001-of-00002.gguf" 2>&1)
        echo "pack sc117-abl-$pk: $o"
        [ "$o" = OK ] || fail "pack sc117-abl-$pk"
        cmp -s "$P/sc117-abl-$pk/dense.bin" "$P/sc117-abl-iq3_s/dense.bin" || fail "sc117-abl-$pk dense.bin differs from the live pack's"
        diff -q <(tail -n +2 "$P/sc117-abl-$pk/index.txt") <(tail -n +2 "$P/sc117-abl-iq3_s/index.txt") >/dev/null \
            || fail "sc117-abl-$pk index.txt rows differ from the live pack's"
        diff -rq "$P/sc117-abl-$pk/tokenizer" "$P/sc117-abl-iq3_s/tokenizer" >/dev/null || fail "sc117-abl-$pk tokenizer differs"
    done
    KFD=1; sudo -n true 2>/dev/null || { KFD=0; echo "NOTE: no passwordless sudo: no kfd event logs (gate not applied)"; }
    mkdir -p "$H/ab" "$AB"
    LIVE=$AB/mix-live-cfg.json
    cp "$R/strata-sc117-IQ3_S-qwen-abliterated.json" "$LIVE"
    python3 -I - "$LIVE" "$AB" "$P" "$MD" "$Q" "$LIVE1" "$UD4" <<'PY' || fail "target configs"
import json, sys
live, ab, P, MD, Q, live1, ud4 = sys.argv[1:]
def tier(pack, d, ty, name, extra=()):
    return (f"{P}/{pack}", f"{MD}/{d}/{Q}-{ty}-00001-of-00002.gguf", f"{MD}/{d}/{Q}-{ty}-00002-of-00002.gguf", name, list(extra))
T = {"live": None,
     "iq3xxs": tier("sc117-abl-iq3_xxs", "qwen-abl-IQ3_XXS", "IQ3_XXS", "qwen3.8-abl-q-iq3_xxs"),
     "iq2xs": tier("sc117-abl-iq2_xs", "qwen-abl-IQ2_XS", "IQ2_XS", "qwen3.8-abl-q-iq2_xs"),
     "mixa": tier("sc117-abl-mix-a", "qwen-abl-mix-a", "IQ2_XS", "qwen3.8-abl-mix-a"),
     "mixb": tier("sc117-abl-mix-b", "qwen-abl-mix-b", "IQ2_XS", "qwen3.8-abl-mix-b"),
     "mixc": tier("sc117-abl-mix-b", "qwen-abl-mix-b", "IQ2_XS", "qwen3.8-abl-mix-c", ("--native-head-gguf", live1)),
     "mixd": tier("sc117-abl-mix-d", "qwen-abl-mix-d", "IQ3_S", "qwen3.8-abl-mix-d"),
     "mixp": tier("sc117-abl-mix-p", "qwen-abl-mix-p", "IQ2_XS", "qwen3.8-abl-mix-p"),
     "ud4": (f"{P}/unsloth-ud-q4_k_xl", f"{ud4}-00001-of-00004.gguf", f"{ud4}-00002-of-00004.gguf",
             "qwen3.8-flash-next-unsloth-ud-q4_k_xl", [])}
for t, sw in T.items():
    d = json.load(open(live))
    if sw:
        pack, nat, ple, name, extra = sw
        a = d["args"]
        for flag, v in (("--pack", pack), ("--native", nat), ("--ple-gguf", ple)):
            a[a.index(flag) + 1] = v
        if "--native-head-gguf" in a:
            raise SystemExit("the live config already names --native-head-gguf: the mixc swap would be ambiguous")
        a += extra
        if t == "ud4":
            a.remove("--resident-experts")
        d["tokenizer"] = f"{pack}/tokenizer"
        d["model_name"] = name
    json.dump(d, open(f"{ab}/mix-cfg-{t}.json", "w"), indent=1)
    print(f"cfg {t}: {' '.join(x for x in d['args'] if '/' in x and ('gguf' in x or 'packs' in x))} | {d['model_name']}")
PY
    sha256sum "$E" "$LIVE" "$RQ" "$AB"/mix-cfg-*.json "$P"/sc117-abl-{iq3_xxs,iq2_xs,mix-a,mix-b,mix-d,mix-p}/native_experts.txt \
        | tee "$AB/mix-inputs.sha256"
    python3 -I -c 'import json,sys; e=json.load(open(sys.argv[1]))["env"]; print("live env IMMUNE/HC_DOWN2/HEAD_PROXY:", {k: e.get(k) for k in ("STRATA_HOST_IMMUNE","STRATA_HC_DOWN2","STRATA_MTP_HEAD_PROXY")})' "$LIVE"
    PASSES=${MIX_PASSES:-2}
    echo "plan: speed targets $SPEED, passes $PASSES; 36K $SPEED mixp; quality $QUAL + ud4 (${MIX_UD4:-auto}) + live_ctl; quality groups ${MIX_QONLY:-all}"
    [ "${MIX_DRYRUN:-0}" = 1 ] && { echo "MIX_DRYRUN: stopping before any engine"; exit 0; }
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
    fails=0
    resident() { grep -q '100% of the experts resident' "$1/engine.log" 2>/dev/null; }
    arm() {   # target set pass
        local t=$1 k=$2 p=$3 n=mx_$1_$2_$3 pr=$AGENT rc D
        D=$H/ab/$n
        [ "$k" = edit ] && pr=$EDIT24
        if [ -e "$H/ab/mx_$t.skipped" ]; then echo "arm $n skipped ($t did not load resident)"; return; fi
        [ -e "$D" ] && { echo "GATE FAIL: ab/$n exists"; fails=$((fails + 1)); return; }
        mkdir -p "$D"; watch_start "$D"
        echo "arm $n start $(date +%H:%M:%S)"
        env CFG="$AB/mix-cfg-$t.json" MODEL=${NAME[$t]} PROMPTS="$pr" "$H/agab2.sh" "$n" "EXE=$E" "CFG.host=127.0.0.1" \
            "STRATA_PIPELINE_DEBUG=1" "STRATA_PIPELINE_TRACE=pipeline.trace" > "$D/harness.out" 2>&1
        rc=$?; watch_stop "$D"
        echo "HARNESS_STATUS $n $rc"
        if [ "$t" != live ] && ! resident "$D"; then
            if [ "$k/$p" = agent/1 ]; then
                echo "$n not 100% resident" > "$H/ab/mx_$t.skipped"
                echo "NOTE: $t did not load 100% resident ($n): its other speed arms are skipped, its quality arm runs"
            fi
            return
        fi
        [ "$rc" -ne 0 ] && fails=$((fails + 1))
    }
    for k in agent edit; do for t in $SPEED; do arm "$t" "$k" 1; done; done
    if [ "$PASSES" -ge 2 ]; then
        for k in edit agent; do for t in $(echo $SPEED | tr ' ' '\n' | tac); do arm "$t" "$k" 2; done; done
    fi
    longarm() {   # target
        local t=$1 n=mx_$1_long rc D
        D=$H/ab/$n
        if [ -e "$H/ab/mx_$t.skipped" ]; then echo "arm $n skipped"; return; fi
        [ -e "$D" ] && { echo "GATE FAIL: ab/$n exists"; fails=$((fails + 1)); return; }
        mkdir -p "$D"; watch_start "$D"
        echo "arm $n start $(date +%H:%M:%S)"
        env CFG="$AB/mix-cfg-$t.json" MODEL=${NAME[$t]} PROMPT="$H/long-prompt.json" RUNS=2 MAXTOK=32 \
            "$H/pab2.sh" "$n" "EXE=$E" "CFG.host=127.0.0.1" > "$D/harness.out" 2>&1
        rc=$?; watch_stop "$D"
        echo "HARNESS_STATUS $n $rc"   # pab2 ends waiting for the server it stopped: 143 is its normal end
        if [ "$rc" -ne 0 ] && [ "$rc" -ne 143 ]; then fails=$((fails + 1)); fi
    }
    for t in $SPEED mixp; do longarm "$t"; done
    qarm() {   # target [groups]
        local t=$1 n=mq_$1 only=${2:-} cfgt=$1 rc
        [ "$t" = live_ctl ] && cfgt=live
        echo "arm $n start $(date +%H:%M:%S) ${only:+(only $only)}"
        python3 -I "$QF" run --name "$n" --cfg "$AB/mix-cfg-$cfgt.json" --model "${NAME[$cfgt]}" --exe "$E" \
            --requests "$RQ" ${only:+--only "$only"} > "$H/ab/.mq-$n.out" 2>&1
        rc=$?; mkdir -p "$H/ab/$n"; mv "$H/ab/.mq-$n.out" "$H/ab/$n/harness.out"
        tail -1 "$H/ab/$n/harness.out"
        echo "HARNESS_STATUS $n $rc"
        [ "$rc" -ne 0 ] && fails=$((fails + 1))
    }
    for t in $QUAL; do qarm "$t" "${MIX_QONLY:-}"; done
    # ud4: Window XXS's read when nothing it depends on changed (same binary, same live config, same forced texts)
    reuse=0
    if [ "${MIX_UD4:-auto}" = auto ] && [ -z "${MIX_QONLY:-}" ] && [ -e "$XXS_UD4" ] \
        && [ "$(sha256sum < "$E" | cut -c1-64)" = "$XXS_EXE_SHA" ] && [ "$(sha256sum < "$LIVE" | cut -c1-64)" = "$XXS_CFG_SHA" ] \
        && [ "$(sha256sum < "$XXS_UD4" | cut -c1-64)" = "$XXS_UD4_SHA" ]; then
        mkdir -p "$H/ab/mq_ud4"
        cp "$XXS_UD4" "$H/ab/mq_ud4/logpos.tsv"
        cp "$H/ab/xq_ud4/engine.log" "$H/ab/xq_ud4/harness.out" "$H/ab/mq_ud4/" 2>/dev/null
        echo "reused from Window XXS's xq_ud4 (binary ${XXS_EXE_SHA:0:8}, live config ${XXS_CFG_SHA:0:8}, requests ${RQ_SHA:0:8}: all unchanged)" > "$H/ab/mq_ud4/REUSED"
        echo "arm mq_ud4: $(cat "$H/ab/mq_ud4/REUSED")"
        reuse=1
    fi
    [ "$reuse" = 0 ] && qarm ud4 "${MIX_QONLY:-}"
    qarm live_ctl agent,text
    sha256sum -c --quiet "$AB/mix-inputs.sha256" || { echo "GATE FAIL: binary, configs, requests or packs changed during the window"; fails=$((fails + 1)); }
    python3 -I "$RD" "$H/ab" "$fails" --requests "$RQ" --kfd-episodes "$K/kfd_episodes.py" --trace "$TP"
) > "$OUT" 2>&1
echo "WINDOWMIX DONE $(date -Is)"
