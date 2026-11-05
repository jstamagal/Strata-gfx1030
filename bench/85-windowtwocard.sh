#!/bin/bash
# Prepared only. Main / branch-off / each scheduling flag / all. No defaults or live config changes.
set -uo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
W=/home/ronald_rump/inbox/agents/claude/strata-q38-twocard
E=$R/build-hip/strata
T=$W/build-hip/strata
AGENT=/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json
EDIT=/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json
TP=$H/staging/trace_t1.py
RD=$W/bench/twocard-read.py
export TMPDIR=$W/scratch
cd "$H" || exit 1
echo "window TWOCARD start $(date -Is)"
(
    trap 'rc=$?; if [ "$rc" -ne 0 ]; then echo "GATE FAIL: aborted exit $rc"; echo "WINDOWTWOCARD CHECK FAILED"; fi' EXIT
    for f in "$E" "$T" "$AGENT" "$EDIT" "$TP" "$RD" "$H/agab2.sh" "$H/pab2.sh" "$H/long-prompt.json" \
             "$H/staging/twocard-build.log" "$H/staging/twocard-build.commit" "$H/staging/twocard-build.sha256" \
             "$W/bench/twocard-profile-exec.sh" "$W/bench/twocard-profile-read.py"; do
        [ -f "$f" ] || { echo "GATE FAIL: missing $f"; exit 1; }
    done
    [ "$(tail -1 "$H/staging/twocard-build.log")" = 'build exit 0' ] || { echo 'GATE FAIL: build failed'; exit 1; }
    sha256sum -c --quiet "$H/staging/twocard-build.sha256" || exit 1
    [ "$(cat "$H/staging/twocard-build.commit")" = "$(git -C "$W" rev-parse HEAD)" ] || { echo 'GATE FAIL: stale binary'; exit 1; }
    drift=$(git -C "$W" log --oneline "HEAD..$(git -C "$R" rev-parse main)" -- src include CMakeLists.txt serve third_party | head -10)
    [ -z "$drift" ] || { echo "GATE FAIL: main engine drift: $drift"; exit 1; }
    CFG=$H/ab/twocard-live-cfg.json
    [ ! -e "$CFG" ] || { echo 'GATE FAIL: stale window output'; exit 1; }
    mkdir -p "$H/ab" "$TMPDIR"
    cp "$R/strata-sc117-IQ3_S-qwen-abliterated.json" "$CFG"
    sha256sum "$E" "$T" "$CFG" "$AGENT" "$EDIT" "$H/long-prompt.json" "$RD" "$TP" "$H/agab2.sh" "$H/pab2.sh" \
        "$W/bench/85-windowtwocard.sh" "$W/bench/twocard-profile-read.py" "$W/bench/twocard-profile-exec.sh" > "$H/ab/twocard-inputs.sha256"
    python3 -I - "$CFG" <<'PY' || exit 1
import json, sys
c = json.load(open(sys.argv[1])); e = c['env']; a = c['args']
assert c['layer_split'] == '25' and a[a.index('--prefill')+1] == '4096'
assert a[a.index('--pipeline-windows')+1] == '2'
assert str(e['STRATA_HOST_IMMUNE']) == '1' and str(e['STRATA_QFUSE']) == '1'
print('Frozen live env:', json.dumps(e, sort_keys=True))
PY
    ARMS=(m o s v k c g h a)
    REV=(a h g c k v s o m)
    FLAGS=(STRATA_MTP_SOURCE_COPY_KERNEL STRATA_VERIFY_SOURCE_COPY_KERNEL STRATA_DRAFT_KV_COPY_KERNEL
           STRATA_PREFILL_MAX STRATA_PF_GROUP_SCRATCH STRATA_PF_HC_REGION)
    fails=0
    switches() {
        OPT=()
        for flag in "${FLAGS[@]}"; do OPT+=("$flag="); done
        case "$1" in
            m|o) ;;
            s) OPT+=(STRATA_MTP_SOURCE_COPY_KERNEL=1);;
            v) OPT+=(STRATA_VERIFY_SOURCE_COPY_KERNEL=1);;
            k) OPT+=(STRATA_DRAFT_KV_COPY_KERNEL=1);;
            c) OPT+=('STRATA_PREFILL_MAX=0,2048');;
            g) OPT+=(STRATA_PF_GROUP_SCRATCH=1);;
            h) OPT+=(STRATA_PF_HC_REGION=1);;
            a) OPT+=(STRATA_MTP_SOURCE_COPY_KERNEL=1 STRATA_VERIFY_SOURCE_COPY_KERNEL=1 STRATA_DRAFT_KV_COPY_KERNEL=1
                     'STRATA_PREFILL_MAX=0,2048' STRATA_PF_GROUP_SCRATCH=1 STRATA_PF_HC_REGION=1);;
        esac
    }
    arm() {
        local v=$1 kind=$2 n=tc_${1}_${2}_${3} exe=$T pr=$AGENT rc=0
        [ "$v" = m ] && exe=$E
        [ "$kind" = edit ] && pr=$EDIT
        [ ! -e "$H/ab/$n" ] || { echo "GATE FAIL: stale arm $n"; fails=$((fails+1)); return; }
        switches "$v"
        # Clear inherited switches too: KEY= removes a config override, env -u handles parent environment.
        CLEAN=(); for flag in "${FLAGS[@]}"; do CLEAN+=(-u "$flag"); done
        echo "arm $n start $(date -Is) ${OPT[*]}"
        COMMON=("$n" "EXE=$exe" CFG.host=127.0.0.1 STRATA_PIPELINE_DEBUG=1
                "STRATA_PIPELINE_TRACE=$H/ab/$n/pipeline.trace" STRATA_TWOCARD_AUDIT=1 STRATA_TWOCARD_ROCTX= "${OPT[@]}")
        if [ "$kind" = prompt ]; then
            env "${CLEAN[@]}" -u STRATA_TWOCARD_AUDIT -u STRATA_TWOCARD_ROCTX CFG="$CFG" MODEL=qwen3.8-abl-iq3_s PROMPT="$H/long-prompt.json" RUNS=2 MAXTOK=32 \
                "$H/pab2.sh" "${COMMON[@]}" STRATA_PREFILL_TIMING=1 > "$H/ab/.tc-$n.out" 2>&1 || rc=$?
        else
            env "${CLEAN[@]}" -u STRATA_TWOCARD_AUDIT -u STRATA_TWOCARD_ROCTX CFG="$CFG" MODEL=qwen3.8-abl-iq3_s PROMPTS="$pr" \
                "$H/agab2.sh" "${COMMON[@]}" > "$H/ab/.tc-$n.out" 2>&1 || rc=$?
        fi
        mkdir -p "$H/ab/$n"; mv "$H/ab/.tc-$n.out" "$H/ab/$n/harness.out"
        echo "HARNESS_STATUS $n $rc"
        # pab2 waits for its deliberately terminated server: 143 is expected there only; responses are gated below.
        if [ "$rc" -ne 0 ] && { [ "$kind" != prompt ] || [ "$rc" -ne 143 ]; }; then fails=$((fails+1)); fi
    }
    for kind in agent edit prompt; do for v in "${ARMS[@]}"; do arm "$v" "$kind" 1; done; done
    for kind in prompt edit agent; do for v in "${REV[@]}"; do arm "$v" "$kind" 2; done; done
    # Phase 2 first: correlate the last verifier's GPU completion with host F1 and the next MTP round.
    # One real case per set keeps profiler volume bounded. These runs are not pooled with unprofiled throughput.
    if [ "${TWOCARD_PROFILE:-1}" = 1 ]; then
        for kind in agent edit; do
            pr=$AGENT; [ "$kind" = edit ] && pr=$EDIT
            sub=$H/ab/twocard-profile-$kind.json
            python3 -I - "$pr" "$sub" <<'PY' || exit 1
import json, sys
p = json.load(open(sys.argv[1])); p['cases'] = p['cases'][:1]
with open(sys.argv[2], 'x') as f: json.dump(p, f)
PY
            for v in o s; do
                n=tc_profile_${v}_${kind}
                [ ! -e "$H/ab/$n" ] || { echo "GATE FAIL: stale profile $n"; exit 1; }
                switches "$v"
                CLEAN=(); for flag in "${FLAGS[@]}"; do CLEAN+=(-u "$flag"); done
                rc=0
                env "${CLEAN[@]}" CFG="$CFG" MODEL=qwen3.8-abl-iq3_s PROMPTS="$sub" \
                    TWOCARD_PROFILE_ENGINE="$T" TWOCARD_PROFILE_DIR="$H/ab/$n/profiler" \
                    "$H/agab2.sh" "$n" "EXE=$W/bench/twocard-profile-exec.sh" CFG.host=127.0.0.1 \
                    STRATA_PIPELINE_DEBUG=1 "STRATA_PIPELINE_TRACE=$H/ab/$n/pipeline.trace" STRATA_TWOCARD_AUDIT=1 \
                    STRATA_TWOCARD_ROCTX=1 "${OPT[@]}" > "$H/ab/.tc-$n.out" 2>&1 || rc=$?
                mkdir -p "$H/ab/$n"; mv "$H/ab/.tc-$n.out" "$H/ab/$n/harness.out"
                echo "PROFILE_STATUS $n $rc"
                [ "$rc" -eq 0 ] || fails=$((fails+1))
                python3 -I "$W/bench/twocard-profile-read.py" "$H/ab/$n/profiler" || fails=$((fails+1))
                python3 -I - "$H/ab/$n" "$H/ab/tc_m_${kind}_1" <<'PY' || fails=$((fails+1))
import json, sys
from pathlib import Path
d, ref = map(Path, sys.argv[1:])
files = list(d.glob('out_*.json'))
assert len(files) == 1
j = json.loads(files[0].read_text()); r = json.loads((ref / files[0].name).read_text())
assert j['choices'][0]['message']['content'] == r['choices'][0]['message']['content'], 'profile text changed'
print('PROFILE_TEXT identical:', d.name, 'profiled tok/s', j['timings']['predicted_per_second'])
PY
            done
        done
    else
        echo 'PHASE2 NOT RUN: TWOCARD_PROFILE disabled; no conclusion about GPU->host polling'
    fi
    # Capacity probes are separate from the exact same-4096 matrix. Keep all experts resident; don't silently count a step-down as a fit.
    for chunk in 6144 8192; do
        for p in 1 2; do
            n=tc_capacity_${chunk}_$p
            [ ! -e "$H/ab/$n" ] || { echo "GATE FAIL: stale $n"; exit 1; }
            rc=0
            CLEAN=(); for flag in "${FLAGS[@]}"; do CLEAN+=(-u "$flag"); done
            env "${CLEAN[@]}" -u STRATA_TWOCARD_ROCTX CFG="$CFG" MODEL=qwen3.8-abl-iq3_s PROMPT="$H/long-prompt.json" RUNS=2 MAXTOK=32 \
                "$H/pab2.sh" "$n" "EXE=$T" CFG.host=127.0.0.1 "ARG=--prefill $chunk" \
                STRATA_MTP_SOURCE_COPY_KERNEL= STRATA_VERIFY_SOURCE_COPY_KERNEL= STRATA_DRAFT_KV_COPY_KERNEL= \
                STRATA_PREFILL_MAX= STRATA_PF_GROUP_SCRATCH=1 STRATA_PF_HC_REGION=1 \
                STRATA_TWOCARD_AUDIT=1 STRATA_PREFILL_TIMING=1 > "$H/ab/.tc-$n.out" 2>&1 || rc=$?
            mkdir -p "$H/ab/$n"; mv "$H/ab/.tc-$n.out" "$H/ab/$n/harness.out"
            echo "CAPACITY_STATUS $n $rc"
        done
    done
    sha256sum -c --quiet "$H/ab/twocard-inputs.sha256" || fails=$((fails+1))
    python3 -I "$RD" "$H/ab" "$TP" "$fails" "$CFG"
    rc=$?
    trap - EXIT
    exit "$rc"
) > "$H/windowtwocard.out" 2>&1
rc=$?
echo "WINDOWTWOCARD DONE exit $rc"
exit "$rc"
