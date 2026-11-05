#!/bin/bash
# TC2: five fresh engine loads per set/pass. Two mirrored passes; every text must match main, including group prompt reads.
# Healthy TC1 medians: agent 96 s, edit 151 s, prompt 64.5 s -> ~52 min matrix + tests/profiles/fault probe (~65-70 min total).
set -uo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
W=/home/ronald_rump/inbox/agents/claude/strata-q38-twocard
B=$W/build-hip
E=$R/build-hip/strata
T=$B/strata
AGENT=/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json
EDIT=/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json
TP=$H/staging/trace_t1.py
export TMPDIR=$W/scratch
cd "$H" || exit 1
echo "window TWOCARD2 start $(date -Is)"
(
    trap 'rc=$?; if [ "$rc" -ne 0 ]; then echo "GATE FAIL: TC2 aborted exit $rc"; echo "WINDOWTWOCARD2 CHECK FAILED"; fi' EXIT
    for f in "$E" "$T" "$AGENT" "$EDIT" "$TP" "$W/bench/twocard2-read.py" "$H/agab2.sh" "$H/pab2.sh" "$H/long-prompt.json" \
             "$H/staging/twocard2-build.commit" "$H/staging/twocard2-build.sha256" "$B/hip_mtp_handoff"; do
        [ -f "$f" ] || { echo "GATE FAIL: missing $f"; exit 1; }
    done
    [ "$(cat "$H/staging/twocard2-build.commit")" = "$(git -C "$W" rev-parse HEAD)" ] || { echo 'GATE FAIL: stale TC2 build'; exit 1; }
    sha256sum -c --quiet "$H/staging/twocard2-build.sha256" || exit 1
    drift=$(git -C "$W" log --oneline "HEAD..$(git -C "$R" rev-parse main)" -- src include CMakeLists.txt serve third_party | head -10)
    [ -z "$drift" ] || { echo "GATE FAIL: main engine drift: $drift"; exit 1; }
    CFG=$H/ab/twocard2-live-cfg.json
    [ ! -e "$CFG" ] || { echo 'GATE FAIL: stale TC2 config/results'; exit 1; }
    mkdir -p "$H/ab" "$TMPDIR"
    cp "$R/strata-sc117-IQ3_S-qwen-abliterated.json" "$CFG"
    sha256sum "$E" "$T" "$CFG" "$AGENT" "$EDIT" "$H/long-prompt.json" "$TP" "$H/agab2.sh" "$H/pab2.sh" \
        "$W/bench/85-windowtwocard2.sh" "$W/bench/twocard2-read.py" "$W/bench/twocard-profile-read.py" \
        "$W/bench/twocard-profile-exec.sh" > "$H/ab/twocard2-inputs.sha256"
    python3 -I - "$CFG" <<'PY' || exit 1
import json,sys
c=json.load(open(sys.argv[1])); a=c['args']; e=c['env']
assert c['layer_split']=='25' and a[a.index('--prefill')+1]=='4096'
assert a[a.index('--pipeline-windows')+1]=='2'
assert str(e['STRATA_HOST_IMMUNE'])=='1' and str(e['STRATA_QFUSE'])=='1'
print('Frozen TC2 env:',json.dumps(e,sort_keys=True))
PY
    # CPU tests and all failure-path GPU tests run HERE, in the coordinator's GPU window, never during compile-only.
    fails=0
    for test in twocard_group_test twocard_tail_meta_test twocard_ceiling_test; do
        "$B/$test" || fails=$((fails+1))
    done
    timeout 120 env HIP_VISIBLE_DEVICES=0 "$B/hip_mtp_handoff" > "$H/ab/tc2-handoff-tests.out" 2>&1
    rc=$?; cat "$H/ab/tc2-handoff-tests.out"; echo "HANDOFF_TEST_STATUS $rc"
    [ "$rc" -eq 0 ] || exit 1
    ARMS=(m o g d b); REV=(b d g o m)
    FLAGS=(STRATA_MTP_SOURCE_COPY_KERNEL STRATA_VERIFY_SOURCE_COPY_KERNEL STRATA_DRAFT_KV_COPY_KERNEL
           STRATA_PREFILL_MAX STRATA_PF_GROUP_SCRATCH STRATA_PF_HC_REGION STRATA_PL_DEVICE_CHAIN STRATA_PF_GROUP_CHECK
           STRATA_TEST_MTP_HANDOFF_DROP STRATA_PL_DEVICE_CHAIN_TIMEOUT_MS STRATA_TWOCARD_ROCTX)
    options() {
        OPT=(); CLEAN=()
        for flag in "${FLAGS[@]}"; do OPT+=("$flag="); CLEAN+=(-u "$flag"); done
        OPT+=(STRATA_PF_GROUP_CHECK=1)
        case "$1" in
            m|o) ;;
            g) OPT+=(STRATA_PF_GROUP_SCRATCH=1);;
            d) OPT+=(STRATA_PL_DEVICE_CHAIN=1);;
            b) OPT+=(STRATA_PF_GROUP_SCRATCH=1 STRATA_PL_DEVICE_CHAIN=1);;
        esac
    }
    arm() {
        local v=$1 kind=$2 n=tc2_${1}_${2}_${3} exe=$T pr=$AGENT rc=0
        [ "$v" = m ] && exe=$E
        [ "$kind" = edit ] && pr=$EDIT
        [ ! -e "$H/ab/$n" ] || { echo "GATE FAIL: stale arm $n"; exit 1; }
        options "$v"
        echo "arm $n start $(date -Is) ${OPT[*]}"
        COMMON=("$n" "EXE=$exe" CFG.host=127.0.0.1 STRATA_PIPELINE_DEBUG=1
                "STRATA_PIPELINE_TRACE=$H/ab/$n/pipeline.trace" STRATA_TWOCARD_AUDIT=1 "${OPT[@]}")
        if [ "$kind" = prompt ]; then
            env "${CLEAN[@]}" CFG="$CFG" MODEL=qwen3.8-abl-iq3_s PROMPT="$H/long-prompt.json" RUNS=2 MAXTOK=32 \
                "$H/pab2.sh" "${COMMON[@]}" STRATA_PREFILL_TIMING=1 > "$H/ab/.tc2-$n.out" 2>&1 || rc=$?
        else
            env "${CLEAN[@]}" CFG="$CFG" MODEL=qwen3.8-abl-iq3_s PROMPTS="$pr" \
                "$H/agab2.sh" "${COMMON[@]}" > "$H/ab/.tc2-$n.out" 2>&1 || rc=$?
        fi
        mkdir -p "$H/ab/$n"; mv "$H/ab/.tc2-$n.out" "$H/ab/$n/harness.out"
        echo "HARNESS_STATUS $n $rc"
        if [ "$rc" -ne 0 ] && { [ "$kind" != prompt ] || [ "$rc" -ne 143 ]; }; then fails=$((fails+1)); fi
    }
    # Expected-error probe, separate from every identity/performance arm: a lost verify-tail publication must return ERR, not wedge.
    if [ "${TC2_ENGINE_FAULT_PROBE:-1}" = 1 ]; then
        n=tc2_fault_verify
        [ ! -e "$H/ab/$n" ] || { echo 'GATE FAIL: stale TC2 fault probe'; exit 1; }
        sub=$H/ab/twocard2-fault-agent.json
        python3 -I - "$AGENT" "$sub" <<'PY' || exit 1
import json,sys
p=json.load(open(sys.argv[1])); p['cases']=p['cases'][:1]
with open(sys.argv[2],'x') as f: json.dump(p,f)
PY
        options d; rc=0
        start=$SECONDS
        timeout 300 env "${CLEAN[@]}" CFG="$CFG" MODEL=qwen3.8-abl-iq3_s PROMPTS="$sub" \
            "$H/agab2.sh" "$n" "EXE=$T" CFG.host=127.0.0.1 "${OPT[@]}" \
            STRATA_TEST_MTP_HANDOFF_DROP=1 STRATA_PL_DEVICE_CHAIN_TIMEOUT_MS=20 > "$H/ab/.tc2-$n.out" 2>&1 || rc=$?
        elapsed=$((SECONDS-start)); mkdir -p "$H/ab/$n"; mv "$H/ab/.tc2-$n.out" "$H/ab/$n/harness.out"
        echo "FAULT_PROBE_STATUS $n rc=$rc elapsed_s=$elapsed (expected typed timeout error, never a normal throughput sample)"
        python3 -I - "$H/ab/$n" "$rc" "$elapsed" <<'PY' || fails=$((fails+1))
import json,re,sys
from pathlib import Path
d=Path(sys.argv[1]); rc,elapsed=map(int,sys.argv[2:]); assert rc not in (124,137) and elapsed<300,'engine failure probe hung'
log=(d/'engine.log').read_text(errors='replace')
assert re.search(r'device-tail join failed[^\n]*code=[13]\b',log),'missing typed device-tail timeout'
outputs=list(d.glob('out_*.json')); assert len(outputs)==1,'missing error response'
j=json.loads(outputs[0].read_text()); assert j.get('error') and not j.get('choices'),'failure was reported as successful output'
print('FAULT_PROBE PASSED: bounded typed error; no successful output returned')
PY
    fi
    for kind in agent edit prompt; do for v in "${ARMS[@]}"; do arm "$v" "$kind" 1; done; done
    for kind in prompt edit agent; do for v in "${REV[@]}"; do arm "$v" "$kind" 2; done; done
    if [ "${TWOCARD_PROFILE:-1}" = 1 ]; then
        for kind in agent edit; do
            pr=$AGENT; [ "$kind" = edit ] && pr=$EDIT
            sub=$H/ab/twocard2-profile-$kind.json
            python3 -I - "$pr" "$sub" <<'PY' || exit 1
import json,sys
p=json.load(open(sys.argv[1])); p['cases']=p['cases'][:1]
with open(sys.argv[2],'x') as f: json.dump(p,f)
PY
            for v in o d; do
                n=tc2_profile_${v}_${kind}; options "$v"; rc=0
                [ ! -e "$H/ab/$n" ] || { echo "GATE FAIL: stale profile $n"; exit 1; }
                env "${CLEAN[@]}" CFG="$CFG" MODEL=qwen3.8-abl-iq3_s PROMPTS="$sub" TWOCARD_PROFILE_ENGINE="$T" \
                    TWOCARD_PROFILE_DIR="$H/ab/$n/profiler" "$H/agab2.sh" "$n" "EXE=$W/bench/twocard-profile-exec.sh" \
                    CFG.host=127.0.0.1 STRATA_PIPELINE_DEBUG=1 "STRATA_PIPELINE_TRACE=$H/ab/$n/pipeline.trace" \
                    STRATA_TWOCARD_AUDIT=1 "${OPT[@]}" STRATA_TWOCARD_ROCTX=1 > "$H/ab/.tc2-$n.out" 2>&1 || rc=$?
                mkdir -p "$H/ab/$n"; mv "$H/ab/.tc2-$n.out" "$H/ab/$n/harness.out"
                echo "PROFILE_STATUS $n $rc"; [ "$rc" -eq 0 ] || fails=$((fails+1))
                python3 -I "$W/bench/twocard-profile-read.py" "$H/ab/$n/profiler" || fails=$((fails+1))
                python3 -I - "$H/ab/$n" "$H/ab/tc2_m_${kind}_1" <<'PY' || fails=$((fails+1))
import json,sys
from pathlib import Path
d,ref=map(Path,sys.argv[1:]); fs=list(d.glob('out_*.json')); assert len(fs)==1
j=json.loads(fs[0].read_text()); r=json.loads((ref/fs[0].name).read_text())
assert j['choices'][0]['message']['content']==r['choices'][0]['message']['content'],'profile text mismatch'
print('PROFILE_TEXT identical',d.name)
PY
            done
        done
    fi
    sha256sum -c --quiet "$H/ab/twocard2-inputs.sha256" || fails=$((fails+1))
    python3 -I "$W/bench/twocard2-read.py" "$H/ab" "$TP" "$fails" "$CFG"
    rc=$?; trap - EXIT; exit "$rc"
) > "$H/windowtwocard2.out" 2>&1
rc=$?
echo "WINDOWTWOCARD2 DONE exit $rc"
exit "$rc"
