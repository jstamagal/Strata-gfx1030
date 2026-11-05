#!/bin/bash
# Proposed window PRPORT. Coordinator-only: after successful prport build slot, not self-starting.
# m=main, o=branch flags off, g=3226, n=25362, r=26812, a=all. Agent+edit24, two mirrored passes.
set -uo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
W=/home/ronald_rump/inbox/agents/claude/strata-q38-prport
E=$R/build-hip/strata
B=$W/build-hip
T=$B/strata
AGENT=/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json
EDIT24=/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json
TP=$H/staging/trace_t1.py
RD=$W/tools/hip/prport_read.py
export TMPDIR=$W/scratch
cd "$H" || exit 1
echo "window PRPORT start $(date -Is)"
read -r -a ARMS <<< "${PRPORT_ARMS:-m o g n r a}"
declare -A EXE=([m]="$E" [o]="$T" [g]="$T" [n]="$T" [r]="$T" [a]="$T")
declare -A G=([m]=0 [o]=0 [g]=1 [n]=0 [r]=0 [a]=1)
declare -A N=([m]=0 [o]=0 [g]=0 [n]=1 [r]=0 [a]=1)
declare -A A=([m]=0 [o]=0 [g]=0 [n]=0 [r]=1 [a]=1)
(
    trap 'rc=$?; if [ "$rc" -ne 0 ]; then echo "GATE FAIL: window aborted (exit $rc)"; echo "WINDOWPRPORT CHECK FAILED"; fi' EXIT
    for v in "${ARMS[@]}"; do [ -n "${EXE[$v]:-}" ] || { echo "GATE FAIL: unknown arm $v"; exit 1; }; done
    [[ " ${ARMS[*]} " == *' m '* && " ${ARMS[*]} " == *' o '* ]] || { echo 'GATE FAIL: main and off are required'; exit 1; }
    for f in "$E" "$T" "$B/hip_prport" "$AGENT" "$EDIT24" "$TP" "$RD" "$H/agab2.sh" \
        "$H/staging/prport-build.log" "$H/staging/prport-build.commit" "$H/staging/prport-build.sha256"; do
        [ -e "$f" ] || { echo "GATE FAIL: missing $f"; exit 1; }
    done
    [ "$(tail -1 "$H/staging/prport-build.log")" = 'build exit 0' ] || { echo 'GATE FAIL: prport build/tests did not succeed'; exit 1; }
    for dev in 0 1; do
        grep -qx "TEST_STATUS hip_prport_card$dev 0" "$H/staging/prport-build.log" || exit 1
        for phase in parity bench; do for port in gdn head argmax; do
            grep -qx "TEST_STATUS hip_prport_card${dev}_${phase}_${port} 0" "$H/staging/prport-build.log" || { echo "GATE FAIL: $phase $port card $dev did not pass"; exit 1; }
        done; done
    done
    grep -q '^ISA PASSED:' "$H/staging/prport-build.log" || { echo 'GATE FAIL: no ISA proof'; exit 1; }
    sha256sum -c --quiet "$H/staging/prport-build.sha256" || exit 1
    [ "$(cat "$H/staging/prport-build.commit")" = "$(git -C "$W" rev-parse HEAD)" ] || { echo 'GATE FAIL: stale branch binaries'; exit 1; }
    [ -z "$(git -C "$W" status --porcelain --untracked-files=no)" ] || { echo 'GATE FAIL: tracked branch edits'; exit 1; }
    drift=$(git -C "$W" log --oneline "HEAD..$(git -C "$R" rev-parse main)" -- src include CMakeLists.txt serve | head -5)
    [ -z "$drift" ] || { echo "GATE FAIL: engine drift from main: $drift"; exit 1; }
    python3 -I "$W/tools/hip/prport_cache.py" check "$R/build-hip/CMakeCache.txt" "$B/CMakeCache.txt" || exit 1
    CFG=$H/ab/prport-live-cfg.json
    [ ! -e "$CFG" ] || { echo 'GATE FAIL: this window already has a config snapshot'; exit 1; }
    mkdir -p "$H/ab" "$TMPDIR"
    cp "$R/strata-sc117-IQ3_S-qwen-abliterated.json" "$CFG"
    sha256sum "$E" "$T" "$B/hip_prport" "$CFG" | tee "$H/ab/prport-inputs.sha256"
    echo "branch $(git -C "$W" rev-parse HEAD) main $(git -C "$R" rev-parse main) arms ${ARMS[*]}"
    fails=0
    arm() {
        local v=$1 k=$2 p=$3 name=prp_$1_$2_$3 pr=$AGENT rc
        [ "$k" = edit ] && pr=$EDIT24
        [ ! -e "$H/ab/$name" ] || { echo "GATE FAIL: $name exists"; fails=$((fails+1)); return; }
        echo "arm $name start $(date -Is) G=${G[$v]} N=${N[$v]} A=${A[$v]}"
        env CFG="$CFG" MODEL=qwen3.8-abl-iq3_s PROMPTS="$pr" "$H/agab2.sh" "$name" "EXE=${EXE[$v]}" "CFG.host=127.0.0.1" \
            STRATA_PIPELINE_DEBUG=1 STRATA_PIPELINE_TRACE=pipeline.trace \
            "STRATA_GDN_PR3226=${G[$v]}" "STRATA_HEAD_NT25362=${N[$v]}" "STRATA_ARGMAX_PR26812=${A[$v]}" \
            > "$H/ab/.prp-$name.out" 2>&1
        rc=$?; mkdir -p "$H/ab/$name"; mv "$H/ab/.prp-$name.out" "$H/ab/$name/harness.out"
        echo "HARNESS_STATUS $name $rc"; [ "$rc" -eq 0 ] || fails=$((fails+1))
    }
    REV=(); for ((j=${#ARMS[@]}-1;j>=0;--j)); do REV+=("${ARMS[j]}"); done
    for k in agent edit; do for v in "${ARMS[@]}"; do arm "$v" "$k" 1; done; done
    for k in edit agent; do for v in "${REV[@]}"; do arm "$v" "$k" 2; done; done
    sha256sum -c --quiet "$H/ab/prport-inputs.sha256" || fails=$((fails+1))
    python3 -I "$RD" "$H/ab" "$TP" "$fails" "$(IFS=,; echo "${ARMS[*]}")" "$AGENT" "$EDIT24"
    status=$?; trap - EXIT; exit "$status"
) > "$H/windowprport.out" 2>&1
status=$?
echo "WINDOWPRPORT DONE exit $status"
exit "$status"
