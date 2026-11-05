#!/bin/bash
# Expect name: prport. Prepared only: the coordinator launches this and queues the slot.
set -euo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
W=/home/ronald_rump/inbox/agents/claude/strata-q38-prport
B=$W/build-hip
L=$H/staging/prport-build.log
export TMPDIR=$W/scratch CCACHE_TEMPDIR=$W/scratch
export PATH=${PATH//\/home\/ronald_rump\/.venv\/bin:/}
# This builder owns these outputs. Retire them before waiting, so a failed/repeated slot cannot reuse
# an earlier success manifest or done marker. Never require the coordinator to pre-clean them.
TRASH=/home/ronald_rump/inbox/agents/claude/trash/2026-11-05
run_id=$(date +%Y%m%dT%H%M%S.%N)-$$
archive_owned() {
    if [ -e "$1" ]; then
        mkdir -p "$TRASH"
        mv -- "$1" "$TRASH/prport-$run_id-$(date +%s%N)-$(basename -- "$1")"
    fi
}
for old in "$L" "$H/staging/prport-build.commit" "$H/staging/prport-build.sha256" "$H/buildslot.done.prport"; do
    archive_owned "$old"
done
until [ -f "$H/buildslot.open" ] && grep -qx prport "$H/buildslot.expect" 2>/dev/null; do sleep 20; done
exec > "$L" 2>&1
trap 'rc=$?; touch "$H/buildslot.done.prport" || rc=$?; echo "build exit $rc"; exit "$rc"' EXIT
mkdir -p "$TMPDIR"
build_commit=$(git -C "$W" rev-parse HEAD)
echo "prport build start $(date -Is) $build_commit"
# Fail rather than compare different engine revisions. Main is read-only to this builder.
drift=$(git -C "$W" log --oneline "HEAD..$(git -C "$R" rev-parse main)" -- src include CMakeLists.txt serve | head -20)
if ! git -C "$W" merge-base --is-ancestor a14e57959 HEAD || [ -n "$drift" ]; then
    echo 'GATE FAIL: branch lacks main engine commits (refresh before running)'
    echo "${drift:-a14e57959 (STRATA_HOST_IMMUNE merge)}"
    exit 91
fi
[ -z "$(git -C "$W" status --porcelain --untracked-files=no)" ] || { echo 'GATE FAIL: tracked worktree changes'; exit 92; }
echo "main $(git -C "$R" rev-parse --short main): no engine commits missing"
python3 -I "$W/tools/hip/prport_cache.py" flags "$R/build-hip/CMakeCache.txt" > "$TMPDIR/prport-cmake-flags"
mapfile -t cache_flags < "$TMPDIR/prport-cmake-flags"
nice -n 19 ionice -c3 cmake -S "$W" -B "$B" -G Ninja "${cache_flags[@]}"
echo 'configure exit 0'
python3 -I "$W/tools/hip/prport_cache.py" check "$R/build-hip/CMakeCache.txt" "$B/CMakeCache.txt"
nice -n 19 ionice -c3 cmake --build "$B" -j4 --target strata hip_prport
python3 -I "$W/tools/hip/prport_isa.py" "$W" "$B"
# Only this slot executes GPU code. Every port gets its own process: a parity failure or sticky device
# error cannot prevent the other ports from running. Run all parity first, then bench+parity (including
# the post-benchmark state checks that caught the original batched-commit failure). Never hide a failed arm.
# BEGIN PRPORT SUITE
failures=0
for dev in 0 1; do
    card_failures=0
    for phase in parity bench; do
        opts=(); [ "$phase" = bench ] && opts+=(--bench)
        for port in gdn head argmax; do
            [ -f "$H/buildslot.open" ] && grep -qx prport "$H/buildslot.expect" || { echo 'GATE FAIL: slot closed before GPU tests'; exit 94; }
            echo "== PRPORT $phase $port card $dev $(date -Is)"
            if HIP_VISIBLE_DEVICES=$dev timeout 1200 "$B/hip_prport" --port "$port" "${opts[@]}"; then rc=0; else rc=$?; fi
            echo "TEST_STATUS hip_prport_card${dev}_${phase}_${port} $rc"
            if [ "$rc" -ne 0 ]; then failures=$((failures+1)); card_failures=$((card_failures+1)); fi
        done
    done
    if [ "$card_failures" -eq 0 ]; then rc=0; else rc=1; fi
    echo "TEST_STATUS hip_prport_card$dev $rc"
done
echo "PRPORT_SLOT_RESULT failed_runs=$failures"
[ "$failures" -eq 0 ] || exit 1
# END PRPORT SUITE
[ "$build_commit" = "$(git -C "$W" rev-parse HEAD)" ] || { echo 'GATE FAIL: source revision changed during build/tests'; exit 95; }
sha256sum "$B/strata" "$B/hip_prport" > "$TMPDIR/prport-build.sha256.$$"
printf '%s\n' "$build_commit" > "$TMPDIR/prport-build.commit.$$"
mv -- "$TMPDIR/prport-build.sha256.$$" "$H/staging/prport-build.sha256"
mv -- "$TMPDIR/prport-build.commit.$$" "$H/staging/prport-build.commit"
cat "$H/staging/prport-build.sha256"
echo "prport build end $(date -Is)"
