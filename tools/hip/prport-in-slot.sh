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
nice -n 19 cmake -S "$W" -B "$B" -G Ninja "${cache_flags[@]}"
echo 'configure exit 0'
python3 -I "$W/tools/hip/prport_cache.py" check "$R/build-hip/CMakeCache.txt" "$B/CMakeCache.txt"
nice -n 19 cmake --build "$B" -j8 --target strata hip_prport
python3 -I "$W/tools/hip/prport_isa.py" "$W" "$B"
# Only this slot executes GPU code. Repeat on each V620 sequentially, no engine or other GPU job started here.
for dev in 0 1; do
    [ -f "$H/buildslot.open" ] && grep -qx prport "$H/buildslot.expect" || { echo 'GATE FAIL: slot closed before GPU tests'; exit 94; }
    echo "== PRPORT parity + microbench card $dev $(date -Is)"
    HIP_VISIBLE_DEVICES=$dev timeout 1200 "$B/hip_prport" --bench
    echo "TEST_STATUS hip_prport_card$dev 0"
done
sha256sum "$B/strata" "$B/hip_prport" | tee "$H/staging/prport-build.sha256"
[ "$build_commit" = "$(git -C "$W" rev-parse HEAD)" ] || { echo 'GATE FAIL: source revision changed during build/tests'; exit 95; }
printf '%s\n' "$build_commit" > "$H/staging/prport-build.commit"
echo "prport build end $(date -Is)"
