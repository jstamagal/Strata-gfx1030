#!/bin/bash
# Expect name: convcache. Prepared only: coordinator owns the build slot and GPU queue.
# Replays main's compiler/architecture/flags/STRATA options into this worktree only.
set -euo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
W=/home/ronald_rump/inbox/agents/claude/strata-q38-convcache
B=$W/build-hip
L=$H/staging/convcache-build.log
export TMPDIR=$W/scratch
export CCACHE_TEMPDIR=$TMPDIR
export PATH=${PATH//\/home\/ronald_rump\/.venv\/bin:/}
until [ -f "$H/buildslot.open" ] && grep -qx convcache "$H/buildslot.expect" 2>/dev/null; do sleep 20; done
exec > "$L" 2>&1
trap 'rc=$?; touch "$H/buildslot.done.convcache" || rc=$?; echo "build exit $rc"; exit "$rc"' EXIT
mkdir -p "$TMPDIR"
echo "convcache build start $(date -Is) $(git -C "$W" rev-parse HEAD)"
[ "$(git -C "$W" branch --show-current)" = basalt38/conv-cache ] || { echo 'GATE FAIL: wrong branch'; exit 92; }
git -C "$W" merge-base --is-ancestor fade0a846 HEAD || { echo 'GATE FAIL: lacks requested base'; exit 92; }
drift=$(git -C "$W" log --oneline "HEAD..$(git -C "$R" rev-parse main)" -- src include CMakeLists.txt serve | head -20)
[ -z "$drift" ] || { echo 'GATE FAIL: main has engine/server commits missing from convcache'; echo "$drift"; exit 91; }
# Never configure/build main; even inactive compiler flags are carried across.
python3 -I "$W/tools/convcache_build_options.py" export "$R/build-hip/CMakeCache.txt" > "$TMPDIR/convcache-cmake-flags"
mapfile -t flags < "$TMPDIR/convcache-cmake-flags"
nice -n 19 cmake -S "$W" -B "$B" -G Ninja "${flags[@]}"
python3 -I "$W/tools/convcache_build_options.py" check "$R/build-hip/CMakeCache.txt" "$B/CMakeCache.txt"
echo 'configure exit 0'
nice -n 19 cmake --build "$B" -j4 --target strata
sha256sum "$B/strata" | tee "$H/staging/convcache-build.sha256"
git -C "$W" rev-parse HEAD > "$H/staging/convcache-build.commit"
echo "convcache build end $(date -Is)"
