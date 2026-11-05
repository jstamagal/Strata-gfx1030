#!/bin/bash
# TC2 builder: default waits for expect name twocard. --compile-only builds without GPU tests or slot markers.
set -euo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
W=/home/ronald_rump/inbox/agents/claude/strata-q38-twocard
B=$W/build-hip
MODE=${1:-slot}
[ "$MODE" = slot ] || [ "$MODE" = --compile-only ] || { echo 'usage: twocard-in-slot.sh [--compile-only]'; exit 2; }
L=$H/staging/twocard2-build.log
[ "$MODE" = --compile-only ] && L=$H/staging/twocard2-compile.log
export TMPDIR=$W/scratch CCACHE_TEMPDIR=$W/scratch
export PATH=${PATH//\/home\/ronald_rump\/.venv\/bin:/}
if [ "$MODE" = slot ]; then
    until [ -f "$H/buildslot.open" ] && grep -qx twocard "$H/buildslot.expect" 2>/dev/null; do sleep 20; done
fi
exec > "$L" 2>&1
rc=0
trap 'rc=$?; if [ "$MODE" = slot ]; then touch "$H/buildslot.done.twocard" || rc=$?; fi; echo "build exit $rc"; exit "$rc"' EXIT
mkdir -p "$TMPDIR"
echo "twocard build start $(date -Is) $(git -C "$W" rev-parse HEAD)"
git -C "$W" merge-base --is-ancestor fade0a846 HEAD || { echo 'GATE FAIL: wrong base'; exit 91; }
drift=$(git -C "$W" log --oneline "HEAD..$(git -C "$R" rev-parse main)" -- src include CMakeLists.txt serve third_party | head -20)
[ -z "$drift" ] || { echo "GATE FAIL: main engine drift; merge main first: $drift"; exit 91; }
git -C "$W" diff --quiet HEAD -- src include tests CMakeLists.txt tools/hip/twocard-in-slot.sh bench/85-windowtwocard.sh bench/twocard-read.py bench/twocard-profile-read.py bench/twocard-profile-exec.sh bench/85-windowtwocard2.sh bench/twocard2-read.py || { echo 'GATE FAIL: uncommitted build inputs'; exit 92; }
sha256sum "$R/build-hip/CMakeCache.txt" "$R/build-hip/strata" > "$TMPDIR/twocard-main-before.sha256"
# Replay compiler, linker, architecture and every Strata option from the actual main cache, not remembered defaults.
python3 -I - "$R/build-hip/CMakeCache.txt" > "$TMPDIR/twocard-cmake-flags" <<'PY'
import re, sys
for line in open(sys.argv[1]):
    m = re.fullmatch(r'([^:#]+):([^=]+)=(.*)\n?', line.rstrip('\n'))
    if not m or m[2] in ('INTERNAL', 'STATIC'): continue
    k, ty, v = m.groups()
    if (k.startswith('STRATA_') or k in ('CMAKE_BUILD_TYPE', 'CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER',
        'CMAKE_HIP_COMPILER', 'CMAKE_HIP_ARCHITECTURES', 'CMAKE_HIP_COMPILER_ROCM_ROOT', 'CMAKE_PREFIX_PATH', 'GPU_TARGETS')
        or re.fullmatch(r'CMAKE_(?:(?:C|CXX|HIP|ASM)_FLAGS|(?:EXE|MODULE|SHARED|STATIC)_LINKER_FLAGS)(?:_.*)?', k)):
        print(f'-D{k}:{ty}={v}')
PY
mapfile -t flags < "$TMPDIR/twocard-cmake-flags"
nice -n 19 ionice -c3 cmake -S "$W" -B "$B" -G Ninja "${flags[@]}"
python3 -I - "$R/build-hip/CMakeCache.txt" "$B/CMakeCache.txt" <<'PY'
import re, sys
def opts(path):
    out = {}
    for line in open(path):
        m = re.fullmatch(r'([^:#]+):([^=]+)=(.*)', line.rstrip('\n'))
        if not m or m[2] in ('INTERNAL', 'STATIC'): continue
        k, _, v = m.groups()
        if (k.startswith('STRATA_') or k in ('CMAKE_BUILD_TYPE', 'CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER',
            'CMAKE_HIP_COMPILER', 'CMAKE_HIP_ARCHITECTURES', 'CMAKE_HIP_COMPILER_ROCM_ROOT', 'CMAKE_PREFIX_PATH', 'GPU_TARGETS')
            or re.fullmatch(r'CMAKE_(?:(?:C|CXX|HIP|ASM)_FLAGS|(?:EXE|MODULE|SHARED|STATIC)_LINKER_FLAGS)(?:_.*)?', k)):
            out[k] = v
    return out
a, b = map(opts, sys.argv[1:])
diff = [f'{k}: main={a.get(k)!r}, twocard={b.get(k)!r}' for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)]
if diff:
    print('GATE FAIL: compiler/options drift', *diff, sep='\n'); sys.exit(90)
print('main/twocard compiler, linker, architecture, flags and STRATA options match')
PY
nice -n 19 ionice -c3 cmake --build "$B" -j4 --target strata hip_twocard_copy hip_mtp_handoff twocard_ceiling_test twocard_group_test twocard_tail_meta_test
"$B/twocard_ceiling_test"
"$B/twocard_group_test"
"$B/twocard_tail_meta_test"
python3 -I "$W/bench/twocard2-read.py" --selftest
python3 -I "$W/bench/twocard-profile-read.py" --selftest
if [ "$MODE" = slot ]; then
    timeout 120 env HIP_VISIBLE_DEVICES=0 "$B/hip_mtp_handoff"
# Only this slot owns GPU tests. Neither this file nor the window is launched by the porting agent.
FLAGS=(STRATA_MTP_SOURCE_COPY_KERNEL STRATA_VERIFY_SOURCE_COPY_KERNEL STRATA_DRAFT_KV_COPY_KERNEL)
for mode in off mtp verify kv all; do
    args=(STRATA_TWOCARD_AUDIT=1 HIP_VISIBLE_DEVICES=0)
    for flag in "${FLAGS[@]}"; do args+=("$flag=0"); done
    case "$mode" in
        mtp) args+=("${FLAGS[0]}=1");;
        verify) args+=("${FLAGS[1]}=1");;
        kv) args+=("${FLAGS[2]}=1");;
        all) for flag in "${FLAGS[@]}"; do args+=("$flag=1"); done;;
    esac
    echo "TEST twocard copy $mode"
    timeout 300 env "${args[@]}" "$B/hip_twocard_copy" --bench
    echo "TEST_STATUS $mode 0"
done
else
    echo 'GPU TESTS NOT RUN: compile-only; hip_mtp_handoff runs at the start of the TC2 GPU window'
fi
sha256sum -c --quiet "$TMPDIR/twocard-main-before.sha256"
sha256sum "$B/strata" "$B/hip_twocard_copy" "$B/hip_mtp_handoff" "$B/twocard_ceiling_test" "$B/twocard_group_test" "$B/twocard_tail_meta_test" > "$H/staging/twocard2-build.sha256"
git -C "$W" rev-parse HEAD > "$H/staging/twocard2-build.commit"
echo "twocard build end $(date -Is)"
