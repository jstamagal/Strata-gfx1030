#!/bin/bash
# Expect hcpad. --compile-only configures/builds on CPUs immediately; no slot wait and no GPU calls.
# Slot mode also checks real uploads and fused parity, then sweeps cold fused reads on both cards.
set -euo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
W=/home/ronald_rump/inbox/agents/claude/strata-q38-hcpad
B=$W/build-hip
L=$H/staging/hcpad-build.log
PACK=/home/ronald_rump/Strata-data/packs/sc117-abl-iq3_s
compile_only=0
case ${1:-} in --compile-only) compile_only=1;; '') ;; *) echo 'usage: hcpad-in-slot.sh [--compile-only]' >&2; exit 2;; esac
export TMPDIR=$W/scratch CCACHE_TEMPDIR=$W/scratch
export PATH=${PATH//\/home\/ronald_rump\/.venv\/bin:/}
mkdir -p "$TMPDIR"
if [ "$compile_only" -eq 0 ]; then
    until [ -f "$H/buildslot.open" ] && grep -qx hcpad "$H/buildslot.expect" 2>/dev/null; do sleep 20; done
fi
# A retry owns its outputs: archive the previous attempt, including the completion marker, before publishing new ones.
archive=$TMPDIR/hcpad-build-runs/$(date +%Y%m%dT%H%M%S)-$$
mkdir -p "$archive"
shopt -s nullglob
old_outputs=("$L" "$H/staging/hcpad-build.sha256" "$H/staging/hcpad-build.commit" "$H/staging/hcpad-best.json"
             "$H/staging/hcpad-slot.ok" "$H/buildslot.done.hcpad" "$H/staging"/hcpad-bench-*.out)
for old in "${old_outputs[@]}"; do [ ! -e "$old" ] || mv "$old" "$archive/"; done
shopt -u nullglob
exec > "$L" 2>&1
finish() {
    local rc=$?
    trap - EXIT
    if [ "$compile_only" -eq 0 ]; then touch "$H/buildslot.done.hcpad" || rc=$?; fi
    echo "build exit $rc"
    exit "$rc"
}
trap finish EXIT
echo "hcpad build start $(date -Is) $(git -C "$W" rev-parse HEAD) compile_only=$compile_only"
drift=$(git -C "$W" log --oneline "HEAD..$(git -C "$R" rev-parse main)" -- src include CMakeLists.txt serve | head -20)
if ! git -C "$W" merge-base --is-ancestor a14e57959 HEAD || [ -n "$drift" ]; then
    echo "GATE FAIL: branch lacks main engine changes: ${drift:-a14e57959}"; exit 91
fi
git -C "$W" merge-base --is-ancestor 806ecab63 HEAD || { echo 'GATE FAIL: missing HC int8 v2'; exit 92; }
# Replay all engine options, compiler/architecture choices, and cached flags, with their original types.
python3 -I - "$R/build-hip/CMakeCache.txt" > "$TMPDIR/hcpad-cmake-flags" <<'PY'
import re, sys
for line in open(sys.argv[1]):
    m = re.match(r'([^:#]+):([^=]+)=(.*)$', line.rstrip('\n'))
    if not m or m[2] in ('INTERNAL', 'STATIC'): continue
    k, typ, v = m.groups()
    if (k.startswith('STRATA_') or k in ('CMAKE_BUILD_TYPE', 'CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER',
            'CMAKE_HIP_COMPILER', 'CMAKE_HIP_ARCHITECTURES', 'CMAKE_HIP_COMPILER_ROCM_ROOT', 'CMAKE_PREFIX_PATH', 'GPU_TARGETS')
            or re.fullmatch(r'CMAKE_(C|CXX|HIP)_FLAGS(_.*)?', k)):
        print(f'-D{k}:{typ}={v}')
PY
mapfile -t cache_flags < "$TMPDIR/hcpad-cmake-flags"
nice -n 19 ionice -c3 cmake -S "$W" -B "$B" -G Ninja "${cache_flags[@]}"
echo 'configure exit 0'
python3 -I - "$R/build-hip/CMakeCache.txt" "$B/CMakeCache.txt" <<'PY'
import re, sys
def options(path):
    out = {}
    for line in open(path):
        m = re.match(r'([^:#]+):([^=]+)=(.*)$', line.rstrip('\n'))
        if not m or m[2] in ('INTERNAL', 'STATIC'): continue
        k, _, v = m.groups()
        if (k.startswith('STRATA_') or k in ('CMAKE_BUILD_TYPE', 'CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER',
                'CMAKE_HIP_COMPILER', 'CMAKE_HIP_ARCHITECTURES', 'CMAKE_HIP_COMPILER_ROCM_ROOT', 'CMAKE_PREFIX_PATH', 'GPU_TARGETS')
                or re.fullmatch(r'CMAKE_(C|CXX|HIP)_FLAGS(_.*)?', k)): out[k] = v
    return out
a, b = map(options, sys.argv[1:])
diffs = [f'{k}: main={a.get(k)!r}, hcpad={b.get(k)!r}' for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)]
if diffs:
    print('GATE FAIL: CMake option drift', *diffs, sep='\n'); sys.exit(90)
print('main/hcpad compiler, architecture, flags and STRATA options match')
PY
nice -n 19 ionice -c3 cmake --build "$B" -j4 --target strata hc_i8_bench
sha256sum "$B/strata" "$B/hc_i8_bench" > "$H/staging/hcpad-build.sha256"
git -C "$W" rev-parse HEAD > "$H/staging/hcpad-build.commit"
if [ "$compile_only" -eq 1 ]; then
    echo "COMPILE_ONLY PASS $(date -Is); GPU parity and sweep NOT RUN"
    exit 0
fi
# Read every live environment setting so the fused read uses the same GR/QFUSE selection as the live engine.
mapfile -d '' -t live_env < <(python3 -I - "$R/strata-sc117-IQ3_S-qwen-abliterated.json" <<'PY'
import json, sys
for k, v in json.load(open(sys.argv[1]))['env'].items():
    sys.stdout.write(f'{k}={v}\0')
PY
)
[ "${#live_env[@]}" -gt 0 ] || { echo 'GATE FAIL: live environment could not be read'; exit 94; }
bench() {
    local card=$1 layer=$2 pass=$3 kind=$4
    local out=$H/staging/hcpad-bench-c${card}-l${layer}-p${pass}-${kind}.out
    local args=()
    [ "$pass" -eq 2 ] && args+=(--reverse)
    [ "$kind" = parity ] && args+=(--parity-only)
    if [ ! -f "$H/buildslot.open" ] || ! grep -qx hcpad "$H/buildslot.expect"; then
        echo 'GATE FAIL: hcpad no longer owns the GPU slot'; exit 95
    fi
    echo "BENCH hcpad card=$card layer=$layer pass=$pass kind=$kind HSA_USE_SVM=0 STRATA_HC_PIN_CHECK=1 $(date -Is)"
    env "${live_env[@]}" HSA_USE_SVM=0 STRATA_HC_PIN_CHECK=1 HIP_VISIBLE_DEVICES="$card" STRATA_HC_Q8=0 STRATA_HC_REQ8=0 STRATA_HC_PAD=0 \
        STRATA_HC_I8_ROWS=4,2,2,2,2,2,2,2 STRATA_HC_I8_UPR=2,2,2,1,1,1,1,1 \
        timeout 1200 "$B/hc_i8_bench" 300 32 1,2,3,4,5,6,7,8 --pad-sweep --pack "$PACK" --layer "$layer" "${args[@]}" > "$out" 2>&1
    grep -E '^(HC_PINNED_TRANSFERS|PAD_(UPLOAD|PARITY|BEST))' "$out"
    grep -Eq '^HC_PINNED_TRANSFERS .*max_copy_bytes=1048576 check=1 ' "$out" || { echo 'GATE FAIL: pinned transfer assertion mode not confirmed'; exit 96; }
    if grep -q '^HC_PIN_CHECK FAIL ' "$out"; then echo 'GATE FAIL: a pinned transfer assertion failed'; exit 97; fi
}
# Range endpoints, including the split boundary. The timed representative is layer 0 / 40.
bench 0 24 1 parity
bench 1 25 1 parity
bench 1 47 1 parity
for pass in 1 2; do
    if [ "$pass" -eq 1 ]; then bench 0 0 "$pass" sweep; bench 1 40 "$pass" sweep
    else bench 1 40 "$pass" sweep; bench 0 0 "$pass" sweep; fi
done
python3 -I - "$H/staging" "$W" <<'PY'
import hashlib, json, re, statistics, sys
from pathlib import Path
s, w = map(Path, sys.argv[1:])
rows = {}
for card, layer in ((0, 0), (1, 40)):
    for p in (1, 2):
        path = s / f'hcpad-bench-c{card}-l{layer}-p{p}-sweep.out'
        text = path.read_text()
        if 'PAD_PARITY BITWISE:' not in text or 'PAD_PARITY DIFF' in text or 'PAD_UPLOAD DIFF' in text:
            raise SystemExit(f'GATE FAIL: {path} lacks clean parity')
        for req, pad, t, us in re.findall(r'PAD_TIME req8 (\d+) pad (\d+) T (\d+) read_us ([\d.]+)', text):
            rows[int(req), int(pad), int(t), card, p] = float(us)
scores = {}
for req in range(3):
    scores[req] = {}
    for pad in (0, 64, 128, 256):
        # Equal weight per card and T1/T2/T3; median of mirrored runs, normalized to its own pad0 twin.
        ratios = [statistics.median(rows[req, pad, t, c, p] for p in (1, 2)) /
                  statistics.median(rows[req, 0, t, c, p] for p in (1, 2)) for c in (0, 1) for t in (1, 2, 3)]
        scores[req][pad] = statistics.mean(ratios)
best = {str(req): min(scores[req], key=scores[req].get) for req in range(3)}
commit = (s / 'hcpad-build.commit').read_text().strip()
manifest = hashlib.sha256((s / 'hcpad-build.sha256').read_bytes()).hexdigest()
(s / 'hcpad-best.json').write_text(json.dumps({'best': best, 'scores': scores, 'commit': commit, 'manifest': manifest}, indent=2) + '\n')
for req in range(3): print(f'PAD_BEST_GLOBAL req8 {req} pad {best[str(req)]} scores {scores[req]}')
(s / 'hcpad-slot.ok').write_text(commit + '\n' + manifest + '\n')
PY
sha256sum -c --quiet "$H/staging/hcpad-build.sha256"
echo "hcpad slot parity+sweep PASS $(date -Is)"
