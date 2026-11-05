#!/bin/bash
# Expect name: prport3. Prepared only: coordinator launches this builder and queues its slot.
set -euo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
W=/home/ronald_rump/inbox/agents/claude/strata-q38-prport3
B=$W/build-hip
L=$H/staging/prport3-build.log
export TMPDIR=$W/scratch CCACHE_TEMPDIR=$W/scratch
export PATH=${PATH//\/home\/ronald_rump\/.venv\/bin:/}
until [ -f "$H/buildslot.open" ] && grep -qx prport3 "$H/buildslot.expect" 2>/dev/null; do sleep 20; done
exec > "$L" 2>&1
trap 'rc=$?; touch "$H/buildslot.done.prport3" || rc=$?; echo "build exit $rc"; exit "$rc"' EXIT
mkdir -p "$TMPDIR"
echo "prport3 start $(date -Is) $(git -C "$W" rev-parse HEAD)"
drift=$(git -C "$W" log --oneline "HEAD..$(git -C "$R" rev-parse main)" -- src include CMakeLists.txt cmake serve | head -20)
if ! git -C "$W" merge-base --is-ancestor fade0a846 HEAD || [ -n "$drift" ]; then
    echo 'GATE FAIL: branch lacks main engine commits; coordinator must merge main first'
    echo "${drift:-fade0a846 base missing}"; exit 91
fi
# Replay all cached engine options, architecture/compiler and compiler flags, including inactive flags.
python3 -I - "$R/build-hip/CMakeCache.txt" "$W" "$B" <<'PY'
import re, subprocess, sys
args=[]
for line in open(sys.argv[1]):
    m=re.match(r'([^:#]+):([^=]+)=(.*)$',line.rstrip('\n'))
    if not m or m[2] in ('INTERNAL','STATIC'): continue
    k,t,v=m.groups()
    if k.startswith('STRATA_') or k in ('CMAKE_BUILD_TYPE','CMAKE_C_COMPILER','CMAKE_CXX_COMPILER','CMAKE_HIP_COMPILER','CMAKE_HIP_ARCHITECTURES','CMAKE_HIP_COMPILER_ROCM_ROOT','CMAKE_PREFIX_PATH','GPU_TARGETS') or re.fullmatch(r'CMAKE_(C|CXX|HIP)_FLAGS(_.*)?',k):
        args.append(f'-D{k}:{t}={v}')
subprocess.run(['nice','-n','19','cmake','-S',sys.argv[2],'-B',sys.argv[3],'-G','Ninja',*args],check=True)
PY
python3 -I - "$R/build-hip/CMakeCache.txt" "$B/CMakeCache.txt" <<'PY'
import re,sys
def opts(path):
    out={}
    for line in open(path):
        m=re.match(r'([^:#]+):([^=]+)=(.*)$',line.rstrip('\n'))
        if not m or m[2] in ('INTERNAL','STATIC'): continue
        k,_,v=m.groups()
        if k.startswith('STRATA_') or k in ('CMAKE_BUILD_TYPE','CMAKE_C_COMPILER','CMAKE_CXX_COMPILER','CMAKE_HIP_COMPILER','CMAKE_HIP_ARCHITECTURES','CMAKE_HIP_COMPILER_ROCM_ROOT','CMAKE_PREFIX_PATH','GPU_TARGETS') or re.fullmatch(r'CMAKE_(C|CXX|HIP)_FLAGS(_.*)?',k): out[k]=v
    return out
main,test=map(opts,sys.argv[1:])
diffs=[f'{k}: main={main.get(k)!r}, prport3={test.get(k)!r}' for k in sorted(main.keys()|test.keys()) if main.get(k)!=test.get(k)]
if diffs: print('GATE FAIL: build option drift',*diffs,sep='\n'); sys.exit(90)
print('main/prport3 compiler, architecture, flags and STRATA options match')
PY
nice -n 19 cmake --build "$B" -j8 --target strata hip_prefill_expert_bench prport3_qsa_bench prport3_tile_test prport3_bound_test
# The following GPU jobs run ONLY after the queue has granted this slot.
D=$W/bench/results/prport3-slot-$(date +%Y%m%d-%H%M%S)
mkdir -p "$D"
echo "slot results $D"
printf '%s\n' "$D" > "$H/staging/prport3-results.path"
python3 -I "$W/tools/hip/prport3-dp-scope.py" | tee "$D/dp-scope.log"
mapfile -t live_env < <(python3 -I - "$R/strata-sc117-IQ3_S-qwen-abliterated.json" <<'PY'
import json,sys
for k,v in json.load(open(sys.argv[1]))['env'].items(): print(f'{k}={v}')
PY
)
base_env=("${live_env[@]}" STRATA_PF_REG_STAGE=0 STRATA_PF_GROUP_TJ=0 STRATA_PF_COMPACT_TILES=0 STRATA_PF_TILE_TABLE=0 STRATA_SELECT_TWO_PASS=0 STRATA_PF_TILE_TABLE_FILE= STRATA_BENCH_BITWISE=1 STRATA_BENCH_TILE_WASTE=1 STRATA_PF_TILE_STATS=0)
"$B/prport3_bound_test"
env "${base_env[@]}" "$B/prport3_tile_test"
env -u STRATA_PF_TILE_TABLE_FILE STRATA_PF_REG_STAGE=1 STRATA_PF_GROUP_TJ=1 STRATA_PF_COMPACT_TILES=1 STRATA_PF_TILE_TABLE=1 "$B/prport3_tile_test"
# #21849: calibrate only the native live quant/shape cells of the gfx1030 table.
# Q6_K and Q8_0 explicitly preserve vendor dispatch (0); no speculative matrix-core table.
for type in 18 21 22 20; do
    for tj in 8 12 16 20 24 32 40; do
        for rows in 40 80 160; do
            env "${base_env[@]}" STRATA_PF_IQ_TJ="$tj" STRATA_PF_NL_TJ=20 \
                timeout -k 10 600 "$B/hip_prefill_expert_bench" --type "$type" --rows "$rows" --nl-tile "$tj" --live-only --sorted-counts --time-only > "$D/table-$type-$tj-$rows.log" 2>&1
        done
    done
done
python3 -I "$W/tools/hip/prport3-select-table.py" "$D" "$H/staging/prport3-gfx1030.table"
TABLE=$H/staging/prport3-gfx1030.table
# Exact all-output old/new checks include zeros, ragged rows, partial weight tiles,
# reversed IDs, padded destination, separate resident blobs, sorted skew and all timings.
for type in 18 21 22 20; do
    for rows in 16 24 40 80 160; do
        ref=$D/ref-$type-$rows
        env "${base_env[@]}" timeout -k 10 600 "$B/hip_prefill_expert_bench" --type "$type" --rows "$rows" --live-only --sorted-counts --write-reference "$ref" > "$D/base-$type-$rows.log" 2>&1
        for arm in reg group compact table all; do
            flags=()
            case "$arm" in
                reg) flags=(STRATA_PF_REG_STAGE=1);;
                group) flags=(STRATA_PF_GROUP_TJ=1);;
                compact) flags=(STRATA_PF_COMPACT_TILES=1);;
                table) flags=(STRATA_PF_TILE_TABLE=1 "STRATA_PF_TILE_TABLE_FILE=$TABLE");;
                all) flags=(STRATA_PF_REG_STAGE=1 STRATA_PF_GROUP_TJ=1 STRATA_PF_COMPACT_TILES=1 STRATA_PF_TILE_TABLE=1 "STRATA_PF_TILE_TABLE_FILE=$TABLE");;
            esac
            env "${base_env[@]}" "${flags[@]}" timeout -k 10 600 "$B/hip_prefill_expert_bench" --type "$type" --rows "$rows" --live-only --sorted-counts --check-reference "$ref" > "$D/$arm-$type-$rows.log" 2>&1
        done
    done
done
for rows in 40 80 160; do
    env "${base_env[@]}" timeout -k 10 600 "$B/hip_prefill_expert_bench" --mtp-q8 --rows "$rows" --write-reference "$D/mtp-$rows" > "$D/mtp-base-$rows.log" 2>&1
    env "${base_env[@]}" STRATA_PF_REG_STAGE=1 timeout -k 10 600 "$B/hip_prefill_expert_bench" --mtp-q8 --rows "$rows" --check-reference "$D/mtp-$rows" > "$D/mtp-reg-$rows.log" 2>&1
done
# #4119: complete score/selection cost includes quantization, band select,
# FP32 refinement, and final top-k. IDs must be bitwise; score errors reported.
for ctx in 36404 120000 262144; do
    for mode in 0 1 2 3; do
        env "${base_env[@]}" STRATA_SELECT_TWO_PASS=1 STRATA_SELECT_TWO_PASS_MIN=1 \
            timeout -k 10 600 "$B/prport3_qsa_bench" "$ctx" 256 "$mode" | tee "$D/qsa-$ctx-$mode.log"
    done
done
for nq in 1 17 255; do
    env "${base_env[@]}" STRATA_SELECT_TWO_PASS=1 STRATA_SELECT_TWO_PASS_MIN=1 timeout -k 10 600 "$B/prport3_qsa_bench" 36405 "$nq" 0 | tee "$D/qsa-ragged-$nq.log"
done
cat "$D"/{reg,group,compact,table,all}-*.log | grep -E 'MMQ parity|^time|^TJ20' > "$D/microbench-summary.log"
cat "$D/microbench-summary.log"
sha256sum "$B/strata" "$B/hip_prefill_expert_bench" "$B/prport3_qsa_bench" "$TABLE" | tee "$H/staging/prport3-build.sha256"
git -C "$W" rev-parse HEAD > "$H/staging/prport3-build.commit"
echo "prport3 end $(date -Is); GPU parity/microbench pass; engine text pending window"
