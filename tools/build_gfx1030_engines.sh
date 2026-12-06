#!/usr/bin/env bash
# tools/build_gfx1030_engines.sh - compile every engine program of this tree for gfx1030 (RX 6000 / PRO V620), side by side
# with whatever is installed.  Compile only: nothing is installed, no test runs, no GPU is touched.
#
#   tools/build_gfx1030_engines.sh [main|q4|q4lite|ling32|all]      (default: all)
#
#   build-patch/strata                        the Strata engine, Qwen3.8-Flash-Next shape ("regular")
#   build-patch/strata-q36                    Qwen3.6-35B-A3B
#   build-patch/src/inkling2/strata-inkling   Inkling-2-Mini
#   build-patch/hip_prompt_attn_rdna2, hip_prompt_attn_wmma   the two prompt-attention timing programs (docs/RDNA2.md)
#   build-patch-q4/strata                     the Strata engine at the q4_lite shape (Qwen4-35B-A3B from a GGUF)
#   build-patch-q4lite/strata-q4-lite         the standalone Qwen4-35B-A3B .strata engine
#   build-patch-ling32/strata-ling32          Ling-3.2-Air
#
# The flags are the ones setup.py gives a gfx103x source build (hip_rdna2_defs: the MMQ prompt library and the vendor patches
# 0005 / 0007) and the shape recipes of tools/packaging/build_hip_linux.sh and tools/packaging/ling32/build_linux.sh, native
# (not portable) and for gfx1030 only.  Each build's log is <build dir>/build-patch.log.
# Environment: ROCM (default /opt/rocm), JOBS (default 28).
set -uo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
rocm="${ROCM:-/opt/rocm}"
jobs="${JOBS:-28}"
what="${1:-all}"
case "$what" in main|q4|q4lite|ling32|all) ;; *) echo "usage: $0 [main|q4|q4lite|ling32|all]" >&2; exit 2 ;; esac
hip=(-DCMAKE_HIP_COMPILER="$rocm/lib/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$rocm")
rdna2=(-DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_VEC_COPY=ON -DSTRATA_MMQ_RDNA2_DOT_Z=ON -DSTRATA_RDNA2_DOT_Z_EXPERTS=ON
       -DSTRATA_RDNA2_DOT_Z_DENSE=ON -DSTRATA_RDNA2_DOT_Z_HEAD=ON -DSTRATA_RDNA2_DOT_Z_ATTN=ON -DSTRATA_RDNA2_DOT_Z_PROMPT=ON)
cd "$repo" || exit 2

run() {  # run <name> <build dir> <targets...> -- <configure args...>
  local name="$1" b="$2"; shift 2
  local targets=()
  while [ "$1" != "--" ]; do targets+=("$1"); shift; done
  shift
  mkdir -p "$b"
  local log="$b/build-patch.log"
  echo "== $name: configure -> $b (log $log)"
  if ! cmake -G Ninja -B "$b" -DCMAKE_BUILD_TYPE=Release "$@" > "$log" 2>&1; then
    echo "== $name: CONFIGURE FAILED"; tail -n 25 "$log"; return 1
  fi
  echo "== $name: build ${targets[*]}"
  if ! nice -n 10 cmake --build "$b" --target "${targets[@]}" -j "$jobs" >> "$log" 2>&1; then
    echo "== $name: BUILD FAILED"; grep -n -B2 -A12 -E 'error:|FAILED:' "$log" | head -n 120; return 1
  fi
  echo "== $name: OK"
}

rc=0
if [ "$what" = main ] || [ "$what" = all ]; then
  run main build-patch strata strata-q36 strata-inkling hip_prompt_attn_rdna2 hip_prompt_attn_wmma -- -S engine \
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_Q6K_EXPERTS=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1030 "${hip[@]}" "${rdna2[@]}" || rc=1
fi
if [ "$what" = q4 ] || [ "$what" = all ]; then
  run q4 build-patch-q4 strata -- -S engine -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_INKLING=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
    "${hip[@]}" "${rdna2[@]}" || rc=1
fi
if [ "$what" = q4lite ] || [ "$what" = all ]; then
  run q4lite build-patch-q4lite strata-q4-lite -- -S engine/src/q4lite -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1030 \
    -DCMAKE_CXX_FLAGS=-DSTRATA_GGUF_MAIN_DISABLED=1 "${hip[@]}" || rc=1
fi
if [ "$what" = ling32 ] || [ "$what" = all ]; then
  run ling32 build-patch-ling32 strata-ling32 -- -S engine/src/ling32 -DLING32_HIP=ON -DLING32_HIP_ARCH=gfx1030 "${hip[@]}" || rc=1
fi
exit $rc
