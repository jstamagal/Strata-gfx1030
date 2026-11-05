# PR port 3: prompt path (basalt38/pr-port3: cafba7e65, d214db4c5, 10263e660)

Written by the coordinator from the PRPORT3 agent's final message (Sol xhigh, 11-05). Subagent report writes are refused
by the harness. Left untracked until window PRPORT3 reads.

Five default-off experiments implemented, two PRs dropped after scoping. HIP compile and CPU checks passed. GPU parity,
microbenchmarks and engine text identity are pending the slot/window.

## Verdicts

### llama.cpp #21698: idea ported (`STRATA_PF_REG_STAGE=1`)
- Native IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL compressed-weight reads are separated from the dependent decode ops, keeping their
  no-LDS design.
- A separately named vendor Q8_0 instance stages reads through registers before LDS for the drafter's prompt
  projections, keeping the wave32 mapping.
- With the flag off, the original instance is dispatched.

### llama.cpp #26977: ported (`STRATA_PF_GROUP_TJ=1`)
- Actual group-row counts are kept separately from `total_rows`, which can describe the whole activation slab.
- Sparse groups choose shorter tiles or a one-tile 24/32-row shape.
- Ordinary 40/80/160-row means keep the configured TJ20.

### Strata #4119: two-pass idea ported (`STRATA_SELECT_TWO_PASS=1`)
- TF32 screening is replaced by power-of-two int8 quantization + dot4.
- Conservative L2 residual bounds find the weighted top-k boundary band, which then uses the baseline's exact serial FP32
  FMA chain. Tails and ties are preserved.
- Non-boundary scores may be approximate; the selected IDs are meant to be bitwise identical.
- Workspace at capacity 524288 / batch 256: 146.145 MiB, carved only when enabled.

### Strata #5002: dropped for the unchanged live config
- Upstream-style foreign dense weights plus foreign sessions need at least 2715.925 / 2919.964 MiB extra per card,
  before maps, common buffers, PLE and allocator rounding. Free: 2182 / 1712 MiB.
- A full expert copy per card is worse: 46.838 GiB of experts overflows 31.98 GiB by 14.858 GiB per card.
- Its original 4224-token minimum last chunk excludes the live 4096 cap.

| extra DP allocation | GPU0 | GPU1 |
|---|---:|---:|
| foreign dense payload | 1754.927 MiB | 1952.732 MiB |
| foreign-session lower bound | 960.998 MiB | 967.232 MiB |
| combined minimum | **2715.925 MiB** | **2919.964 MiB** |

These exclude foreign expert replication. Live expert payload: 50,292,326,400 bytes, split 23.0835 / 23.7549 GiB.
Calculator: tools/hip/prport3-dp-scope.py.

GPU1's upstream link is Gen4 x4 (sysfs). If every foreign expert is touched per 4096-token chunk, streaming has an
encoding-only ceiling of ~2603 tok/s before compute and state traffic, already below today's ~2710. That routing
assumption is an inference, not a measured route trace. The world where it works: the x8/x8 riser plus VRAM freed by
int8 HC.

### llama.cpp #31047: ported (`STRATA_PF_COMPACT_TILES=1`)
- Exact small tile-prefix maps are built from the existing host routing bounds after resident sorting.
- Native IQ/NL launches use the sum of the actual expert tile counts instead of expert x max-row rectangles.
- No GPU planning launch or readback.
- A separate diagnostic records live-route rectangular vs compact CTA counts.

### llama.cpp #21849: partial port (`STRATA_PF_TILE_TABLE=1`)
- The slot calibrates native gfx1030 IQ3_XXS/IQ3_S/IQ2_S/IQ4_NL tiles at 40/80/160 rows.
- TJ20 stays unless another candidate wins by more than 1% geometrically.
- Q6_K and Q8_0 entries keep their existing vendor dispatch; they are not newly tuned native kernels.

### llama.cpp #22970: dropped for this live path
- Its K-quant upload layout doesn't target the routed IQ/NL experts, and dense prompt MMQ is off live.
- Q6_K is the head, and the drafter's Q8_0 sits outside that superblock-K layout.

Untouched expert paths: native Q2_0, and the pack's single vendor IQ4_XS gate/up layer.

## Validation
Done:
- HIP engine + validation executables compiled (nice 19, -j8 max);
- main/branch compiler, arch, flags and STRATA_* cache comparison: no drift;
- CPU tests passed: tile-prefix, group-picker, table/fallback;
- CPU QSA interval test: 20,000 passed, worst error/bound 0.108303; 64 weighted cutoff/tie/fallback queries passed;
- 120K prompt construction + tokenizer round trip;
- shell/python syntax and table-selector fixtures;
- synthetic sorted tile-count savings 1.328% / 3.873% / 2.623% near means 40/80/160 (not GPU speed).

Pending slot/window:
- The builder replays main's options and drift gate, calibrates the native table, requires bitwise expert parity, tests
  QSA IDs and full-refinement scores, and logs kernel timings. Its last line is `build exit N`.
- The window runs main, branch-off, each flag alone and all-on:
  - mirrored fresh 36K reads + 256-token decode;
  - 120K reads for main/off/QSA/all;
  - uncached-read, residency and text-identity gates;
  - live-route tile instrumentation run separately from the speed arms.

## Scripts
- Builder: strata-ab/staging/prport3-in-slot.sh (expect `prport3`).
- Window: strata-ab/staging/82-windowprport3.sh.
