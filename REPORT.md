# PR-port report (basalt38/pr-port, final d5d3f40f7)

Written by the coordinator from the PRPORT agent's final message (Sol xhigh, 11-05); subagent report writes are refused by
the harness.

## Verdicts

| PR | Verdict | Default-off flag |
|---|---|---|
| Strata #3226 | Ported LDS-only barriers and recurrence input staging, including the fork's fused GDN path | `STRATA_GDN_PR3226=1` |
| llama.cpp #25362 | Ported the non-temporal weight-load policy into both Q6_K `head_wide` variants | `STRATA_HEAD_NT25362=1` |
| llama.cpp #26812 | Ported exact portable tiled greedy argmax; the single-block fallback **is live** | `STRATA_ARGMAX_PR26812=1` |

All flags need exactly `1`; unset or `0` is the off arm.

### #3226
- Uses gfx1030's `s_waitcnt lgkmcnt(0); s_barrier` for LDS communication.
- Ports state-load ordering and next-token input staging in the generic recurrence, and gives the live fused GDN kernel
  LDS-only barriers too.
- Not bundled: STRATA_GDN_SPLIT dispatch changes, automatic split/batched-commit changes, split-kernel double-buffering.
- kVerifyMaxT=16 and kVerifyNarrowT=8 unchanged.

### #25362: ISA evidence
- Compiler-modelled non-temporal loads keep scheduling and wait-counter tracking. A typedef plus a compile-time assert
  enforces the 2-byte alignment.
- The committed gfx1030 ISA gate passes across all 32 instantiations (both head variants, NC=1-8, off/on):
  - the weight cache policy goes from GLC/SLC/DLC 0/0/0 to 0/1/0;
  - dword-load counts are unchanged;
  - no scratch, and zero private-segment bytes everywhere.
- Live wide3 at NC=1: 19 dword loads in both arms; the on arm has 30 SLC weight loads plus 7 ordinary activation loads.
- Evidence: scratch/prport-isa/summary.txt. Reproducer: tools/hip/prport_isa.py.
- The upstream Vulkan/SPIR-V patch was not copied; this applies its cache-policy idea to the HIP head.

### #26812: applicability
- The saved live profile (strata-ab/ab/t1_analysis/dispatches.csv) has 235 `sampler_greedy_kernel` dispatches, all
  outside captured graphs (graph_exec_id=0), median 72.0 us. That is historical profile evidence, not a new
  microbenchmark.
- The port uses 8192-element tiles and a portable merge.
- It keeps Strata's lowest-ID tie rule, NaN/-inf handling, penalties and logit bias (not upstream's -FLT_MAX sentinel).
  Captured calls keep the allocation-free fallback.

## Validation

**Passed without GPU:**
- engine + hip_prport compile with main's cached HIP options;
- compiler/arch/flags/STRATA-options drift check;
- the gfx1030 head ISA gate;
- bash/python syntax;
- the window-reader CPU self-test (clean fixture plus text, flag, dispatch-evidence and residency rejection gates).

**Pending slot:** all GPU parity, the old-vs-new microbenchmarks, end-to-end speed and text identity.

The fixture (tests/hip/prport.cpp) covers:
- GDN T=1-8 with every partial-acceptance count, self-commit, QFUSE bytes, fused/grouped paths and the whole batched
  state/history;
- full-size heads at both base alignments mod 4;
- argmax special values, ties, tails, penalties, bias and the capture fallback.

Microbenchmarks: mirrored old/new median event us per call at live shapes, including 17/19-layer commits, the 248320x2560
head and 40525/248320-row argmax.

## Scripts (not launched by the agent)

- Builder `strata-ab/staging/prport-in-slot.sh`, expect name `prport`:
  - replays main's cache options and rejects engine/option drift;
  - builds at nice 19 -j8 and checks ISA;
  - runs parity + microbench on both cards sequentially inside the slot;
  - logs staging/prport-build.log, ending `build exit N`.
- Window `strata-ab/staging/80-windowprport.sh`:
  - arms: main, branch-off, each flag alone, all-on;
  - agent + edit24, 2 mirrored passes;
  - exact text/work-count checks, dispatch/residency gates, stage T1/T2/T3 medians.

No speed claim until the slot and the window run.
