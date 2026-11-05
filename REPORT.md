# Two-card scheduling report (basalt38/two-card: source ad4718734, harness c164b00ad)

Written by the coordinator from the TWOCARD agent's final message (Sol xhigh, 11-05). Subagent report writes are refused
by the harness. Left untracked until the window reads, because the window gates on build commit == HEAD.

## Verdicts
- **Strata #3944: dropped here.** Live `STRATA_QFUSE=1` hits the PR's compatibility refusal. Supporting it needs GDN kernel
  changes outside this lane.
- **Strata #3483: dropped.** It repairs pinned file-expert staging fences, not the fully resident steady-state pipeline.
- **llama.cpp #28874: no matching live pattern.** Verifier inputs are staged into mapped buffers, with no user-input
  stream sync behind a queued cross-device wait.
- **llama.cpp #28178: ported.**
  - Independent, default-off flags: `STRATA_MTP_SOURCE_COPY_KERNEL`, `STRATA_VERIFY_SOURCE_COPY_KERNEL`,
    `STRATA_DRAFT_KV_COPY_KERNEL`.
  - Reuses the existing exact vector-copy kernel, keeps streams/events, and falls back for unaligned/tail copies.
  - The verifier-source sites are batch-only, unlike live single-request pipeline MTP.
- **llama.cpp #31004: audit only.** Verifiers already pre-capture widths without eviction, and MTP caches round/step
  graphs. Added identity/shape capture auditing, not another cache.
- **llama.cpp #27396: already covered architecturally.** Live MTP consumes device residuals through E-9. Its normalization
  scratch copy cannot just alias the target's residuals.
- **Strata #3306: ported.** Default-off `STRATA_PREFILL_MAX` gives stage-local chunk ceilings through budget calculation,
  initialization and request loans/relayouts.
- **Strata #4039: already present, both flags unset live.** The window tests each scratch flag separately and probes
  6144/8192 chunks. Correction to the scan notes: `STRATA_PF_DIRECT` is distinct from the `STRATA_MMQ_DIRECT` guard that
  rejects group scratch.

## Validation
- Passed: CPU ceiling tests, reader success/failure-gate selftests, profiler-reader selftests, ShellCheck, whitespace, and
  syntax checks of all four modified host TUs plus the HIP test with main's compile flags.
- The builder replays main's CMake options, gates drift, uses nice 19 / -j4, and runs GPU copy parity + microbenchmarks
  only in its slot.
- Window arms: main, branch-off, every switch alone, all-on. Agent/edit24 and fresh 36K reads, 2 mirrored passes, strict
  identity, per-stage T1/T2/T3 medians.
- The full build, GPU parity, text identity, speed and larger-chunk capacity are unverified until the slot runs.

## Phase 2: device-side verdict handoff (from llama #30971)
- Existing live traces show host-observed F1 -> chain submission medians of 13 us (agent) and 8-10 us (edit).
- F1 happens after host polling, so the GPU-completion -> host-poll delay is still unresolved.
- Added optional ROCTX markers and correlated profiling to the window. No device wait/spin path was introduced;
  implementation stays conditional on that trace.

## Entrypoints
- Builder, expect name `twocard`: strata-ab/staging/twocard-in-slot.sh.
- Window: strata-ab/staging/85-windowtwocard.sh.

Both delegate to versioned scripts in the worktree.

## Window TWOCARD result (10:05-11:50) and follow-up (coordinator)
- Window result:
  - copy kernels s/v/k and HC region h: flat everywhere;
  - PREFILL_MAX c: -2.9% 36K prompt, long2 text differs;
  - PF_GROUP_SCRATCH g: +3.35% prompt, but 13/24 edit requests NaN and prompt text differs.
- g's NaN cause (704905b47): with live STRATA_PF_DIRECT=1 the gather skips gate/up weights, but the group-scratch
  branch read the unwritten gather buffer instead of the direct weight pointers.
  - Fixed: correct pointers, the normal fused SwiGLU/quantize path restored, ring-slot release moved after the final
    down consumer.
  - STRATA_PF_GROUP_CHECK=1/2 checks overlap and sources and traces lifetimes.
- STRATA_PL_DEVICE_CHAIN=1 (277f0d855, default off):
  - prequeues the first MTP round from a GPU-published verify-tail signal;
  - host stop/EOS, lookup and forcing are kept;
  - bounded waits, with sticky errors and draining on failure.
  - The profiled 183 us tail gap is a 2.3% ceiling on an 8 ms T1 stage, ideal ~170 us / 2.1% per eligible round.
    Unproven.
- Follow-up window TC2 (3cdbd4f70): staging/85-windowtwocard2.sh.
  - Arms m / o / g-fixed / device / both; agent, edit24 and 36K mirrored; strict text identity; ~65-70 min.
  - Builder compiles inside the third slot.

## Slot 3 result (14:28-14:29, coordinator)
- Build and every CPU self-test passed (prefill ceiling, group scratch, MTP tail metadata, TC2 and profile readers).
- GPU test tests/hip/mtp_handoff.cpp FAILED: "invalid metadata fails closed with safe dummy inputs". With invalid tail
  metadata (pick = -1, T=1, max_t=16, heads=4, vocab=1000) the device chain must set `MtpTailInvalid` and zero the token
  and output. On the GPU it did not. `build exit 1`; window TC2 was not run.
- Next: fix the device-chain error path, rebuild in a slot alone, then window TC2. g-fixed (PF_GROUP_SCRATCH) is not
  affected by this test but ships in the same binary.
