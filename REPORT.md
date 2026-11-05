# KING's RDNA2 patches in Strata (basalt38/owner-rdna2: 96d8a9be2, 7c1d4bb3e, 538278f80)

Written by the coordinator from the OWNER agent's final message (Sol xhigh, 11-05). Subagent report writes are refused by
the harness. Left untracked until window OWNER reads.

Source: ~/v620/llama.cpp-ggml-org-tuning, branch rdna2-4lyfe. All nine build variants compile. No GPU work ran; GPU
parity, microbenchmarks and the A/B are pending the slot.

## Coordinator check (11-05 07:16): main never had three of these
Main's vendored ggml (third_party/llama.cpp) lacks:
- the J80-128 K-quant entries (mmq-config-rdna2.cuh tops out at J=64);
- the Q8K activation path (no `mmq_use_q8_K_activations`, no `strata_quantize_mmq_iq_q8k_cuda`);
- the dp4a_z helper.

Patches 0004/0005/0006 sit unapplied in third_party/llama.cpp-patches, and CMake checks the source for each feature and
silently skips it. So `STRATA_MMQ_RDNA2_TILES=ON` and `STRATA_MMQ_RDNA2_Q8K=ON` in main's cache build nothing. Only 0002
(wide LDS) is present. This branch applies 0004-0006 in a private vendor snapshot. The fix for main is to apply them to
the vendored tree, in the merge bundle if the window says so.

## The eight commits
- **8d24bb4a9, wide J.** The patch existed, but the shared vendor source lacked it. The builder applies 0004 privately and
  stages `STRATA_MMQ_RDNA2_TILES=1` plus J80/96/112/128 parity/timing. Mainly for K-quant MMQ, not today's IQ expert
  kernels.
- **5c4638bf7, mul24.**
  - Native expert/dense/head paths already use `strata_smul` -> `__mul24`.
  - Added `STRATA_OWNER_MUL24`, a private vendor overlay that replaces the FP32 scale multiplies with integer mul24. It
    also covers the remaining Q2_K/Q3_K products.
- **0eac777b4, int8 QK.**
  - Prompt attention already has `STRATA_PA_DOT4=1`; decode was FP32.
  - Added default-off `STRATA_QSA_KQ8=1`:
    - Q quantized per 32 dims;
    - native INT8 K and scales staged once for 12 heads;
    - integer dot chains;
    - softmax, V fold and merge unchanged.
  - Covers the batch, step and row/slot fallback paths. **Not exact against FP32 QK.**
- **dfb9b770b, q8_0 zero heads.**
  - The controls existed but were off, and the vendor helper was absent from the shared source.
  - Private 0005 plus scheduler-visible mode-2 variants now cover prompt, head, dense, experts, attention and vendor MMQ.
  - Fixed propagation to the actual vendor instances.
- **a508a95b9, q8_0_16 zero heads.** Activated through private 0005 and the mode-2 builds, including the native IQ2_S
  prompt paths (the live pack has 20 IQ2_S gate/up layers).
- **446f6881e, Q8_K activations.**
  - Current source lacked 0006 despite the ON cache option; a private snapshot restores the layout and the IQ bridge.
  - Separate arms: `STRATA_MMQ_Q8K`, `STRATA_PF_IQ_Q8K`, `STRATA_NATIVE_Q8K`, all off in control.
  - Changes activation rounding.
- **4d623c1f6, Q6_K/Q8_K zero heads.** Restored with private 0006 and mode-2 vendor propagation; covered by synthetic
  K-quant validation. The live native Q6_K head is not this MMQ/Q8_K path.
- **b1330d32b, checkpoint buffers.**
  - Live checkpoints zero-filled fresh vectors and left the existing recycle pool off.
  - Added default-off `STRATA_CKPT_RECYCLE=1`: non-zeroing payload growth plus reuse of dropped checkpoints.
  - HOST_IMMUNE's persistent DMA staging is kept. The switch is checked once per resize.

## Phase 2: attention PRs (llama #30792/#31525, #31234, #28507, #28671) and the #29247 audit
- Already in source: 12-head K/V reuse, native INT8/Q4 pool reads, prompt shared staging, stable weighted radix
  selection.
- The new integer scorer keeps the cross-head reuse through native LDS staging.
- #29247: the live prompt/decode callers pass FP32 block scores straight into radix selection, with no gather, mask or
  cast in between, so no fusion was added.
- Slot tools compare reference vs live radix dispatch at 36K/120K (ties, tails, selected IDs), reporting timing and
  logical byte extents.

## Validation
Done:
- nine variants compile with main's replayed options and drift gates;
- checkpoint cache 4,899 checks and session-file format 201 checks, switch off and on;
- host resize/copy/reuse parity in both modes;
- host-only 118 MiB fresh resize + overwrite, mean of 12: 9.614 ms off -> 6.239 ms on (not whole-checkpoint DMA timing);
- four harness tests, shell syntax, staging/source identity;
- the live tokenizer builds ~122K content tokens.

Pending slot: GPU bitwise parity for the exact switches, numerical checks for Q8K and int8 QK, prompt/decode/head/dense/
attention microbenchmarks, the mirrored end-to-end A/B.

## UD3.1 note (not tested, not switched)
- UD-Q3_K_XL: mul24 matters for its Q3_K products and the promoted K-quants. Wide J and K-MMQ Q8K apply where
  Q4_K/Q5_K/Q6_K occur.
- UD-IQ4_XS: gains from q8_0-style zero heads and any promoted K tensors.
- q8_0_16 heads matter where IQ2_XS/IQ2_S occur.
- INT8 attention and checkpoint recycling don't depend on the weight quant.

## Scripts
- Builder: strata-ab/staging/owner-in-slot.sh, expect `owner`.
- Window: strata-ab/staging/83-windowowner.sh. It has 16 arms. The coordinator queued it with OWNER_ARMS trimmed to the
  live IQ3_S path: m o prompt head dense attn pfq8k nativeq8k kq8 recycle all.
- Compile evidence: scratch/preflight-complete.log.

## 12:19 slot failure and fix (69f2ec461)
- **Failure:** `base: non-finite expert output`. The **unpatched base** variant was 100% non-finite on an expert type
  printed as "?".
- **Cause:** a fixture bug in Q4_1 (type 3).
  - A block is 32 values in 20 bytes: `d` at byte 0, `m` at byte 2.
  - The fixture stepped through 160-byte chunks and never initialized `m`, leaving random NaN/Inf.
  - Not KING's patches.
- **Fix:**
  - canonical ggml block sizes, names and field offsets;
  - CPU dequantization checks every input row before upload;
  - output non-finite gates are kept, and hash mode now fails on non-finite output.
- **CPU checks:** 19 formats; 24 poisoned-scale payloads rejected; 5 harness tests pass.
- **Builder:** archives old outputs itself; nice 19, ionice idle, -j4.
- HIP compile held for the BUNDLE1 window ("compile go" pending). GPU rerun is pending the next slot.

## Slot 3 result (14:28-14:53, coordinator)
- The Q4_1 fixture fix held: 152 tests passed.
- Then hip_decode_expert_lab (head variant, pair 23/20, T3) took a CPF host-page fault on card 0 at 14:33:29
  (core gpucore.2764237.gpu, moved to ~/inbox/agents/claude/trash/2026-11-05/). `build exit 1`; window OWNER was
  not run.
- Same family as hcpad's 12:19 fault: the test copies pageable host memory. Fix: route its host transfers through
  persistent pinned staging and run with HSA_USE_SVM=0 (as basalt38/hc-pad e0d081549 did), then a slot alone.
