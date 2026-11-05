# HC row padding vs L2 set aliasing (basalt38/hc-pad acb082bfe, from hc-int8 806ecab63)

Written by the coordinator from the HCPAD agent's final message (Sol xhigh, 11-05). Subagent report writes are refused by
the harness. Left untracked until window HCPAD reads.

## Why
The prport2 slot probe (staging/prport2-build.log, BENCH ALIAS_PROBE) measured HC-down-like 320x10240 BF16 rows:
- 20480 B packed stride -> +128 B pad: T=1 9.52 -> 8.07 us, T=3 10.62 -> 8.86 us (-15..17%);
- bitwise-equal partials.

## Implementation
- `STRATA_HC_PAD=<bytes>`, default 0. Pads main-pack HC attention/FFN down/up rows and the final mixer's down/up rows at
  upload.
- BF16 rows and the REQ8 int8 code copies carry physical row pitches. Scale planes and injection rows stay packed.
- Pool sizing, stage compaction and BF16 readback for requantization account for the padding.
- Strides reach these readers in src/kernels/cuda/fused_gr.cu: single-token, multi-token, wide, DOWN2, staged, split-K,
  fast, v3/prefetch, QFUSE up, persistent, int8 wide. The verifier's layer and final-mixer reads pass the right BF16 or
  int8 pitch.
- These keep packed interfaces:
  - both prompt implementations and their generic GEMMs;
  - down+inject, HC split-K down, exact HC-down, upmix/upmix16;
  - the scalar unfused GR readers.

  They get packed BF16 through shared scratch, not per-layer duplicates: allocated before graph capture, event-ordered
  across prompt streams, separately partitioned for scalar graph reads. 25 MiB per card on this geometry. MTP weight
  storage is unchanged.

## VRAM (calculated payload vs pad 0, live 25/23 split, shared scratch included)

| pad | BF16 card 0 | BF16 card 1 | REQ8 card 0 | REQ8 card 1 |
|---:|---:|---:|---:|---:|
| 64 B | 57.87 MiB | 55.29 MiB | 90.10 MiB | 84.94 MiB |
| 128 B | 90.74 MiB | 85.59 MiB | 155.20 MiB | 144.88 MiB |
| 256 B | 156.48 MiB | 146.17 MiB | 285.39 MiB | 264.77 MiB |

REQ8=1 and =2 cost the same. These are payload calculations, not driver deltas.

## Validation without GPU
- HIP compile-only with main's options and drift checks (nice 19, -j8): COMPILE_ONLY PASS 07:56.
- CPU simulation of the real loader/quantizer: 48 combinations on the real pack plus 48 on promoted-F32 fixtures crossing
  staging-chunk boundaries. Checked BF16 bytes, packed-reader copies, int8 codes/scales and allocation bounds.
- Shell syntax, ShellCheck, embedded Python, diff checks.
- Synthetic readout tests: correct twins pass; padded text differences and card-1 slot loss fail.
- Synthetic pad-selection test (mirrored passes, both cards, separate precision winners).

## Slot and window
- hc_i8_bench extended:
  - checks real uploads and padded vs unpadded fused outputs for T=1..8, REQ8=0/1/2, pads 0/64/128/256;
  - times cold real fused reads and prints the best pads;
  - the builder covers both card ranges, including split-boundary layers, with mirrored sweeps.
- Window 88-windowhcpad.sh:
  - arms: main, pad 0, BF16 best pad, REQ8=1 pad 0, REQ8=1 best pad;
  - tuned int8 env, agent/edit24 mirrored, T1/T2/T3 stage medians;
  - twin text-identity gates and the card-1 11776-slot gate;
  - refuses compile-only results as GPU validation.
- Unrun: GPU parity, measured pad selection, the live window.

## 08:13 slot failure and fix (510812b1a)
- **Failure.** Card 1, layer 25, parity: GPU memory access fault, exit 134. Card 0 layer 24 was bitwise on all 3376
  cases.
- **Cause.** The bench's `padded_copy<uint16_t>()` used a pageable host->device `hipMemcpy2D` even at pad 0. The host
  core places the abort in that call during the first BF16-down reference upload, before any sweep kernel.
  - The dimensions were valid (320 rows x 20480 B). Layers 24/25 have identical HC shapes.
  - It was the first physical-card-1 run; the split boundary was incidental.
  - The ROCm-internal mapping failure is unproven offline.
- **Fix.** Pack/unpack physical row images on the CPU and move them with linear copies
  (include/strata/core/hc_rows.hpp). Applied to the bench and to every engine HC host upload/readback path, REQ8
  copies included.
  - Padding, poisoned bench gaps, fused arithmetic and device-only pitched scratch copies are unchanged.
  - Upload-phase breadcrumbs added.
  - The builder archives previous outputs and stale markers, so a rerun needs no cleanup.
- **Checks.** Two consecutive compile-only builder runs passed (nice 19, ionice idle, -j4). CPU regressions with host
  rectangular transfers forbidden: 20 bench upload combinations, 48 real-pack and 48 promoted-F32 loader combinations.
- GPU confirmation is still pending (next slot).

## 12:19 second slot failure and fix (e0d081549)
- **Failure:** card 0, layer 24, pad 256 req8 1 upload-check. SDMA1 read faults on consecutive host pages (kernel log
  12:19:49), next to "runlist oversubscribed" (four slot builders on the GPUs).
- **Cause:** the linear-copy change still sent pageable std::vector memory to HIP. The runtime can SVM-register
  pageable pointers (HSA_USE_SVM, see strata-q38-svmfix), and reclaim invalidates them.
- **Fix:**
  - every HC host transfer (bench and engine) goes through persistent portable pinned staging, in exact <=1 MiB
    chunks, with stream completion before reuse/readback/free, and no pageable fallback;
  - padding is assembled in the pinned buffer;
  - `STRATA_HC_PIN_CHECK=1` validates pointer attributes and canaries per chunk;
  - slot benches and all window arms set HSA_USE_SVM=0 and the pin check.
- **Checks:**
  - host-only ASan/UBSan: 120 chunks, 487 attribute checks;
  - lint and readout fixtures pass;
  - the HIP compile that was already running when the hold arrived passed (12:34).
- **Next:** third slot (owner + hcpad) at the start of the next round; window HCPAD right after.

## Slot 3 result (14:28-14:53, coordinator): HCPAD dead
- GPU parity bitwise on both cards with pinned staging + HSA_USE_SVM=0. No fault.
- Real fused-read pad sweep (cold, both cards, mirrored):
  - BF16: best pad 256 B, score 0.990 vs pad 0 (-1%); T=1 44.4 us.
  - int8 REQ8=1 and 2: best pad 0 (no pad wins); T=1 28.6 us, T=3 34.2 us.
- The alias probe's -15..17% does not carry into the fused read. Window HCPAD was not run. Ledger: Strata main,
  "Slots 3 and 4".
- The pinned-staging host transfer path (include/strata/core/hc_rows.hpp, STRATA_HC_PIN_CHECK) is the useful
  leftover: it is the cure for the host-page fault family.
