# dsv41 matmul kernels on gfx1030 (lane dsv41-mm, 2026-11-07)

Box: yoda, 2x Radeon PRO V620 (gfx1030, mp 36), ROCm 10.3, rocBLAS 5.8.0.565c4c74. Pack: deepseek-v4.1-flash-ista-das-coder
(mixed IQ1_M / IQ2_XXS / IQ2_XS experts, Q5_K dense, Q8_0 wq_a / wkv, Q5_K head). Live config's args (`--tp 2`, which runs as a
2-stage layer split, DSpark auto).  All binaries are this worktree's `build-dsv41/strata-dsv41` at the named commit.

Status: IN PROGRESS. Sections fill in as measurements land.

## Where a prompt's GPU time goes today (baseline, 1K tokens)

rocprofv3 `--kernel-trace --stats` of the one-shot run (`--ids` 1024 tokens of src/dsv41 source, both cards summed, 8.24 s of
kernels for a 9.35 s prompt):

| kernel family | ms | share |
|---|---:|---:|
| routed-expert prompt tiles `set_kernel` (F32 FMA tiles: IQ1_M 1828, IQ2_XXS 1289, IQ2_XS 559) | 3676 | 45% |
| rocBLAS HSS fallback `Cijk_..._HSS_..._MT64x32x8` (the dense chunk GEMMs, FP16 in / FP32 out) | 1895 | 23% |
| light expert kernels (experts of <= 16 rows) | ~1000 | 12% |
| `sparse_attn_packed_kernel<8>` | 942 | 11% |
| Q5_K dequant to FP16 for the GEMMs (`dq_rows_kernel2<13>`) | 160 | 2% |
| rest | ~570 | 7% |

So at 1K tokens the expert tiles are the biggest piece, then the dense GEMM. Step 3 (expert tiles) matters more than step 1 at this
size; step 1 grows with prompt length. At 8K tokens (53.4 s of kernels for a 55.0 s prompt): expert tiles 21.8 s (41%), HSS GEMM
15.4 s (29%), `sparse_attn_packed_kernel` 10.4 s (19%), Q5_K dequant 1.2 s, `moe_combine` 1.0 s.

## 1. Prompt dense GEMM: rocBLAS FP16 in / FP16 out at a tuned solution (commit 9f096cd1b + table)

`gemm()` (ds4_model.cu) dequantizes each weight to FP16 and called hipBLAS GemmEx FP16 in / FP32 out. On gfx1030 rocBLAS has no
tuned kernel for that type pair: it runs a fallback tile at 5.6-9 TFLOPS. New: `src/dsv41/ds4_hgemm.cu` runs the same product
FP16 in / FP16 out (FP32 accumulate) through `rocblas_gemm_ex` at a per-shape solution index, writes the FP16 result at the start of
each FP32 row of y and widens it in place (the main engine's `widen_rows_f16`). The solution table: `tools/hip/tune_rocblas` over
the 130 (T, N, K, ldy) cases `gemm()` issues for this pack (`tools/hip/dsv41-gemm-shapes.txt`), 91 rows with a solution, built in
(`src/dsv41/ds4_hgemm_gfx1030.inc`, used only for gfx1030 + this rocBLAS build; `DS4_ROCBLAS_TUNING=file` loads another).
`DS4_RDNA2_GEMM=0` restores the old call. Not the head (N > 65536 stays FP32 out). Output-changing: one FP16 rounding of every
output (<= 2^-11 relative); quality check below.

Microbench (`gemm_bench.cpp`, GPU 0, ms per call, the engine's exact call convention):

| shape | T | N | K | ldy | HS ms (today) | HH default ms | HH best ms | SGEMM ms | HS TF | HH best TF | SGEMM TF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wq_b piece | 256 | 6528 | 1280 | 32768 | 0.474 | 0.153 | 0.140 | 0.246 | 9.0 | 30.5 | 17.4 |
| wq_b full | 256 | 32768 | 1280 | 32768 | 2.558 | 5.243 | 0.642 | 18.524 | 8.4 | 33.4 | 1.2 |
| wo_a | 256 | 1024 | 4096 | 8192 | 0.384 | 0.610 | 0.115 | 0.320 | 5.6 | 18.7 | 6.7 |
| wo_b piece | 256 | 1024 | 8192 | 5120 | 0.635 | 0.571 | 0.208 | 0.555 | 6.8 | 20.7 | 7.7 |
| ix wq_b | 96 | 4096 | 1280 | 4096 | 0.171 | 0.078 | 0.069 | 0.128 | 5.9 | 14.6 | 7.9 |
| wq_a | 1024 | 1280 | 5120 | 1280 | 1.863 | 0.574 | 0.478 | 0.944 | 7.2 | 28.1 | 14.2 |
| wkv | 1024 | 512 | 5120 | 512 | 0.809 | 0.855 | 0.212 | 0.353 | 6.6 | 25.4 | 15.2 |
| s1 piece | 1024 | 1536 | 5120 | 2304 | 2.144 | 0.580 | 0.541 | 1.104 | 7.5 | 29.8 | 14.6 |
| s2 piece | 1024 | 3584 | 2304 | 5120 | 2.275 | 0.651 | 0.541 | 1.091 | 7.4 | 31.3 | 15.5 |
| wq_a | 8192 | 1280 | 5120 | 1280 | 16.147 | 3.418 | 3.312 | 5.502 | 6.6 | 32.4 | 19.5 |
| s1 piece | 8192 | 1536 | 5120 | 2304 | 19.643 | 4.224 | 4.171 | 6.634 | 6.6 | 30.9 | 19.4 |
| s2 piece | 8192 | 3584 | 2304 | 5120 | 17.774 | 6.012 | 4.298 | 6.885 | 7.6 | 31.5 | 19.6 |
| wo_b full | 1024 | 5120 | 8192 | 5120 | 13.304 | 3.024 | 3.007 | 4.915 | 6.5 | 28.6 | 17.5 |

HH at the best solution is the fastest route on every shape (SGEMM never wins), so there is no per-shape SGEMM pick. rocBLAS's
own HH pick is worse than today's HS on several shapes (wq_b full, wo_a, wkv at 1K), which is why the table is needed.

Engine, one-shot `--ids` run on the live args (`prompt.sh`), prompt read:

| build | 1K tokens | 8K tokens |
|---|---:|---:|
| base (02b78edc3) | 9350 ms, 109.5 tok/s | 55225 ms, 148.3 tok/s |
| HH + tuned table (bin-hh, `DS4_ROCBLAS_TUNING`) | 8152 ms, 125.6 tok/s (+15%) | 44723 ms, 183.2 tok/s (+24%) |

Range check (`DS4_F16_RANGE=1`, 8K prompt): 13251 + 13368 FP16-out GEMMs on the two cards, largest |y| 224.2 (card 0, layers
0-18) and 2886.0 (card 1, layers 19-39), 0 outputs past 65504 or not finite: 22x headroom. GPU kernel time of the 1K prompt
8.24 -> 7.01 s; the HH kernels are ~0.5 s of it where HSS was 1.9 s (rocprofv3).

## 3. Prompt expert tiles on v_dot4 (commit e1ae79ec6, TM=1 variant later)

`set_q8_kernel<T, GATE_UP, TM>` (ds4_iq.cu): the gfx103x replacement for the WMMA tiles. Activations int8 with an F32 scale a 32
values (`q8_rows_kernel`, the light sets' and the decode path's rounding, into the light sets' scratch), weights as their
`decode<T>` int8 codes in LDS, each 32-value product an exact `v_dot4_i32_i8` sum scaled as `sub_dot<T>` scales it. Block 256
threads, 16 TM rows x 64 outputs (gate and up together), 4 sub-blocks a K step. Any non-K-quant low-bit type (IQ1_M, IQ2_XXS,
IQ2_XS, ...). gfx103x only by default (`DS4_Q8_TILES=0` off, `=all` any HIP device without matrix-core tiles). The light kernels keep
the experts of <= 16 rows (faster at 8 rows, equal at 16). Output-changing against the F32 FMA tiles: the activations are rounded to
int8 the way decode rounds them.

Microbench (`ds4_mm_bench --only sets`, 32 real experts of the layer, R rows each, gate/up + down, GPU 0):

| set | experts x rows | F32 tiles ms | TFLOPS | int8 tiles ms | TFLOPS | speedup | h rel L2 | y rel L2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| L0 IQ1_M | 32 x 24 | 16.73 | 3.2 | 3.37 | 16.1 | 4.96x | 7.3e-03 | 1.2e-02 |
| L0 IQ1_M | 32 x 48 | 17.48 | 6.2 | 5.59 | 19.4 | 3.13x | 7.3e-03 | 1.2e-02 |
| L0 IQ1_M | 32 x 128 | 35.98 | 8.1 | 11.55 | 25.1 | 3.12x | 7.3e-03 | 1.2e-02 |
| L0 IQ1_M | 32 x 256 | 74.42 | 7.8 | 22.86 | 25.4 | 3.26x | 7.3e-03 | 1.2e-02 |
| L39 IQ2_XS | 32 x 24 | 16.78 | 3.2 | 3.56 | 15.3 | 4.72x | 7.5e-03 | 1.1e-02 |
| L39 IQ2_XS | 32 x 128 | 36.06 | 8.0 | 11.86 | 24.4 | 3.04x | 7.4e-03 | 1.1e-02 |
| L39 IQ2_XS | 32 x 256 | 74.43 | 7.8 | 23.48 | 24.7 | 3.17x | 7.4e-03 | 1.1e-02 |
| L25 IQ2_XXS | 32 x 24 | 16.83 | 3.2 | 3.51 | 15.5 | 4.80x | 7.7e-03 | 1.2e-02 |
| L25 IQ2_XXS | 32 x 128 | 36.09 | 8.0 | 11.83 | 24.5 | 3.05x | 7.7e-03 | 1.2e-02 |
| L25 IQ2_XXS | 32 x 256 | 74.44 | 7.8 | 23.43 | 24.7 | 3.18x | 7.6e-03 | 1.2e-02 |

(rel L2 against the F32 tiles' outputs: the int8 rounding of the activations; the light path, which already rounds to int8, matches
the int8 tiles to 1e-5 at 8 and 16 rows.)

Engine, one-shot prompt read (`prompt.sh`, live args), bin-new = HH + int8 tiles + mv2, table via `DS4_ROCBLAS_TUNING`:

| build | 1K tokens | 8K tokens |
|---|---:|---:|
| base (02b78edc3) | 9350 ms, 109.5 tok/s | 55225 ms, 148.3 tok/s |
| HH + table (step 1 only) | 8152 ms, 125.6 tok/s | 44723 ms, 183.2 tok/s |
| HH + table + int8 tiles + mv2 (e1ae79ec6) | 5662 ms, 180.8 tok/s (+65%) | 30138 ms, 271.8 tok/s (+83%) |

## Incident: the pack's expert-profile.bin was updated by my runs

My one-shot `--ids` runs (06:05-07:10) did not pass `--profile-readonly`, so each run wrote its routing counts back into
`/home/ronald_rump/Strata-data/packs/deepseek-v4.1-flash-ista-das-coder/expert-profile.bin` (33 KB of counts; mtime 07:10:50). That is
the engine's default (the lane bench `run.sh` and the live server do the same on every run), but it is a shared input of the other
lanes' measurements, and I have no copy of the file before my first run. It also made my first KL check invalid (expert placement
moved between runs: base vs the new build with every switch off was not bit-identical). From 07:15 every run of mine passes
`--profile-readonly`.
