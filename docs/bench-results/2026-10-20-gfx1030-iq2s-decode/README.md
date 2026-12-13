# IQ2_S / IQ3 decode expert kernels on Radeon PRO V620

IQ2_S gate/up at T=4: 84.4 -> 73.0 us on GPU 0. On two GPUs, greedy 126.8 -> 128.0 tok/s (+1.0%), sampled 115.8 -> 116.2 tok/s (+0.3%), copy 346.1 -> 352.7 tok/s (+1.9%).

Greedy and copy improved in both repeats. Sampled varied from 115.7 to 116.7 tok/s in the iq2 arm. Its small pooled gain is within that variation; two runs do not establish a clear sampled improvement. IQ3_S at T=1 regressed from 40.1 to 42.3 us. IQ3_XXS at T=1 was 38.6 -> 39.0 us.

Environment: two AMD Radeon PRO V620 cards, gfx1030, 36 CUs per card. AMD Ryzen 9 9950X, 32 CPU threads. Linux 7.3.0-rc6-2-cachyos-rc. ROCm 10.2.0, clang 24.0.0git. Measurements are from 2026-10-20.

Base revision: `e43d90f648620812a7e9ba17814424842428711d`. Worktree branch: `cx/iq2s-decode`.

The switch `STRATA_EXP_IQ2S=1` selects a separate HIP gate/up kernel for IQ2_S, IQ3_XXS, and IQ3_S on the existing `STRATA_EXP_MODE=8` route. The measured base also has `STRATA_EXPERT_DOWN_L=1` and `STRATA_TSUM=1`. Unset or `0` keeps the original kernel.

IQ2_S uses the three magnitudes 8, 25, and 43. Their selectors need two bits each. The new kernel stores the 1024 eight-value grid entries in 2048 bytes of shared memory, plus a 64-byte sign-selector table. The original codebook uses 8192 bytes. A native byte permutation forms signed weight bytes. IQ3 uses 16 nibble masks beside its positive grid. The kernel reads activations directly from global memory and applies each decoded weight to the group's token columns.

The lane-to-weight assignment, per-lane accumulation order, float scaling, 32-lane butterfly, and SwiGLU/q8_1 epilogue stay the same. The input pack is unchanged. The measured pack has 20 IQ2_S layers, 17 IQ3_XXS layers, 10 IQ3_S layers, and one IQ4_XS layer.

These are measurements on this box and this workload. The full table includes short-window regressions and the unchanged control formats. The switch remains opt-in.

Compiled resource use at n_embd=2560. Shared-memory totals include the original 11520-byte activation tile and the 1024-byte result tile. The new kernel allocates no dynamic shared memory. None of these kernels spills to scratch.

| Gate/up format | Base VGPRs | New VGPRs | Base shared bytes | New shared bytes |
|---|---:|---:|---:|---:|
| IQ2_S | 134 | 112 | 20736 | 3136 |
| IQ3_XXS | 132 | 113 | 13568 | 2112 |
| IQ3_S | 148 | 113 | 14592 | 3136 |

Across the four token-count branches, each new kernel has 160 static dot4 instructions versus 320 in the original. This is an instruction count, not a measured instruction rate. [Device metadata](device-resources.txt).

## Launches and fusion

One grouped IQ layer call has one gate/up launch and one down launch before and after. The captured graph reports `1/1/2` in all IQ rows. The K-quant controls report `2/1/3` before and after. These are expert-call counts, not whole decode-stage counts.

Gate/up, SwiGLU, and q8_1 quantization were already fused by mode 8. No additional launches are fused here. The new work changes the weight decode inside that existing launch.

## Parity

The selected kernel matches the saved original binary in all 240 lab cases. Both the q8_1 intermediate and the final down output match. There are no non-finite outputs. The cases cover ten format pairs, T=1..8, and three grouping plans. The final switch-off build also matches all 240 original cases.

Raw parity output: [original](hash-original.txt), [final opt-in](hash-final.txt), [final switch off](hash-final-off.txt). Each has 240 cases.

Every probe row below matches the required greedy text hash `2d3827caed25` and sampled text hash `130618deee8b`.

The five original fused gate/up functions have the same instruction bytes apart from relocated codebook-address constants. Their source bodies are unchanged. [Instruction comparison](default-instructions.txt).

## Lab

Microseconds per grouped layer call. Each result is the median of 50 timed launches after 20 warm launches. A graph has 24 layers with distinct weight allocations. GPU 0 runs the lab. Shapes at T=1..4 are unchanged. T=5..8 use a synthetic extension that shares five experts and adds five experts per extra token. The hash sweep also covers all-singleton and fully shared groups. The stream column is a plain 16-byte read of the same gate/up weight bytes.

| Format pair | T | Base gate/up | New gate/up | Base stream | Base down | New down | Base total | New total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ3_XXS/IQ4_NL | 1 | 38.6 | 39.0 | 31.4 | 27.9 | 27.9 | 65.9 | 65.7 |
| IQ3_XXS/IQ4_NL | 2 | 58.3 | 55.6 | 47.2 | 39.7 | 39.7 | 97.3 | 94.9 |
| IQ3_XXS/IQ4_NL | 3 | 73.6 | 66.6 | 58.8 | 48.7 | 48.7 | 121.7 | 115.2 |
| IQ3_XXS/IQ4_NL | 4 | 87.6 | 77.1 | 70.2 | 57.3 | 57.5 | 145.5 | 135.5 |
| IQ3_XXS/IQ4_NL | 5 | 98.0 | 87.0 | 81.8 | 66.8 | 67.4 | 166.6 | 154.3 |
| IQ3_XXS/IQ4_NL | 6 | 112.7 | 98.2 | 93.3 | 76.4 | 77.0 | 191.4 | 175.5 |
| IQ3_XXS/IQ4_NL | 7 | 127.1 | 109.6 | 104.8 | 86.1 | 86.9 | 216.6 | 197.5 |
| IQ3_XXS/IQ4_NL | 8 | 142.1 | 121.5 | 116.3 | 95.8 | 96.6 | 242.2 | 220.0 |
| IQ2_S/IQ4_NL | 1 | 36.7 | 33.9 | 27.4 | 27.9 | 27.9 | 64.0 | 60.8 |
| IQ2_S/IQ4_NL | 2 | 55.7 | 49.5 | 40.8 | 39.6 | 39.6 | 95.0 | 88.9 |
| IQ2_S/IQ4_NL | 3 | 70.9 | 61.6 | 50.5 | 48.7 | 48.7 | 119.1 | 111.4 |
| IQ2_S/IQ4_NL | 4 | 84.4 | 73.0 | 60.1 | 57.3 | 58.1 | 142.7 | 132.8 |
| IQ2_S/IQ4_NL | 5 | 95.1 | 81.1 | 69.8 | 67.0 | 67.7 | 163.6 | 152.4 |
| IQ2_S/IQ4_NL | 6 | 108.7 | 93.4 | 79.3 | 76.7 | 77.1 | 187.4 | 174.9 |
| IQ2_S/IQ4_NL | 7 | 123.1 | 105.5 | 89.0 | 86.3 | 86.9 | 212.1 | 197.1 |
| IQ2_S/IQ4_NL | 8 | 137.6 | 119.4 | 98.6 | 96.1 | 96.6 | 237.5 | 219.6 |
| IQ3_S/IQ4_NL | 1 | 40.1 | 42.3 | 33.9 | 27.8 | 27.7 | 67.4 | 69.1 |
| IQ3_S/IQ4_NL | 2 | 60.4 | 60.5 | 52.0 | 39.7 | 39.7 | 99.6 | 99.7 |
| IQ3_S/IQ4_NL | 3 | 75.6 | 71.8 | 65.0 | 48.7 | 48.7 | 124.3 | 120.6 |
| IQ3_S/IQ4_NL | 4 | 89.7 | 84.0 | 77.9 | 57.6 | 58.3 | 148.1 | 142.3 |
| IQ3_S/IQ4_NL | 5 | 100.9 | 96.1 | 90.7 | 67.3 | 67.7 | 168.8 | 163.5 |
| IQ3_S/IQ4_NL | 6 | 115.0 | 109.0 | 103.7 | 77.0 | 77.4 | 193.5 | 186.2 |
| IQ3_S/IQ4_NL | 7 | 130.0 | 121.9 | 116.6 | 86.5 | 87.0 | 218.0 | 208.9 |
| IQ3_S/IQ4_NL | 8 | 144.5 | 135.0 | 129.5 | 96.7 | 97.1 | 243.8 | 232.8 |
| IQ2_S/Q2_0 | 1 | 36.2 | 34.0 | 27.3 | 20.8 | 20.5 | 59.9 | 57.6 |
| IQ2_S/Q2_0 | 2 | 55.5 | 49.0 | 40.8 | 31.0 | 30.9 | 86.4 | 79.5 |
| IQ2_S/Q2_0 | 3 | 70.5 | 61.1 | 50.5 | 38.0 | 38.0 | 108.2 | 99.8 |
| IQ2_S/Q2_0 | 4 | 83.8 | 72.3 | 60.1 | 44.9 | 44.8 | 128.4 | 119.4 |
| IQ2_S/Q2_0 | 5 | 94.6 | 80.5 | 69.8 | 51.5 | 51.8 | 148.0 | 136.6 |
| IQ2_S/Q2_0 | 6 | 108.0 | 92.4 | 79.3 | 59.2 | 59.5 | 170.2 | 157.7 |
| IQ2_S/Q2_0 | 7 | 122.3 | 105.2 | 89.0 | 66.9 | 67.3 | 192.9 | 177.7 |
| IQ2_S/Q2_0 | 8 | 137.1 | 119.6 | 98.6 | 74.7 | 75.1 | 216.2 | 198.5 |
| IQ3_XXS/Q2_0 | 1 | 38.6 | 39.0 | 31.4 | 19.7 | 19.7 | 62.2 | 62.5 |
| IQ3_XXS/Q2_0 | 2 | 58.4 | 55.4 | 47.2 | 30.9 | 30.9 | 88.8 | 85.8 |
| IQ3_XXS/Q2_0 | 3 | 73.6 | 66.6 | 58.8 | 38.0 | 38.0 | 111.1 | 103.9 |
| IQ3_XXS/Q2_0 | 4 | 87.5 | 77.0 | 70.2 | 44.8 | 44.8 | 132.8 | 122.9 |
| IQ3_XXS/Q2_0 | 5 | 98.1 | 87.1 | 81.8 | 51.5 | 51.7 | 151.8 | 140.3 |
| IQ3_XXS/Q2_0 | 6 | 112.6 | 98.2 | 93.3 | 59.2 | 59.6 | 175.7 | 159.9 |
| IQ3_XXS/Q2_0 | 7 | 126.7 | 109.7 | 104.9 | 66.9 | 67.3 | 198.4 | 179.9 |
| IQ3_XXS/Q2_0 | 8 | 142.3 | 121.9 | 116.3 | 74.8 | 75.1 | 222.2 | 200.3 |
| IQ3_S/Q2_0 | 1 | 40.1 | 42.3 | 33.9 | 19.7 | 19.4 | 63.6 | 65.9 |
| IQ3_S/Q2_0 | 2 | 60.4 | 60.7 | 52.0 | 31.0 | 31.0 | 91.1 | 91.2 |
| IQ3_S/Q2_0 | 3 | 75.7 | 71.7 | 65.0 | 38.0 | 38.0 | 113.3 | 109.3 |
| IQ3_S/Q2_0 | 4 | 89.8 | 83.9 | 77.9 | 44.9 | 44.9 | 135.0 | 129.8 |
| IQ3_S/Q2_0 | 5 | 100.7 | 96.2 | 90.8 | 51.7 | 52.1 | 154.3 | 149.5 |
| IQ3_S/Q2_0 | 6 | 114.7 | 108.9 | 103.7 | 59.4 | 59.6 | 176.4 | 170.2 |
| IQ3_S/Q2_0 | 7 | 130.0 | 121.9 | 116.6 | 67.2 | 67.5 | 200.1 | 191.5 |
| IQ3_S/Q2_0 | 8 | 144.4 | 135.2 | 129.5 | 74.9 | 75.2 | 223.0 | 212.8 |
| IQ4_XS/IQ4_NL | 1 | 48.5 | 48.5 | 40.0 | 27.9 | 27.9 | 75.7 | 75.6 |
| IQ4_XS/IQ4_NL | 2 | 73.6 | 73.6 | 62.4 | 39.7 | 39.7 | 112.7 | 112.8 |
| IQ4_XS/IQ4_NL | 3 | 93.5 | 93.4 | 78.5 | 48.7 | 48.8 | 142.8 | 143.0 |
| IQ4_XS/IQ4_NL | 4 | 112.0 | 111.8 | 94.3 | 58.5 | 58.7 | 171.1 | 171.6 |
| IQ4_XS/IQ4_NL | 5 | 128.1 | 128.0 | 110.4 | 67.8 | 68.0 | 197.3 | 197.7 |
| IQ4_XS/IQ4_NL | 6 | 146.5 | 146.7 | 126.3 | 77.6 | 77.9 | 226.3 | 226.8 |
| IQ4_XS/IQ4_NL | 7 | 164.9 | 164.9 | 142.3 | 87.1 | 87.4 | 255.0 | 255.7 |
| IQ4_XS/IQ4_NL | 8 | 185.7 | 186.9 | 158.2 | 97.2 | 97.6 | 285.1 | 285.8 |
| Q4_K/Q5_1 | 1 | 46.6 | 46.6 | 41.9 | 35.2 | 35.2 | 80.9 | 80.9 |
| Q4_K/Q5_1 | 2 | 73.9 | 74.0 | 65.6 | 56.0 | 56.2 | 130.5 | 130.7 |
| Q4_K/Q5_1 | 3 | 97.0 | 97.1 | 82.6 | 76.5 | 76.6 | 174.6 | 175.0 |
| Q4_K/Q5_1 | 4 | 119.6 | 120.0 | 99.5 | 97.3 | 97.3 | 218.7 | 219.0 |
| Q4_K/Q5_1 | 5 | 144.3 | 144.7 | 116.5 | 119.7 | 120.0 | 264.7 | 265.5 |
| Q4_K/Q5_1 | 6 | 169.3 | 169.7 | 133.2 | 140.2 | 140.4 | 309.3 | 310.3 |
| Q4_K/Q5_1 | 7 | 193.7 | 193.9 | 150.2 | 160.7 | 161.0 | 355.1 | 355.3 |
| Q4_K/Q5_1 | 8 | 217.8 | 218.1 | 167.1 | 181.6 | 181.9 | 400.8 | 401.4 |
| Q4_K/Q8_0 | 1 | 46.6 | 46.7 | 41.9 | 43.7 | 43.7 | 89.4 | 89.5 |
| Q4_K/Q8_0 | 2 | 73.9 | 74.0 | 65.6 | 69.2 | 69.2 | 142.8 | 143.0 |
| Q4_K/Q8_0 | 3 | 97.1 | 97.1 | 82.6 | 90.7 | 90.9 | 188.7 | 188.9 |
| Q4_K/Q8_0 | 4 | 119.6 | 120.0 | 99.5 | 111.5 | 111.7 | 233.0 | 233.2 |
| Q4_K/Q8_0 | 5 | 144.4 | 144.9 | 116.5 | 131.4 | 131.7 | 276.6 | 276.5 |
| Q4_K/Q8_0 | 6 | 169.5 | 169.8 | 133.2 | 153.0 | 153.2 | 323.6 | 323.7 |
| Q4_K/Q8_0 | 7 | 193.7 | 193.9 | 150.2 | 175.2 | 175.3 | 370.7 | 371.3 |
| Q4_K/Q8_0 | 8 | 217.9 | 218.3 | 167.1 | 198.6 | 198.1 | 417.9 | 418.9 |
| Q5_K/Q8_0 | 1 | 54.2 | 54.2 | 49.4 | 43.6 | 43.6 | 97.0 | 97.0 |
| Q5_K/Q8_0 | 2 | 87.2 | 87.3 | 78.4 | 69.2 | 69.2 | 156.2 | 156.3 |
| Q5_K/Q8_0 | 3 | 114.5 | 114.6 | 99.2 | 90.7 | 90.8 | 206.4 | 206.6 |
| Q5_K/Q8_0 | 4 | 143.1 | 143.6 | 119.7 | 111.5 | 111.6 | 255.6 | 255.9 |
| Q5_K/Q8_0 | 5 | 171.2 | 171.4 | 140.5 | 131.3 | 131.5 | 303.2 | 303.4 |
| Q5_K/Q8_0 | 6 | 200.1 | 200.3 | 161.0 | 152.8 | 153.2 | 354.9 | 355.4 |
| Q5_K/Q8_0 | 7 | 229.0 | 229.4 | 181.7 | 175.1 | 175.3 | 406.2 | 407.4 |
| Q5_K/Q8_0 | 8 | 257.2 | 257.6 | 202.3 | 197.9 | 198.1 | 457.4 | 458.7 |

Raw results: [base](lab-original.txt), [selected kernel](lab-final.txt).

## End to end

The IQ3_S pack uses two GPUs with a 24/24 layer split. The configs are copied from `strata-sync/ab/base.json`. The executable, working directory, and log paths point to this worktree. The iq2 arm adds `STRATA_EXP_IQ2S=1`. The questions, sampling seed, warm request, and token limits are those of `tools/decode_probe.py`.

The formal comparison uses one frozen final binary in this order: `base-2, iq2-1, base-3, iq2-2`. `base-1` is an earlier calibration run. It is retained below and excluded from the headline comparison. Source and binary hashes were checked before and after the formal runs.

The headline rates pool generated tokens over elapsed decode seconds across both repeats. The preset uses `--spec 8 --spec-min-p 0.7 --mtp-max-t 3 --pipeline-windows 2`, int8 KV, and the supplied night switches. [Exact base config](base-config.json), [exact iq2 config](iq2-config.json). Paths in these files are local to this box.

| Run | Greedy | Sampled | Copy | Prompt |
|---|---:|---:|---:|---:|
| base-1 | 126.7 | 115.8 | 346.3 | 1806.7 |
| base-2 | 126.8 | 115.8 | 346.4 | 1796.6 |
| iq2-1 | 128.0 | 115.7 | 352.6 | 1755.7 |
| base-3 | 126.8 | 115.8 | 345.9 | 1794.5 |
| iq2-2 | 128.0 | 116.7 | 352.9 | 1791.5 |

Every run follows this command, with the arm and run name changed:

```sh
cd "$W"
flock /tmp/strata-gpu.lock timeout --signal=INT --kill-after=10s 570s python3 tools/decode_probe.py cx/base.json base-2 --warm --out cx/probe > cx/probe-base-2.log 2>&1 &
wait "$!"
```

All probe rows are retained, including any exploratory or failed rows. `T0` is greedy. `T1` is sampled. Rates are tok/s.

```text
base-1                                       | T0  166.1  105.6  104.6 pooled  126.7 kept 80% gen 400/260/202 sha 2d3827caed25 | T1  161.2   95.1  100.0 pooled  115.8 kept 77% gen 320/273/196 sha 130618deee8b | prompt 3197 tok  1806.7 | copy  346.3 gen 400 kept 98% | serial n
base-2                                       | T0  166.3  105.6  104.6 pooled  126.8 kept 80% gen 400/260/202 sha 2d3827caed25 | T1  161.3   95.1  100.0 pooled  115.8 kept 77% gen 320/273/196 sha 130618deee8b | prompt 3197 tok  1796.6 | copy  346.4 gen 400 kept 98% | serial n
iq2-1                                        | T0  168.0  106.5  105.7 pooled  128.0 kept 80% gen 400/260/202 sha 2d3827caed25 | T1  159.6   95.1  100.8 pooled  115.7 kept 76% gen 320/273/196 sha 130618deee8b | prompt 3197 tok  1755.7 | copy  352.6 gen 400 kept 98% | serial n
base-3                                       | T0  166.4  105.5  104.6 pooled  126.8 kept 80% gen 400/260/202 sha 2d3827caed25 | T1  161.3   95.2  100.0 pooled  115.8 kept 77% gen 320/273/196 sha 130618deee8b | prompt 3197 tok  1794.5 | copy  345.9 gen 400 kept 98% | serial n
iq2-2                                        | T0  168.0  106.6  105.6 pooled  128.0 kept 80% gen 400/260/202 sha 2d3827caed25 | T1  162.9   95.7  100.9 pooled  116.7 kept 76% gen 320/273/196 sha 130618deee8b | prompt 3197 tok  1791.5 | copy  352.9 gen 400 kept 98% | serial n
```

[Raw probe rows](probe-rows.txt). Each run also has a JSON file with its per-question results.

## Unshipped prototypes

All prototype builds completed. A zero process exit is separate from bitwise parity. The final code does not use the single-entry old-dot hybrid. Its exact cause of bit differences was not isolated. Variant v8 was not timed because its hash comparison failed.

| Variant | IQ2_S T4 | IQ3_XXS T4 | IQ3_S T4 | Final-output mismatches | q8 intermediate mismatches |
|---|---:|---:|---:|---:|---:|
| [v1](prototype-v1.patch) | 83.5 | 83.8 | 90.7 | 0 | 0 |
| [v2](prototype-v2.patch) | 81.3 | 83.8 | 86.7 | 0 | 0 |
| [v3](prototype-v3.patch) | 77.3 | 79.6 | 86.7 | 0 | 0 |
| [v4](prototype-v4.patch) | 75.1 | 79.6 | 86.6 | 0 | 0 |
| [v5](prototype-v5.patch) | 73.7 | 77.2 | 83.9 | 0 | 0 |
| [v6](prototype-v6.patch) | 77.0 | 79.3 | 88.2 | 2 | 11 |
| [v7](prototype-v7.patch) | 72.5 | 76.9 | 83.6 | 1 | 6 |
| [v8](prototype-v8.patch) | - | - | - | 1 | 6 |

Times are gate/up microseconds for the IQ4_NL-down pair on GPU 0. Each mismatch column counts cases out of 240. All patches above are against the base revision. Apply them with `git apply --unidiff-zero`.

- v1: Signed weights; full IQ3 sign-mask tables.
- v2: 16-entry sign masks for IQ2_S and IQ3_S.
- v3: IQ2 byte permutations; 16-entry masks for both IQ3 formats.
- v4: Packed IQ2 selector grid; activations in shared memory.
- v5: Full IQ2 selector grid; direct activation reads.
- v6: Original dot for single-entry groups; shared activations.
- v7: Packed IQ2 grid; single-entry IQ3 old dot; direct activation reads.
- v8: Two temporary dot results in the single-entry IQ3 path.

Raw timings and hashes are retained as `lab-vN.txt` and `hash-vN.txt`. The final uniform decode path combines the packed IQ2 lookup with direct activation reads. It uses the signed split decoder for every entry count.

## Build

The final build used the same configuration as the base build. [Final build output](build-final.txt).

```sh
W=/home/ronald_rump/inbox/agents/strata-cx-iq2d
flock /tmp/strata-gpu.lock timeout 590s cmake -S "$W" -B "$W/build-hip" -G Ninja -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_C_COMPILER=/opt/rocm/bin/amdclang -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ \
 -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++ -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
 -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_PREFIX_PATH=/opt/rocm -DSTRATA_ENABLE_HIP=ON \
 -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_GGML_DIR="$W/third_party/llama.cpp" -DSTRATA_MMQ_KQUANTS=ON \
 -DSTRATA_MMQ_WIDE_LDS=OFF -DSTRATA_ORCA_Q4KS_MMQ=ON -DSTRATA_PREFILL_MMQ=ON \
 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON > cx/configure.log 2>&1 &
wait "$!"
flock /tmp/strata-gpu.lock timeout 570s env CCACHE_DIR="$W/cx/ccache" nice -n 10 \
 cmake --build "$W/build-hip" -j16 > cx/build-final.log 2>&1 &
wait "$!"
```

The lab commands were separate locked background jobs:

```sh
flock /tmp/strata-gpu.lock timeout 570s env STRATA_EXP_MODE=8 STRATA_EXPERT_DOWN_L=1 STRATA_TSUM=1 STRATA_EXP_IQ2S=0 build-hip/hip_decode_expert_lab --hash > cx/hash-final-off.log 2>&1 &
wait "$!"
flock /tmp/strata-gpu.lock timeout 570s env STRATA_EXP_MODE=8 STRATA_EXPERT_DOWN_L=1 STRATA_TSUM=1 STRATA_EXP_IQ2S=1 build-hip/hip_decode_expert_lab --hash > cx/hash-final.log 2>&1 &
wait "$!"
flock /tmp/strata-gpu.lock timeout 570s env STRATA_EXP_MODE=8 STRATA_EXPERT_DOWN_L=1 STRATA_TSUM=1 STRATA_EXP_IQ2S=1 build-hip/hip_decode_expert_lab > cx/lab-final.log 2>&1 &
wait "$!"
```

## Validation and limits

Failed: prototype variants v6, v7 and v8 did not preserve every output bit. They are not in the selected kernel. Their mismatch counts and raw outputs are above.

Passed: the final full HIP Release build for gfx1030. Passed: the final opt-in and switch-off lab hashes. Passed: the alternating two-GPU probes shown above. All builds and GPU runs held `/tmp/strata-gpu.lock`. Commands ran in the background. Each command had a limit below ten minutes after acquiring the lock. Queue time is excluded from that limit.

Not run: CUDA and SYCL builds or execution, other HIP architectures, Windows, other model packs, long-context stress, or other GPU splits. New implementation and dispatch code are guarded by `__HIPCC__`. The separate SYCL source is unchanged. Real-model intermediate tensors were not copied back for a memcmp. The end-to-end checks compare generated text hashes.

The requested standing-rules file `/home/ronald_rump/inbox/agents/RULES.md` was absent. No subagents were used. No push or GitHub posts were made.

The lab uses synthetic blobs at n_embd=2560 and n_ff=640. Gate/up, down, and total timings use separate graphs. Stream results include device caches. Copy text and the long-prompt answer are not separately hashed by the probe. The recorded probe hash checks cover the greedy and sampled chat questions.

Checksum files contain paths relative to the worktree root: [source](final-source.sha256), [binary](final-binary.sha256).
