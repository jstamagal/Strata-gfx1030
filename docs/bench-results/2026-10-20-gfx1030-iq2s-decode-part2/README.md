# Part 2: small IQ3 calls and Q2_0 down

Base commit: `5b4aa67ea5adf792aa7c84aadc5fb5f932964759`. Branch: `cx/iq2s-decode`. Same worktree, hardware, pack, toolchain and benchmark method as [Part 1](../2026-10-20-gfx1030-iq2s-decode/README.md). Measurements: 2026-10-20. Two AMD Radeon PRO V620 cards, gfx1030; GPU 0 for the lab and both GPUs for model probes.

## Result

IQ3_S gate/up T=1 is restored from 42.3 to 40.1 us. T=2 is 60.5 -> 60.4 us. IQ3_XXS T=1 is 39.0 -> 38.6 us.

The new opt-in `STRATA_EXP_DOWN=1` improves Q2_0 down at every measured T=1–8. Behind IQ2_S: T=1 20.1 -> 12.8 us, T=4 44.8 -> 40.7 us, T=8 74.8 -> 66.3 us. The full table includes every format pair.

End-to-end pooled rates across the two repeats per arm:

Greedy: 127.9 -> 128.0 tok/s (+0.09%).
Sampled: 116.5 -> 116.7 tok/s (+0.23%).
Copy: 352.6 -> 353.0 tok/s (+0.10%).

These changes are very small. The lab gain is clear, but two repeats do not establish a meaningful end-to-end speedup. Prompt throughput also varies between repeats. No larger end-to-end gain is claimed.

## Gate/up selection

Under `STRATA_EXP_IQ2S=1`, IQ3_XXS uses the original fused kernel for capacity <= 10 entries. IQ3_S does so for capacity <= 20 entries. This pack routes ten experts per token, so those are T=1 and T=1–2. Capacity counts entries; it is not a general token-count API. Larger calls keep the Part 1 kernel. IQ2_S stays on the Part 1 kernel at every measured T. The entire original kernel is selected, including its original arithmetic.

## Down kernel

`STRATA_EXP_DOWN=1` selects the new HIP Q2_0 down kernel for n_embd=2560 and n_ff=640. The measured base has `STRATA_EXP_MODE=8`, `STRATA_EXP_IQ2S=1`, `STRATA_EXPERT_DOWN_L=1`, and `STRATA_TSUM=1`. Unset or 0 keeps the existing down dispatch. Calls with a reduced group grid keep the existing route. IQ4_NL and the K-quant controls are unchanged.

A 256-entry shared table expands four two-bit weights to four signed bytes. Each 16-bit packed word takes two lookups. Activations are read directly from global memory. Weight scaling, integer dot products, the per-lane summation order, and the transposed XOR butterfly keep the original operations.

Q2_0 has the widest down gap among this pack's two down formats. Behind IQ2_S at T=4, baseline down is 44.8 us versus a 30.9 us streaming result. At T=8 it is 74.8 versus 47.8 us. The stream test reads the same bytes with 16-byte loads. It is a measured reference, not a guaranteed floor; the small T=1 Q2_0 working set benefits from cache.

## Launches and fusion

All IQ format pairs retain one gate/up launch, one down launch, two total per grouped layer call. K-quant controls retain 2/1/3. No additional launches were fused. Mode 8 already fused gate/up, SwiGLU and q8 quantization.

## Candidate choice and resources

The first candidate used four rows per warp and initialized the lookup table before the empty-group return. The selected candidate uses eight rows per warp, returns empty groups before table initialization, and removes unused generic template branches. Both passed all 240 hashes.

The four-row candidate was faster at T=1. The selected version wins against the baseline at every T and is faster at the longer windows. These are separate runs, not an isolated ablation of row count. The final switch uses one down kernel at every T.

Q2_0 down behind IQ2_S, us per layer call:

| T | Baseline | Four-row candidate | Selected eight-row candidate |
|---:|---:|---:|---:|
| 1 | 20.1 | 12.2 | 12.8 |
| 2 | 30.9 | 27.9 | 27.9 |
| 3 | 38.0 | 35.2 | 34.5 |
| 4 | 44.8 | 41.4 | 40.7 |
| 5 | 51.7 | 48.1 | 47.3 |
| 6 | 59.2 | 55.6 | 53.0 |
| 7 | 67.1 | 62.6 | 59.7 |
| 8 | 74.8 | 69.7 | 66.3 |

Full candidate logs: [four-row timings](p2-lab-v1.txt), [four-row hashes](p2-hash-v1.txt), [eight-row timings](p2-lab-v2.txt).

Compiled resources on gfx1030:

| Q2_0 down kernel | VGPRs | Shared bytes | Scratch bytes | Blocks per group |
|---|---:|---:|---:|---:|
| Existing DOWN_L | 95 | 2880 | 0 | 80 |
| Selected | 155 | 1024 | 0 | 40 |

The kernel uses more registers but fewer blocks and shared bytes. [Compiler metadata](p2-resources.txt). No launch is removed.

At T=4 the measured gap to the streaming result shrinks from 13.9 to 9.8 us. At T=8 it shrinks from 27.0 to 18.5 us. About 30% of that gap is closed; the remaining gap is not solved.

Unchanged IQ4_NL control timings vary by up to 0.8 us across these sweeps despite byte-identical kernel instructions. The small IQ3_S T=2 timing difference is at that scale; the dispatch now selects the original kernel there. Larger Q2_0 gains are present across all three gate/up partners.

## Parity

All 240 cases match the original q8 intermediate and final down output bit for bit. This holds for the fresh prior-commit baseline, the selected new kernel, and the final build with both opt-in switches off. No non-finite outputs. Cases cover ten format pairs, T=1–8 and three grouping plans: the normal synthetic shape, all singleton groups, and fully shared groups.

CPU check: all 65,536 possible packed Q2_0 16-bit words expand to the same bytes as the original decoder. The original fused gate/up kernels, Part 1 kernels, and DOWN_L kernels have identical instruction bytes to the prior commit. [Instruction comparison](p2-default-instructions.txt).

Raw hashes (each has 240 cases): [original](hash-original.txt), [fresh baseline](p2-hash-before.txt), [selected](p2-hash-v2.txt), [switches off](p2-hash-off.txt).

## Per-layer lab results

Microseconds per grouped layer call. Same lab as Part 1: 24 distinct layer weight allocations, 20 warm launches, median of 50 timed launches. Every T=1–8 row is below. Before uses commit 5b4aa67e with IQ2S enabled. After includes both the gate/up fallback and new down kernel. Controls are retained. GU is gate/up; DS is the baseline down streaming result.

| Format pair | T | GU before | GU after | Down before | Down after | DS | Total before | Total after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ3_XXS/IQ4_NL | 1 | 39.0 | 38.6 | 27.8 | 27.8 | 25.1 | 65.7 | 65.9 |
| IQ3_XXS/IQ4_NL | 2 | 55.6 | 55.7 | 39.6 | 39.7 | 36.9 | 94.8 | 94.8 |
| IQ3_XXS/IQ4_NL | 3 | 66.6 | 66.6 | 48.7 | 48.7 | 45.3 | 115.0 | 115.5 |
| IQ3_XXS/IQ4_NL | 4 | 77.1 | 77.1 | 57.4 | 58.2 | 53.8 | 135.0 | 135.8 |
| IQ3_XXS/IQ4_NL | 5 | 87.0 | 87.0 | 67.0 | 67.7 | 62.2 | 153.9 | 154.6 |
| IQ3_XXS/IQ4_NL | 6 | 98.2 | 98.2 | 76.7 | 77.4 | 70.7 | 175.1 | 176.0 |
| IQ3_XXS/IQ4_NL | 7 | 109.5 | 109.6 | 86.4 | 87.1 | 79.1 | 196.8 | 198.0 |
| IQ3_XXS/IQ4_NL | 8 | 121.6 | 121.9 | 96.2 | 97.0 | 87.6 | 219.6 | 220.8 |
| IQ2_S/IQ4_NL | 1 | 33.9 | 33.9 | 27.9 | 27.9 | 25.2 | 60.7 | 60.7 |
| IQ2_S/IQ4_NL | 2 | 49.5 | 49.5 | 39.6 | 39.6 | 36.8 | 88.7 | 89.1 |
| IQ2_S/IQ4_NL | 3 | 61.6 | 61.6 | 48.7 | 48.7 | 45.3 | 111.2 | 111.7 |
| IQ2_S/IQ4_NL | 4 | 73.0 | 73.0 | 57.7 | 58.4 | 53.8 | 132.5 | 133.3 |
| IQ2_S/IQ4_NL | 5 | 81.1 | 81.1 | 67.2 | 67.7 | 62.2 | 151.5 | 152.5 |
| IQ2_S/IQ4_NL | 6 | 93.3 | 93.4 | 76.9 | 77.4 | 70.7 | 174.2 | 175.5 |
| IQ2_S/IQ4_NL | 7 | 104.8 | 106.2 | 86.4 | 87.1 | 79.1 | 196.3 | 198.0 |
| IQ2_S/IQ4_NL | 8 | 118.3 | 120.1 | 96.5 | 96.9 | 87.6 | 219.2 | 220.7 |
| IQ3_S/IQ4_NL | 1 | 42.3 | 40.1 | 27.8 | 27.8 | 25.1 | 69.1 | 67.3 |
| IQ3_S/IQ4_NL | 2 | 60.5 | 60.4 | 39.7 | 39.7 | 36.8 | 99.7 | 99.7 |
| IQ3_S/IQ4_NL | 3 | 71.8 | 71.8 | 48.7 | 48.7 | 45.3 | 120.4 | 120.8 |
| IQ3_S/IQ4_NL | 4 | 84.0 | 84.0 | 57.8 | 58.5 | 53.8 | 142.0 | 142.5 |
| IQ3_S/IQ4_NL | 5 | 96.1 | 96.1 | 67.4 | 67.9 | 62.2 | 163.4 | 163.9 |
| IQ3_S/IQ4_NL | 6 | 108.9 | 109.0 | 77.2 | 77.7 | 70.7 | 186.0 | 186.5 |
| IQ3_S/IQ4_NL | 7 | 121.9 | 122.0 | 86.9 | 87.4 | 79.1 | 208.8 | 209.4 |
| IQ3_S/IQ4_NL | 8 | 134.8 | 135.0 | 96.7 | 97.2 | 87.5 | 231.9 | 233.0 |
| IQ2_S/Q2_0 | 1 | 33.9 | 33.9 | 20.1 | 12.8 | 6.1 | 57.6 | 50.5 |
| IQ2_S/Q2_0 | 2 | 49.0 | 49.0 | 30.9 | 27.9 | 23.7 | 79.5 | 76.4 |
| IQ2_S/Q2_0 | 3 | 61.1 | 61.1 | 38.0 | 34.5 | 26.7 | 99.4 | 95.1 |
| IQ2_S/Q2_0 | 4 | 72.3 | 72.3 | 44.8 | 40.7 | 30.9 | 119.2 | 114.0 |
| IQ2_S/Q2_0 | 5 | 80.5 | 80.5 | 51.7 | 47.3 | 35.1 | 136.4 | 130.7 |
| IQ2_S/Q2_0 | 6 | 92.3 | 92.4 | 59.2 | 53.0 | 39.3 | 156.8 | 149.5 |
| IQ2_S/Q2_0 | 7 | 104.2 | 105.6 | 67.1 | 59.7 | 43.6 | 177.1 | 168.6 |
| IQ2_S/Q2_0 | 8 | 118.4 | 120.2 | 74.8 | 66.3 | 47.8 | 197.8 | 188.2 |
| IQ3_XXS/Q2_0 | 1 | 39.0 | 38.6 | 22.6 | 12.8 | 5.9 | 62.6 | 55.2 |
| IQ3_XXS/Q2_0 | 2 | 55.3 | 55.3 | 31.0 | 27.9 | 23.7 | 85.8 | 82.9 |
| IQ3_XXS/Q2_0 | 3 | 66.6 | 66.5 | 38.0 | 34.6 | 26.7 | 104.0 | 100.5 |
| IQ3_XXS/Q2_0 | 4 | 77.1 | 77.0 | 44.9 | 40.8 | 30.9 | 122.6 | 117.6 |
| IQ3_XXS/Q2_0 | 5 | 87.0 | 87.0 | 51.5 | 47.4 | 35.1 | 140.1 | 134.8 |
| IQ3_XXS/Q2_0 | 6 | 98.2 | 98.2 | 59.3 | 53.2 | 39.3 | 159.4 | 152.6 |
| IQ3_XXS/Q2_0 | 7 | 109.7 | 109.7 | 67.1 | 59.9 | 43.6 | 179.5 | 171.8 |
| IQ3_XXS/Q2_0 | 8 | 121.7 | 122.0 | 74.9 | 66.5 | 47.8 | 199.6 | 190.6 |
| IQ3_S/Q2_0 | 1 | 42.3 | 40.1 | 19.3 | 12.8 | 5.8 | 65.9 | 56.7 |
| IQ3_S/Q2_0 | 2 | 60.6 | 60.4 | 31.0 | 28.0 | 23.7 | 91.2 | 88.0 |
| IQ3_S/Q2_0 | 3 | 71.7 | 71.7 | 38.0 | 34.6 | 26.7 | 109.3 | 105.7 |
| IQ3_S/Q2_0 | 4 | 83.9 | 83.9 | 44.9 | 40.8 | 30.9 | 129.5 | 124.7 |
| IQ3_S/Q2_0 | 5 | 96.2 | 96.2 | 51.8 | 47.5 | 35.1 | 149.2 | 144.1 |
| IQ3_S/Q2_0 | 6 | 108.9 | 109.0 | 59.5 | 53.2 | 39.3 | 169.9 | 163.2 |
| IQ3_S/Q2_0 | 7 | 121.8 | 122.0 | 67.2 | 60.1 | 43.6 | 191.1 | 183.5 |
| IQ3_S/Q2_0 | 8 | 135.1 | 135.5 | 75.1 | 66.5 | 47.8 | 212.6 | 203.9 |
| IQ4_XS/IQ4_NL | 1 | 48.4 | 48.5 | 27.8 | 27.8 | 25.1 | 75.6 | 75.6 |
| IQ4_XS/IQ4_NL | 2 | 73.5 | 73.6 | 39.7 | 39.7 | 36.8 | 112.9 | 113.2 |
| IQ4_XS/IQ4_NL | 3 | 93.4 | 93.5 | 48.8 | 48.9 | 45.3 | 142.9 | 143.3 |
| IQ4_XS/IQ4_NL | 4 | 111.9 | 111.8 | 58.5 | 58.7 | 53.8 | 171.1 | 171.6 |
| IQ4_XS/IQ4_NL | 5 | 128.0 | 128.0 | 67.9 | 68.2 | 62.2 | 197.4 | 198.0 |
| IQ4_XS/IQ4_NL | 6 | 146.5 | 146.7 | 77.6 | 77.9 | 70.7 | 226.3 | 227.0 |
| IQ4_XS/IQ4_NL | 7 | 165.0 | 166.0 | 87.4 | 87.8 | 79.1 | 256.0 | 256.4 |
| IQ4_XS/IQ4_NL | 8 | 185.5 | 186.7 | 97.1 | 97.5 | 87.6 | 284.7 | 285.6 |
| Q4_K/Q5_1 | 1 | 46.6 | 46.6 | 35.2 | 35.2 | 30.9 | 80.9 | 80.9 |
| Q4_K/Q5_1 | 2 | 73.9 | 73.9 | 56.2 | 56.4 | 46.4 | 130.7 | 130.9 |
| Q4_K/Q5_1 | 3 | 97.1 | 97.1 | 76.5 | 76.7 | 57.8 | 174.6 | 174.7 |
| Q4_K/Q5_1 | 4 | 119.9 | 120.2 | 97.1 | 97.4 | 68.9 | 218.8 | 219.4 |
| Q4_K/Q5_1 | 5 | 144.4 | 144.8 | 119.9 | 120.3 | 80.2 | 264.8 | 265.5 |
| Q4_K/Q5_1 | 6 | 169.7 | 170.0 | 140.3 | 140.7 | 91.5 | 310.2 | 310.8 |
| Q4_K/Q5_1 | 7 | 193.5 | 193.8 | 160.6 | 160.8 | 102.8 | 354.9 | 355.4 |
| Q4_K/Q5_1 | 8 | 218.3 | 218.3 | 181.9 | 182.2 | 114.1 | 402.1 | 402.3 |
| Q4_K/Q8_0 | 1 | 46.7 | 46.6 | 43.7 | 43.7 | 40.0 | 89.4 | 89.4 |
| Q4_K/Q8_0 | 2 | 73.9 | 73.9 | 69.2 | 69.2 | 62.4 | 143.0 | 143.1 |
| Q4_K/Q8_0 | 3 | 97.1 | 97.1 | 90.9 | 90.8 | 78.5 | 188.8 | 188.9 |
| Q4_K/Q8_0 | 4 | 120.1 | 120.2 | 111.5 | 111.7 | 94.3 | 232.9 | 233.1 |
| Q4_K/Q8_0 | 5 | 144.7 | 144.9 | 131.6 | 131.8 | 110.3 | 276.4 | 276.8 |
| Q4_K/Q8_0 | 6 | 169.5 | 169.8 | 153.0 | 153.3 | 126.3 | 323.3 | 324.0 |
| Q4_K/Q8_0 | 7 | 193.8 | 194.1 | 175.4 | 175.5 | 142.3 | 370.6 | 371.4 |
| Q4_K/Q8_0 | 8 | 217.9 | 218.3 | 198.0 | 198.4 | 158.1 | 417.8 | 418.9 |
| Q5_K/Q8_0 | 1 | 54.2 | 54.2 | 43.7 | 43.6 | 40.0 | 97.0 | 97.0 |
| Q5_K/Q8_0 | 2 | 87.2 | 87.2 | 69.2 | 69.2 | 62.4 | 156.2 | 156.4 |
| Q5_K/Q8_0 | 3 | 114.5 | 114.5 | 90.8 | 90.8 | 78.5 | 206.3 | 206.4 |
| Q5_K/Q8_0 | 4 | 143.1 | 143.7 | 111.5 | 111.5 | 94.3 | 255.4 | 255.8 |
| Q5_K/Q8_0 | 5 | 171.3 | 171.4 | 131.4 | 131.6 | 110.3 | 303.2 | 303.4 |
| Q5_K/Q8_0 | 6 | 200.3 | 200.4 | 152.9 | 153.0 | 126.3 | 355.0 | 355.7 |
| Q5_K/Q8_0 | 7 | 228.9 | 229.0 | 175.1 | 175.3 | 142.3 | 406.1 | 406.9 |
| Q5_K/Q8_0 | 8 | 257.1 | 257.5 | 197.9 | 198.2 | 158.1 | 457.3 | 458.4 |

[Raw baseline](p2-lab-before.txt), [raw selected](p2-lab-v2.txt).

## End to end

Four alternating runs: base, down, base, down. Both arms use the same frozen executable and have IQ2S enabled, including the small-call fallback. The down arm adds only `STRATA_EXP_DOWN=1`. Thus these probes isolate the down switch; they do not isolate the gate/up fallback's end-to-end effect. Same IQ3_S pack, 24/24 layer split, warm request, questions, sampled seed 7 and token limits as Part 1.

Every recorded Part 2 probe row follows. T0 is greedy, T1 is sampled. All rates are tok/s. Every run matches greedy SHA `2d3827caed25` and sampled SHA `130618deee8b`.

```text
p2-base-1                                    | T0  167.9  106.5  105.6 pooled  128.0 kept 80% gen 400/260/202 sha 2d3827caed25 | T1  162.0   95.6  100.8 pooled  116.5 kept 76% gen 320/273/196 sha 130618deee8b | prompt 3197 tok  1796.4 | copy  352.8 gen 400 kept 98% | serial n
p2-down-1                                    | T0  168.0  106.5  105.6 pooled  128.0 kept 80% gen 400/260/202 sha 2d3827caed25 | T1  163.0   95.7  100.9 pooled  116.7 kept 76% gen 320/273/196 sha 130618deee8b | prompt 3197 tok  1781.7 | copy  352.9 gen 400 kept 98% | serial n
p2-base-2                                    | T0  167.8  106.5  105.5 pooled  127.9 kept 80% gen 400/260/202 sha 2d3827caed25 | T1  162.8   95.5  100.6 pooled  116.5 kept 77% gen 320/273/196 sha 130618deee8b | prompt 3197 tok  1743.4 | copy  352.5 gen 400 kept 98% | serial n
p2-down-2                                    | T0  168.0  106.7  105.7 pooled  128.1 kept 80% gen 400/260/202 sha 2d3827caed25 | T1  163.0   95.7  100.9 pooled  116.7 kept 76% gen 320/273/196 sha 130618deee8b | prompt 3197 tok  1749.0 | copy  353.1 gen 400 kept 98% | serial n
```

[Raw rows](probe-rows.txt). Per-question JSON files: [base 1](probe-p2-base-1.json), [down 1](probe-p2-down-1.json), [base 2](probe-p2-base-2.json), [down 2](probe-p2-down-2.json). Prompt and copy text are not separately hashed by decode_probe.

## Reproduction

Configs: [base](p2-base.json), [down](p2-down.json). These are the machine-local configurations used.

```sh
W=/home/ronald_rump/inbox/agents/strata-cx-iq2d
cd "$W"
flock /tmp/strata-gpu.lock timeout --signal=INT --kill-after=10s 570s env STRATA_EXP_MODE=8 STRATA_EXPERT_DOWN_L=1 STRATA_TSUM=1 STRATA_EXP_IQ2S=1 STRATA_EXP_DOWN=1 build-hip/hip_decode_expert_lab --hash
flock /tmp/strata-gpu.lock timeout --signal=INT --kill-after=10s 570s env STRATA_EXP_MODE=8 STRATA_EXPERT_DOWN_L=1 STRATA_TSUM=1 STRATA_EXP_IQ2S=1 STRATA_EXP_DOWN=1 build-hip/hip_decode_expert_lab
flock /tmp/strata-gpu.lock timeout --signal=INT --kill-after=10s 570s python3 tools/decode_probe.py cx/p2-base.json p2-base-1 --warm --out cx/probe
```

Commands were launched as detached background jobs. Each build and GPU command acquired the shared lock independently. The timeout starts after lock acquisition; queue time is excluded. Repeat the probe with down, base, down and distinct run names.

## Validation and limits

Passed: [full HIP Release/gfx1030 build](p2-build-v2.txt), 240-case hash sweeps, and four alternating two-GPU probes. Source and binary checksums were checked around the probes.

Not tested: CUDA or SYCL builds, other HIP cards, Windows, other packs, other context lengths, GPU splits, or longer statistical runs. New code is HIP-only. Real-model intermediate tensors were not copied back for comparison; model checks use generated-text hashes. Two repeats per arm do not establish small speed changes beyond run variation.

No agents, push or GitHub posts. The standing-rules file remained missing. Prototype patches apply to 5b4aa67e using `git apply --unidiff-zero`.
