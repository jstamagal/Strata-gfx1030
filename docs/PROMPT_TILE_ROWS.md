# HIP prompt expert row tiles

`STRATA_PF_TILE_ROWS=1` opts into tiles measured for about 40 routed token rows per expert on gfx103x. Unset, `0`, and other values keep the existing path. The existing `STRATA_PF_IQ2S=1`, `STRATA_PF_IQ3=1` and `STRATA_PF_NL=1` switches still enable their respective formats.

| Format | Weight rows x token rows per workgroup |
|---|---:|
| IQ2_S | 256 x 14 |
| IQ3_XXS, IQ3_S | 128 x 14 |
| IQ4_NL down | 128 x 16 |
| Q2_0 down, 640 columns | 64 x 24 |

The IQ tiles divide 40 token rows as 14/14/12 instead of 16/16/8. The Q2_0 tile uses MMQ's signed integer dots and increasing-K FP32 sum order. Activation quantization and expert gather/direct choices are unchanged. Q4_0, Q4_1, Q5_1 and IQ4_XS are unchanged.

On one Radeon PRO V620, gfx1030, Linux, ROCm 10.2.0, a HIP Release build measured these GPU-event times. There were 16 experts with 40 token rows each. Times exclude activation quantization and are the best of five after one warmup. Weights are deterministic random valid blocks. Gate/up is W[1280 x 2560]; down is W[2560 x 640].

| Product | Existing tiles, us | New tiles, us |
|---|---:|---:|
| IQ2_S gate/up | 183.44 | 175.00 |
| IQ3_XXS gate/up | 169.76 | 162.28 |
| IQ3_S gate/up | 183.28 | 173.20 |
| IQ4_NL down | 96.28 | 80.96 |
| Q2_0 down | 95.56 | 83.36 |

Every compared output matched bitwise, including the switch-off build versus a saved benchmark from the unmodified merged base. Boundary tests cover empty experts, token counts through 81, partial weight tiles, reversed output IDs and padded destinations. The IQ down fixture uses 768 columns because 640 is not valid for its 256-value blocks.

Two fresh alternating base/new pairs on two PRO V620 cards, with the sc117-abl-iq3_s pack and the supplied 2048-token-chunk configuration, averaged 1958.05 -> 1980.85 prompt tok/s at 4K (+1.16%) and 2569.50 -> 2601.30 at 16K (+1.24%). The actual prompts had 4019 and 16058 tokens, with no reused tokens. Each arm used one suite run at temperature 1.0, top-p 0.95 and top-k 20. No requests failed. This is a small sample on one machine.

This is not a universal tile setting. IQ gate/up lost up to 4.8% throughput in the measured 32-, 48- and 320-row fixtures. The down kernels improved in those fixtures. No other GPU architecture, Windows, CUDA or SYCL result is claimed.

With a HIP test build, run the strict comparisons with:

```sh
flock /tmp/strata-gpu.lock timeout 570s ctest --test-dir build-hip \
  -R 'hip_prefill_rows(22|18|21|20|42)_' --output-on-failure
```

`hip_prefill_expert_bench --rows 40 --type 22` prints GPU-event times and output hashes. `--write-reference PREFIX` saves all outputs; `--check-reference PREFIX --bitwise` requires exact equality. `--tile-edges` adds the boundary cases. Set the format switches above in both arms and change only `STRATA_PF_TILE_ROWS` from `0` to `1`.
