# 2x Radeon PRO V620 (gfx1030): three `strata bench run` standard-v1 runs, fork engine 0.1.66 (2026-11-29)

Three runs of the standard suite (`strata bench run --suite standard-v1`, protocol `strata-qwen38-thinking-v1-draft.1`) against
this fork's locally built gfx1030 engine on two Radeon PRO V620 cards, one launch preset per run. Each subfolder is one run
exactly as the runner wrote it: its own `README.md`, `results.json`, `outputs.jsonl`, `config.json` and `provenance/`.

| Folder | Run id (UTC) | Model, context | Track note of the run |
| --- | --- | --- | --- |
| [iq4_xs-v31-512k](iq4_xs-v31-512k/) | `20261129T134130Z-8f17a054` | Qwen3.8-Flash-Next UD-IQ4_XS v31, 524288 | fork gfx1030 def55077b+ local engine via strata launch preset IQ4_XS-v31 512K, 2x V620 |
| [q3_k_xl-256k](q3_k_xl-256k/) | `20261129T144635Z-c408d4ea` | Qwen3.8-Flash-Next UD-Q3_K_XL, 262144 | fork gfx1030 local engine via strata launch preset Q3_K_XL 256K, rocBLAS table 5.8.0.8faffed0f, 2x V620 |
| [iq4_xs-v31-256k](iq4_xs-v31-256k/) | `20261129T145550Z-195d8c03` | Qwen3.8-Flash-Next UD-IQ4_XS v31, 262144 | fork gfx1030 local engine via strata launch preset IQ4_XS-v31 256K, rocBLAS table 5.8.0.8faffed0f, 2x V620 |

## Result

Medians of three repetitions, from each run's own page (ranges and sample counts are there):

| Run | Short decode tok/s | 4K prompt tok/s | 4K decode tok/s | 4K TTFT s | 16K prompt tok/s | 16K decode tok/s | 16K TTFT s | Sanity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| iq4_xs-v31-512k | 84.8 | 769.8 | 81.0 | 5.34 | 1365.0 | 77.5 | 12.04 | 12 of 12 |
| q3_k_xl-256k | 93.9 | 1253.2 | 83.7 | 3.29 | 1912.3 | 84.5 | 8.60 | 12 of 12 |
| iq4_xs-v31-256k | 84.2 | 963.6 | 81.5 | 4.27 | 1495.6 | 72.4 | 10.98 | 11 of 12 |

## Rig

- 2x AMD Radeon PRO V620 (gfx1030); AMD Ryzen 9 9950X, 93.2 GiB RAM; CachyOS, kernel 7.4.0-rc4-1-cachyos-rc; ROCm 10.2.0.
- Engine 0.1.66, release build of this fork, served by `strata launch` from the preset named in the track note. The runner
  talked to a server that was already running (`--url http://127.0.0.1:8080`), so the engine's options are not in `config.json`.
- Sampling as the protocol sets it: temperature 1.0, top_p 0.95, top_k 20, reasoning effort xhigh, thinking on and preserved.

## What these runs are not

- All three are **nonconforming** by the runner's own verdict: the Strata commit was not recorded (the first run's note names
  `def55077b+`, the other two name none) and the model files were not hashed (`--skip-model-hash`).
- They are not an A/B of the rocBLAS table (`terminal/tools/hip/gfx1030-rocblas-5.8.0.8faffed0f.txt`). The first run's note does
  not mention the table and the two later ones do, but the two IQ4_XS runs also differ in context (524288 against 262144), so the
  difference between them cannot be put on either change.
- Not cold measurements: each server had answered one request before its run, and caches were not emptied between requests.
- Most performance requests reached the 512-token cap (8 of 9, 8 of 9 and 6 of 9), so total times are times to the cap.

## One failure

In `iq4_xs-v31-256k` the sanity case T3 failed because the engine stopped (SIGABRT) during the request; the message recorded
with it reads "GPU work paused by the graphics driver". The other eleven checks of that run passed, and its speed rows were
measured before the failure. It was not reproduced or followed up here.
