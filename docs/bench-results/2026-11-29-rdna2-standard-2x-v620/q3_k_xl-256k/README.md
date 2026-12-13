# Strata standard benchmark: AMD RADEON PRO V620 Azure, AMD RADEON PRO V620 Azure

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261129T144635Z-c408d4ea`, started 2026-11-29T14:46:35Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- the Strata commit is unknown (not a git checkout and no COMMIT file)
- no model file could be hashed

## Hardware and software

- GPU: AMD RADEON PRO V620 Azure; AMD RADEON PRO V620 Azure
- CPU: AMD Ryzen 9 9950X 16-Core Processor; RAM: 93.2 GiB
- Storage of the model files: not measured
- OS: CachyOS 7.4.0-rc4-1-cachyos-rc; drivers: not measured; runtime: rocm 10.2.0
- Strata commit: `not measured`; engine 0.1.66; release build
- Background work: not measured

## Model and configuration

- Model: qwen3.8-flash-next-unsloth-ud-q3_k_xl; quantization UD-Q3_K_XL; revision not measured; source revision not measured
- Files: not measured
- Track: **custom** (fork gfx1030 local engine via strata launch preset Q3_K_XL 256K, rocBLAS table 5.8.0.8faffed0f, 2x V620, 2026-11-29)
- Context 262144 tokens; server capacity 4 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 2 min 9 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 93.9 (75.6-98.2) n=3 | 0.38 (0.37-0.45) n=3 | 1.32 (1.24-1.41) n=2 | 5.6 (4.7-7.1) n=3 | 2/3 |
| prompt-4k | 1253.2 (1245.2-1269.3) n=3 | 83.7 (77.8-87.8) n=3 | 3.29 (3.25-3.31) n=3 | 6.47 (6.10-6.83) n=2 | 9.4 (9.1-9.8) n=3 | 3/3 |
| prompt-16k | 1912.3 (1910.3-1916.3) n=3 | 84.5 (72.2-86.9) n=3 | 8.60 (8.58-8.60) n=3 | 12.50 (12.38-12.63) n=2 | 14.6 (14.5-15.7) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 1 | 8 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **12 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | pass | the expected JSON value |
| I3 | pass | the expected JSON value |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | pass | the exact expected text |
| R4 | pass | the expected JSON value |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 1 request(s) before this run.
