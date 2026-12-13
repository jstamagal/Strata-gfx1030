# Strata standard benchmark: AMD RADEON PRO V620 Azure, AMD RADEON PRO V620 Azure

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261129T145550Z-195d8c03`, started 2026-11-29T14:55:50Z. **Status: nonconforming.**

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

- Model: qwen3.8-flash-next-unsloth-ud-iq4_xs-v31; quantization UD-IQ4_XS; revision not measured; source revision not measured
- Files: not measured
- Track: **custom** (fork gfx1030 local engine via strata launch preset IQ4_XS-v31 256K, rocBLAS table 5.8.0.8faffed0f, 2x V620, 2026-11-29)
- Context 262144 tokens; server capacity 4 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 4 min 45 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 84.2 (81.5-91.0) n=3 | 0.45 (0.43-0.50) n=3 | 1.75 (1.62-2.43) n=3 | 4.9 (4.8-5.2) n=3 | 0/3 |
| prompt-4k | 963.6 (957.2-974.5) n=3 | 81.5 (73.8-82.9) n=3 | 4.27 (4.22-4.30) n=3 | 8.70 (6.99-10.29) n=3 | 10.5 (10.4-11.2) n=3 | 3/3 |
| prompt-16k | 1495.6 (1493.4-1497.4) n=3 | 72.4 (71.9-73.0) n=3 | 10.98 (10.97-11.00) n=3 | not measured | 18.0 (18.0-18.1) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 3 | 6 | 0 | 0 |
| sanity | 12 | 11 | 0 | 1 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **11 of 12**.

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
| T3 | fail | the request failed |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- sanity-T3 failed: server_error (the engine stopped unexpectedly (killed by signal 6 (SIGABRT, Aborted)): GPU work paused by the graphics driver: 0 ms since the engine started, 0 ms in this request, 0 ms in the last 2 s | strata: released the verify window's GPU waits (#267): the GPU finished in 0 ms | strata: released the verify w)
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 1 request(s) before this run.
