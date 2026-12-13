# Lookup resync and longer lookup windows

Worktree: `/home/ronald_rump/inbox/agents/strata-cx-resync`.
Branch: `cx/lookup-resync`. Starting commit: `e43d90f6`. Date: 2026-10-20.

## Result

The eight-token resync arm improves the supplied copy-heavy decode from 346.20 to 353.65 tok/s (+2.15%). Paired greedy/sampled chat is effectively unchanged: 126.77/115.77 versus 126.80/115.77 tok/s. All tested chat and copy hashes match. The trace shows lookup restarting in the first fresh window after the renamed token, with no intervening three-token draft windows.

Windows up to twelve tokens work and pass the extended kernel checks. Twelve-token copy decode reaches 351.10 tok/s (+1.39% against its paired baseline), but is slower than resync at eight. Its two-run mean chat rates are about 0.2% below baseline; it does not establish the requested no-regression condition. Keep this extra switch experimental.

Intermediate-width screens (one run each, not additional paired comparisons) gave copy rates of 317.5 at nine, 179.5 at ten, and 343.6 tok/s at eleven rows. All hashes matched. None justified replacing eight-row resync; the unusually slow ten-row case has not been profiled further.

## What changed

- `STRATA_PL_LOOKUP_RESYNC=1` remembers a copied source position after a lookup mismatch, once a run has consumed at least 24 lookup tokens. Recovery lasts 32 following tokens, searches within four tokens of the expected position, and requires two matching suffix tokens. Two fresh MTP drafts can provide that suffix and extend the same verifier window immediately. The search never appends speculative tokens to history. All guesses still pass verification.
- `STRATA_PL_LOOKUP_MAX_T=9..12` permits longer copied continuations in the pipelined suffix path with native experts. Fresh lookup windows remain at most eight rows. Extension requires 24 accepted lookup tokens and a source match of at least 32 tokens. The ordinary MTP draft cap remains unchanged.
- Wider buffers, graph slots, recurrent-state kernels, and native projection wrappers support twelve rows. Dense and residual operations above eight reuse existing kernels in two groups. Existing dispatch through eight stays unchanged. Legacy non-native experts reject extended windows.
- Either experiment bounds the final lookup window by the output budget and suppresses speculative launches beyond that budget. Without this, a twelve-row run verified 410 outputs to return 400. The final copy trace consumes exactly 400 outputs.
- `decode_probe.py` now hashes and retains the copy output, and stops immediately if its initial health request fails.

Both new environment variables are off when unset. No default was changed. The existing default path preserves the supplied hashes; that is measured output identity on this probe, not a claim that every possible workload has been proved identical. `STRATA_PL_LOOKUP_STREAK=12` remains in every measurement arm.

## Hardware and method

Two AMD Radeon PRO V620 Azure cards, gfx1030/RDNA2/wave32, 65,504 MiB combined reported VRAM; ROCm `/opt/rocm`. The benchmark reports an AMD Ryzen 9 9950X with 16 physical cores / 32 threads and 92.7 GiB RAM. The brief calls this 32 cores; the benchmark metadata distinguishes cores and threads.

Model: supplied Qwen3.8-Flash-Next GSQ-RCO abliterated IQ3_S. Layer split 24/24, all 24,576 experts resident (12,288 per card), `--spec 8 --mtp-max-t 3 --spec-min-p 0.7`, two pipelined windows, int8 KV, configured context 524288 and resident KV 65536. These runs do not exercise that maximum context. Remaining flags/tuning are preserved from the supplied config.

`cx/base.json` was copied from `strata-sync/ab/base.json`; executable, working directory, log, and port 8096 are local. Final matched configs are `cx/finish-base.json`, `cx/finish8.json`, and `cx/finish12.json`. The same decode timing/trace instrumentation is enabled in each. The prompt-suite configs remove it.

Every build and GPU command holds `/tmp/strata-gpu.lock` and has a 585-second timeout (five-second kill grace), with lock waiting outside that timeout. Drivers run in background tool sessions. Each command releases the lock before the next one. No other worker's process was stopped.

Final binary SHA-256: `d2f11266dc893de47b60101798bb5210156e8767a5fbbadeab1f93e436bf6bf5`.
The measured binary was frozen after `cx/build-6.log`; later edits are documentation/artifacts only. Benchmark metadata names the original commit because measurement preceded the commit; the executable checksum identifies the tested implementation.

Decode command:

```sh
flock /tmp/strata-gpu.lock timeout -k 5 585 python3 tools/decode_probe.py cx/ARM.json NAME --warm --out cx/probe
```

`cx/run-finish.sh` runs base/8/base/8/base/12/base/12. Each run starts its own server, warms with 400 generated tokens, then uses three fixed chat questions at greedy and sampled settings (temperature 1, top-p .95, top-k 20, seed 7), plus the fixed copy-heavy rename. Maximum output is 400; actual chat token counts are 400/260/202 greedy and 320/273/196 sampled. Copy returns 400. Chat rates pool generated tokens over total decode time within a run; the table averages those per-run rates. Pooled rates are reconstructed from the probe’s reported per-question rates. These are two repeats, not a statistical significance claim.

| Matched arm | Greedy tok/s | Sampled tok/s | Copy tok/s |
|---|---:|---:|---:|
| Base runs 1–2 | 126.77 | 115.77 | 346.20 |
| Resync, eight rows, runs 1–2 | 126.80 | 115.77 | 353.65 |
| Base runs 3–4 | 126.82 | 115.75 | 346.30 |
| Resync, up to twelve rows, runs 1–2 | 126.56 | 115.52 | 351.10 |

Eight-row copy runs: 353.7 / 353.6. Twelve-row copy runs: 351.2 / 351.0. The twelve-row arm's first chat run is slower (126.28 / 115.26); its second is 126.85 / 115.78. Both are retained in the mean.

Combined chat SHA prefixes: greedy `2d3827caed25`, sampled `130618deee8b`; copy `df432b4cfd5d`. All successful measured implementations/configurations preserved these. Direct comparison also confirms that the stored copy text is identical across all eight final probe runs. Final copy draft acceptance is 98.5755% at eight, 98.6264% at twelve, versus baseline 98.5673%. Counts use accepted drafts / offered drafts, excluding bonus tokens.

`python3 cx/summarize.py finish-base finish8 finish12` reproduces rates from raw JSON. Exact copy text is retained in its `C` row. `cx/finish-trace-summary.txt` records the final traces.

## Trace result

The current baseline takes 57 copy windows. At the rename: an eight-row window accepts three drafts, a one-row correction follows, then five three-row draft windows precede lookup recovery. The handoff's thirteen three-row windows were not reproduced on this baseline.

Resync at eight takes 54 copy windows. The first fresh window after correction uses its two MTP drafts to re-anchor (`RP`, sequence 38) and becomes an eight-row lookup window. There are no intervening three-row windows. Recovery never activates in the fixed chat probes.

The twelve-row arm takes 41 copy windows: 27 of twelve rows, nine of eight, and five shorter windows. Recovery occurs at sequence 28; the final window is limited to two rows. This reduces window count, but the wider operations do not improve wall time over eight-row resync on these cards.

## Prompt speed

Required command, with a fresh server for each arm:

```sh
flock /tmp/strata-gpu.lock timeout -k 5 585 python3 tools/strata_bench.py --config cx/prompt-ARM.json --temperature 1.0 --top-p 0.95 --top-k 20 --runs 1 --out cx/res-ARM
```

Actual prompt lengths are 4,019 and 16,058 tokens; zero reused tokens. All requests succeeded.

| Arm | 4K tok/s | 16K tok/s |
|---|---:|---:|
| Base | 1895.6 | 2504.2 |
| Resync eight | 1889.6 | 2156.9 |
| Resync twelve | 1898.2 | 2510.2 |
| Base repeat | 1892.9 | 2503.1 |
| Resync eight repeat | 1889.8 | 2108.2 |

The eight-row 16K slowdown is real in these measurements and cannot be omitted. The normal suite changes a timestamp tag in each prompt and samples preceding requests without a seed. `cx/prompt_fixed.py` fixes the tag and seed for a separate, instrumented diagnostic; its results are not mixed into the normal suite above.

Controlled diagnostic: tag `1792480000`, sampled seed 7, otherwise the same suite. With `STRATA_PREFILL_TIMING=1`, baseline / resync-eight / resync-twelve gave 4K rates 1840.5 / 1834.9 / 1834.1 and 16K rates 2439.5 / 2433.9 / 2431.7 tok/s. The main 16K GPU timeline was 5802 ms for baseline and 5806 ms for resync-eight; phase times closely match. Instrumentation adds overhead, so these numbers are compared only within that group.

The uninstrumented fixed-text runs alternate baseline / resync / baseline / resync:

| Fixed-text arm | 4K tok/s | 16K tok/s |
|---|---:|---:|
| Base 1 | 1887.3 | 2504.5 |
| Resync eight 1 | 1891.5 | 2505.1 |
| Base 2 | 1894.8 | 2509.9 |
| Resync eight 2 | 1890.0 | 2506.2 |

Two-run means: baseline 1891.05 / 2507.20 tok/s, resync-eight 1890.75 / 2505.65 tok/s (4K / 16K). Differences are -0.02% / -0.06%; the large original gap is absent in this control.

A second fixed tag, `1792484256`, was reconstructed near the timestamp of a slow normal-suite run (the original suite does not retain its exact tag). This is a controlled alternative prompt, not a claim to reproduce that original request exactly. With that tag, baseline measured 4K/16K at 1890.0/2506.0 tok/s, versus 1895.0/2510.4 for resync-eight.

The large slowdown does not reproduce in the completed fixed-text comparisons. Its original cause is not proved: the normal suite also uses unseeded prior requests, and background load/power state were not recorded. Do not generalize the fixed-text result into proof that all long-prompt workloads are unaffected. Raw normal and diagnostic reports are archived together in `cx/prompt-results.json`, with distinct paths.

## Validation

Passed:

- Full Release HIP build with the requested gfx1030 CMake configuration and all requested switches; final incremental build with `nice -n 10 cmake --build build-hip -j16`, `CCACHE_DIR=$W/cx/ccache`. Existing compiler warnings remain.
- CPU suffix-drafter and draft-policy tests, 2/2. Rename, source shifts, speculative suffixes, source/output bounds, unrelated suffix rejection, reset, and immediate MTP-prefix re-anchor are covered.
- GDN bitwise parity through twelve rows: 12 gate cases, 71 state/output cases, and 12 five-layer commit cases (`cx/gdn-parity.log`).
- Dense MMVQ parity: 256,000 outputs, zero bit differences / non-finite outputs in exact mode, including 9/12 rows. Negative control detects 117,155 differences (`cx/mmvq-parity.log`). This CUDA-only CMake target was compiled separately with the HIP host compiler against the built libraries.
- GPU CTest `gr_parity`, `mmvf_rows_parity`, `mmvf_plain_parity`, `native_multi_parity`: 4/4. Residual 8/9/12-row direct/captured/replayed paths pass. Both BF16 dispatch modes pass 648 cases each (2,645,520 and 1,829,880 values), zero mismatches. Router/combine tests pass (`cx/wide-parity*.log`).
- Configured HC_WIDE=3 fused residual benchmark through twelve rows, including quantized outputs: zero differences (`cx/fused-gr-wide.log`).
- All final end-to-end decode probes preserve every reference hash.

Not run / unproven: CUDA, SYCL, Metal builds (`nvcc`/`icpx` unavailable); other cards/quantizations; more than two stages; CPU expert misses; coupled sampling; long-context correctness; sampled copy edits; a broad edit corpus. Kernel parity does not prove these workloads. No review request or publication was made.

## Dead ends and failures

1. Unguarded recovery improved copy by about 2.2% but reduced sampled chat by about 0.5%; it activated on weak chat repeats. The 24-token copy gate removes those recoveries on the fixed chat probes. Initial recovery still needed two three-token windows; using the fresh MTP prefix removes them.
2. First twelve-row integration crashed while capturing a nine-row verifier graph. Backtrace located an eight-entry `FusedGrArgs` host array. Verifier/MTP/head arrays were widened, and residual/BF16/shared wrappers audited and fixed. Corrected captures and end-to-end runs pass. No throughput from that failed run is reported.
3. Before the output-budget fix, twelve-row copy verified 410 outputs to return 400 and ran about 345 tok/s. Final bounding raises it to 351.1, still below eight-row resync.
4. Initial GPU attempts inside the sandbox could not access devices/bind localhost; elevated runs resolved this. Initial compilation failed on unqualified constants, corrected before testing. A standalone MMVQ build with HIP-link flags failed; ordinary host compilation/linking succeeded. These failed logs remain local.
5. Normal-suite 16K resync-eight slowdown is retained above and investigated separately; it is not dismissed as noise.

## Repository and delivery

The requested `/home/ronald_rump/inbox/agents/RULES.md` was absent. No subagents, pushes, GitHub posts, or access to the banned tree were used. The supplied read-only model/profile/tuning paths were preserved.

The original `.git` pointer resolved inside the read-only `Strata_donttouch` repository. To honor “commit only here” without writing there, this worktree now uses `cx/local.git`, with the same `cx/lookup-resync` branch and original base commit. Existing parent objects are read through an alternate; all new objects, index, refs, and commit metadata are inside this worktree. `cx/original-git-link.txt` preserves the original pointer. The parent repository’s shared branch/ref/index was not advanced.

The delivered commit is this worktree’s HEAD. `cx/lookup-resync.bundle` carries it with base `e43d90f6` as a prerequisite. The external report at `/home/ronald_rump/inbox/agents/strata-cx-resync-report.md` records the exact commit ID. No push or publication was performed.
