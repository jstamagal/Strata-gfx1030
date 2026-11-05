# Conversation-cache report (basalt38/conv-cache: 2128883ab, da7d19c76)

Written by the coordinator from the CONVCACHE agent's final message (Sol high, 11-05). Subagent report writes are refused
by the harness. Left untracked until the replay window reads.

## Log finding
- The IQ3_S server log has 3,842 request summaries, 921 of them >= 20K tokens.
- It records no original prefix cuts, checkpoint positions or HTTP routes.
- So these are unproved: whether backward cuts land older than the newest six checkpoints, whether --prompt-cache-spread
  covers them, and whether clients use /v1/responses.

## Verdicts
- **#3945: first commit ported only.**
  - Opt-in `--prompt-cache-uniform` and `--prompt-cache-recent`; no park-buffer harvesting.
  - Live defaults: six checkpoints, a 16,384-token periodic interval, root checkpointing from 2,048 tokens; spread off.
  - The replay uses uniform(6, recent=1) so the budget is equal across arms. No measured win claimed.
- **#5211: adapted port; live disk L2 still OPEN.**
  - Opt-in `--session-autosave` with:
    - FIFO-owned restore/generation/save;
    - checkpoint-prefix indexing;
    - bounded disk retention;
    - a read-only RAM-cache probe, so RAM hits come before a disk restore.
  - The existing session-file format refuses layer splits and can't serialize stage images, so the live two-card disk arm
    is **NOT_QUALIFIED**.
  - Finishing it needs a stage-aware format plus all-stage validation/restore, not just removing the guard.
- **#5244: not ported.** Engine, service, cache and client-log searches didn't establish /v1/responses use. That means
  unknown, not "never".

## Verification
- 120 Python CPU tests passed, no skips: continuation-text identity, fresh-process mock restart restoration, FIFO race
  protection, replay accounting.
- Retention tests pass. Host conversation-cache tests: 4,899 checks passed. Host session-file tests: 201 checks passed.
- A real-tokenizer 32K/64K/128K corpus is prepared without loading an engine.
- Not run: HIP build, GPU continuation/restart parity, TTFT, peak RAM.

## Scripts
- Builder, expect name `convcache`: strata-ab/staging/convcache-in-slot.sh. It is CPU-only, so the coordinator runs a
  no-wait copy (staging/convcache-build-now.sh) outside the slot.
- Replay: strata-ab/staging/86-windowconvcache.sh, run with CONVCACHE_RUN_GPU=1.
  - Five arms: main current, branch flag-off, spread, uniform(6, recent=1), uniform + disk L2 (NOT_QUALIFIED on the
    split).
  - Two mirrored passes. Each size starts cold and restarts once after a forced RAM-cache eviction.
  - Measured per request: actual tokens re-read, TTFT, whole latency, output identity. Per arm: peak tree RSS.
