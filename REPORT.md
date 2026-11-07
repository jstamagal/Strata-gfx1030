# Lane sfnx-tp: Qwen4 27B tensor parallel on 2x V620 (gfx1030)

Branch `lane/sfnx-tp`, worktree `~/inbox/agents/claude/wt/sfnx-tp`. Base: sFNX in `src/split` (every layer split over
both cards, the cards exchange through page-locked host memory, no peer access). Scratch for runs and logs:
`~/.js/tmp/sfnx-tp` (s1 = step 1, s2 = step 2, s3 = step 3).

## Commits

| commit | what |
|---|---|
| efaa4bd64 | gfx1030 build + run-time gates; `hip/mma.h` FNX_MMA_SW (16x16x16 product on ds_bpermute + v_dot2_f32_f16, gfx12 layout) for the prompt tiles; STRATA_SPLIT_MODELS; `tools/split/gen_compare.py` |
| ff7a4536f | upstream sFNX's Qwen3.8-27B dense engine (johnfink8/sfnx f9ba1e9) ported onto host exchange: `strata-split-27b-N` |
| 92b1e036e | q4d: dense qwen4exp engine (`strata-split-q4d-N`), shapes from `src/split/src/q4d_shapes.hpp`, checked against the GGUF's `qwen4exp.*` keys at load; FNX_NO_ROUTED / FNX_PF_WINDOWS checks in the Flash-Next engine; `tools/split/join_bench.hip`, `llama_ref.py`, teacher-forced KL in gen_compare |
| 901b63d9d | gen_compare `split-logs`: main engine's STRATA_LOGITS_DUMP as one logits file per request |

## Step 1: sFNX Flash-Next on gfx1030 — RUNS

Model: Qwen3.8-Flash-Next GSQ-RCO abliterated IQ3_S (`~/Strata-data/models/swift-abl-IQ3_S`, the live Qwen config's files).
Binary: `build-split/src/split/strata-split-2` (cmake `-DSTRATA_BUILD_SPLIT=ON -DSTRATA_SPLIT_HIP_ARCHS=gfx1030`), FNX_PEER=0
(host exchange), both cards. Runner: `s1/run_sfnx.sh` through `tools/split/gen_compare.py run`, 6 prompts (`prompts.txt`),
greedy, max 128 new tokens, chat turn with thinking off.

- Self-test passes on both cards (wmma tile on FNX_MMA_SW, expert tile, dense product, dp4a, recurrent step vs scalar reference).
- Load: weights read 9.8–10.7 s (4.6–5.0 GB/s), placed 115–330 s (RAM pressure: 29.5 GB locked token/PLE tables + pinned expert copies, box swaps).
- **Decode, no draft (FNX_SPECULATE=0): 64.3–66.4 tok/s, 15.1–15.4 ms a token** (6 prompts).
- Decode, MTP K=6 (q38-s2-gptq-a draft): 84–164 tok/s on 5 prompts; prompt 3 (train arithmetic) 8.5 tok/s, 444 ms a round — a stall, see "Failed / open".
- Prompt read: 23–44 tokens in 231–355 ms (prompt path is slow; not the target here).

Text vs main engine (`Strata_donttouch/build-hip/strata`, live config args, layer split 25, spec 8):

| check | result |
|---|---|
| teacher-forced top-1: sFNX argmax at main's own greedy contexts (6 prompts x first 28 positions) | **160 / 162 (98.8 %)** |
| greedy common prefix, sFNX K=0 vs main | 190 / 476 (39.9 %); prompt 5 17/17; prompts diverge at near-ties (prompt 2's tail text is identical with other token ids) |
| greedy common prefix, sFNX K=6 vs sFNX K=0 | 244 / 476 (51.3 %): sFNX's own windows of different row counts drift too |

Command: `gen_compare.py diff s1/main_k8.json s1/sfnx_k0.json`; tf count from `s1/sfnx_k0.json` `tf_map` (`got == ref_tok`).
Full-vocab KL vs main: pending (main's first-logits dump did not fire in the pipelined serve path; rerun with STRATA_LOGITS_DUMP).

## Step 2: join cost — pending

## Step 3: dense FFN + head-split attention — built, not yet run

- `strata-split-q4d-2` builds at both shape sets: flashnext (`build-split`) and qwen4_27b stand-ins (N 5120, 64 layers, FFD 17408: `build-q4d27`).

## Failed / open

- sFNX K=6 prompt 3 stall (15.1 s for 128 tokens, every other prompt 0.2–1.1 s). Not overlap with another lane (my run ended 06:38:41, dsv41 lane started 06:38:42).
