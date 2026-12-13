# gfx1030 experiments that did not land, and why

In October and November 2026 agents tried kernels and engine changes for the two Radeon PRO V620 cards on side branches
of the working clone. What won was merged into `main`. The rest was left on 64 local branches that were never pushed.
On 2026-12-12 every one of them was read (each commit message, each branch's report, the campaign ledgers) and checked
against `main` by content, not by commit hash. This page says what each branch was and why it is not in `main`.

Read it before trying one of these ideas again.

- Numbers are from 2x PRO V620 (gfx1030) unless a row says otherwise. "agent" and "edit24" are the two decode workloads
  of the November campaign; their prompt sets are in
  [bench-results/2026-11-04-basalt-lessons/prompts/](bench-results/2026-11-04-basalt-lessons/prompts/).
- Sources: the branch commits and their `REPORT.md` files; the November ledger
  [QWEN38.md](bench-results/2026-11-04-basalt-lessons/QWEN38.md); the
  [stranded lanes summary](bench-results/2026-11-03-stranded-lanes/SUMMARY.md); the coordinator's log of the night of
  10-19 (never tracked, quoted here where it is the only record).
- A switch named here that is not in `main` exists only on its branch.

| Outcome | Branches |
|---|---:|
| Already in `main` | 21 |
| Dead: measured and lost, broken, or replaced | 31 |
| Not junk: kept on GitHub as `parked/*` | 12 |

326 commits sat on those branches. 89 of them were byte-for-byte copies of commits already in `main`, and 9 were merges.

## Kept: `parked/*` branches

These hold something that works or was never tested, and that exists nowhere else. They are old (10-20 to 11-07, before
the move of `src/` to `engine/src/`), so each needs a port before it builds on today's tree.

| Branch | What is on it | State |
|---|---|---|
| `parked/pr-port` | Two small exact speedups: lighter waits in the GDN kernels (`STRATA_GDN_PR3226`, from Strata #3226) and a tiled pick-the-best-token kernel (`STRATA_ARGMAX_PR26812`, from llama.cpp #26812). | **Measured wins that never got merged.** GDN +0.15% agent, +0.07% edit; argmax +0.16% agent; text identical. The ledger says "merge with the next main build"; nobody did. A third switch on the branch, `STRATA_HEAD_NT25362`, is dead: -0.76% agent, 3 of 24 edit texts changed, one GPU hang. |
| `parked/mtp-quant` | The tools that built the drafter in use today (`/srv/models/Strata-data/mtp/q38-s2-gptq-a`): `tools/mtp_gptq.py`, `mtp_quant.py`, `mtp_score.py`, and the engine hook `STRATA_MTP_CAPTURE` that records drafter steps. | **The only way to rebuild that drafter or make one for another model.** The drafter itself was adopted (+2.0% agent, no VRAM change, edits unchanged). The recordings it was calibrated on are gone. The rest of the campaign on this branch is in the table further down. |
| `parked/sfnx-tp` | The split engine (every card gets a share of every layer) made to run on gfx1030, plus `q4d`, a new dense-model variant written for Qwen4 27B. | The gfx1030 port ran Flash-Next IQ3_S on both cards: 64.3-66.4 tok/s without drafting, 160 of 162 forced tokens equal to the main engine. Nobody measured the main engine on the same model beside it, so it is not known to be faster. `q4d` was built and never run. `main` still builds the split engine for CUDA and gfx1201 only. |
| `parked/iq-tile-lanes` | `STRATA_PF_TILE_ROWS=1`: another tile shape for the prompt expert kernels. | Measured +1.16% (4K prompt) and +1.24% (16K), same bits, but against a base without the tile switches that landed the same night and are defaults now (`STRATA_PF_IQ_TJ`, `STRATA_PF_Q2`, `STRATA_PF_NL_TJ`). The re-test on top of those was planned and never run. |
| `parked/split-lookup16` | Lookup windows of 16 copied tokens instead of 8 on a layer split, with a rule that admits them only when they pay. | Works. +0.4% on edits (372.7 to 374.2 tok/s), nothing on agent work. Judged too small to merge. The GPU dispatch bug it found is fixed in `main` (5fbc5fff6). |
| `parked/svm-fix` | With `STRATA_HOST_IMMUNE=1`, also turn off `HSA_USE_SVM` and stage conversation copies through a pinned buffer. Written after `main` took a card-1 page fault on 11-05. | **Never run on a GPU.** Compiled and CPU-tested. `main`'s host-immune code still has the gap it describes. |
| `parked/two-card` | A fix for NaN output from the existing prompt option `STRATA_PF_GROUP_SCRATCH`. | **Never re-measured.** Before the fix that option was the only prompt gain of its window (+3.35% on a 36K prompt) and 13 of 24 edit requests came back NaN. The rest of the branch is dead: three GPU copy kernels were flat (+0.04%, -0.02%, +0.03%), `STRATA_PREFILL_MAX` lost 2.89%, `STRATA_PL_DEVICE_CHAIN` failed its own test. |
| `parked/owner-rdna2` | The owner's eight RDNA2 commits from his llama.cpp fork, ported to Strata behind switches (`STRATA_QSA_KQ8`, `STRATA_OWNER_MUL24`, `STRATA_CKPT_RECYCLE`). | **Never measured.** 152 tests passed, then a test program faulted in its own host copies and the window was not run. |
| `parked/pr-port3` | Five prompt-path changes from pull requests (`STRATA_PF_REG_STAGE`, `STRATA_PF_GROUP_TJ`, `STRATA_PF_COMPACT_TILES`, `STRATA_PF_TILE_TABLE`, and a gfx1030 `STRATA_SELECT_TWO_PASS`). | **Never speed-tested.** They passed GPU parity. `main`'s `STRATA_SELECT_TWO_PASS` is upstream's and is off on HIP. |
| `parked/conv-cache` | Evenly spaced conversation checkpoints (`--prompt-cache-uniform`) and sessions saved to disk. | **Never run on a GPU.** 120 CPU tests pass. The disk part cannot work on a layer split: the session format refuses it. |
| `parked/hc-pad` | A pinned-staging path for host copies (`hc_rows.hpp`, `STRATA_HC_PIN_CHECK`). | The experiment it came from is dead (padding weight rows: BF16 -1%, int8 best with no padding). The ledger calls the pinned path "the useful leftover" of that branch, next to the host-page faults of 11-05. Not in `main`. |
| `parked/dsv41-mm` | Faster prompt math for the DeepSeek V4.1 engine on gfx1030: FP16 GEMMs on a tuned rocBLAS table, int8 expert tiles. | Prompt speed 109.5 to 180.8 tok/s at 1K tokens and 148.3 to 271.8 at 8K. Both steps change the output and the quality check was never done. **Strata dropped the DeepSeek engine on 2026-11-11**, so this has nothing to run in. |

## Dead: tried, and the reason it is not in `main`

| Branch | What it tried | What happened |
|---|---|---|
| `basalt/pool-fuse` | Run two CPU expert-pool phases as one. | Same bits, no speed: CPU pool 3.21 to 3.13 ms a step, decode 65.5 to 65.9 tok/s, less than the spread between two loads. |
| `basalt/stop-bound` | Ornith: keep no drafted tokens past the end of a reply. | Changes nothing with the settings in use: with `--draft-vocab 32768` the drafter cannot propose an end token. 12 two-turn chats reused their cache identically. |
| `basalt38/cpu-iq` | AVX-512 version of the IQ4_NL down rows on the CPU (from #4763). | Never compiled. Upstream later dropped the same idea as 5-11% slower on Zen 4 (6368dc68a). |
| `basalt38/dflash2` | Make the block drafter DFlash2 beat MTP. | Lost every decode test: agent 101.8 against 118.4 tok/s (-14%); full 7-draft block 96.0 against 113.8 (-16%). It only won prompt reading (+4%). |
| `basalt38/gdn` | Seven reorderings of small GPU steps in the verify stage and the drafter. | None faster against 67.0-67.2 tok/s. `STRATA_GDN_LAZY_COMMIT` -1.2%, `STRATA_QSA_QUERY_FIRST` -0.6%, the others level. |
| `basalt38/gdn-life` | GDN prompt recurrence in fewer registers (220 to 186). | The kernel alone is 3.4-4.9% faster; the 36K prompt is not: 2698.5 against 2673.2 tok/s, inside `main`'s own 1.54% spread. |
| `basalt38/gdn-prefill` | Half-precision GDN prompt kernels ("dot2", "WY"). | Slower than the old kernel timed alone: 1.435 to 1.704 ms at 2048 tokens (dot2), 1.441 to 1.517 ms (WY). The rocBLAS table made on this branch is in `main` (324ff5438). |
| `basalt38/iq-signed` | IQ3_XXS gate/up from a signed codebook (`STRATA_IQ_SIGNED_CB`). | Same bits. Kernel 4.4-6.0% faster at 3-8 tokens, 3.7% slower at 1. Engine +0.10%. The decode expert kernels already run at the card's memory speed. |
| `basalt38/kern` | Seven kernel tweaks from the Basalt fork. | Five measured on the model: nothing (66.9-67.1 against 67.0-67.2 tok/s), and `STRATA_EMBED_HOT` changed the text. `STRATA_COMBINE_HOIST` was level alone (4.347 to 4.342 us). `STRATA_Q6K_SPLIT` is faster alone, but no model pack here has Q6_K experts. |
| `basalt38/pf-mmvq` | MMVQ instead of the GEMM for very short prompts (`STRATA_PF_MMVQ`). | Wins some shapes at 32 tokens and loses every shape from 64 up, by as much as 6.67x at 512. |
| `basalt38/pl-early-ple` | Raise the PLE flag earlier, as a cure for the 0.3-4 s stalls. | The stalls stayed: 4 stalls with the flag against 6 without on agent, 4 against 4 on edits. Theory falsified. The cause was the kernel driver freezing GPU queues when host pages move; `--resident-experts` and `STRATA_HOST_IMMUNE=1` fixed it. |
| `basalt38/pl-undo-keep-gdn` | Skip restoring GDN state that was already right after a rejected draft. | Exact, and worth +0.1% (149.0 to 149.1 tok/s). The work it skips was already hidden behind other work. |
| `basalt38/verify267` | A guessed fix for hang #267: keep the PLE table locked in RAM. | The hang did not happen in any of 9 runs, so the fix proved nothing, and its 26.8 GiB lock left 0.26 GiB of RAM free. The real cause was fixed elsewhere (row above). |
| `mtp/native-experts` | Drafter experts in the main model's weight formats. | It worked (11 of 11 tests). The drafter it was for was dropped (flat on agent, -1% on edits, +675 MiB on card 1). `main` later got upstream's own loader (dceb034d5). |
| `basalt38/mtp-top4` | Record the drafter's 2nd to 4th guesses (`STRATA_MTP_TOP4`). | The runner-up is right on 36.0% of agent misses. Using that needs a tree verifier for at most +2.0% on agent and nothing on edits. Not built. |
| `basalt38/bundle1` | One build with three finished speedups plus the owner's vendor patches. | The winners are in `main` (int8 hyper-connection reads +7.5% agent, T1 diet +0.3%). The 4-bit drafter was dropped (row above). All of it together did not fit on card 1. |
| `basalt38/ep` | Expert parallelism (#5036) instead of the layer split. | Paper only, nothing ported. Modeled at 131-144 tok/s on agent against about 150 live. |
| `basalt38/pf-tail` | A small last prompt chunk (`STRATA_PREFILL_TAIL`). | Never run on a GPU. Its own model predicts it saves a net 83 ms on the final drain, and the coordinator's check predicted nothing. |
| `basalt38/pr-port2` | Three head-kernel ideas from llama.cpp pull requests. | No win against 151.60 tok/s: `STRATA_HEAD_Q8X4` 151.66, `STRATA_HEAD_NARROW` 151.58. `STRATA_DQ_MMV` changed the text in 2 of 6 cases. |
| `cx/mtp-adaptive`, `pr2529` | The engine picks its own draft window size (#2529). | Slower here: greedy 126.28 to 117.43 tok/s (-7.01%). Its author measured about +5% on a GTX 1080 Ti. |
| `cx/pr2231-final`, `pr2231` | A bundle of kernel speedups written for an RX 7900 XTX (#2231). | +0.2% here (126.8 to 127.1 greedy); one of its switches lost 2.77%. Its author measured +11.7% on his card. |
| `cx/pr3381-3343` | An earlier port of the prompt attention kernel `STRATA_PROMPT_ATTN_RDNA2` (#3381). | Slower here: 4K -1.63%, 16K -1.66%, 32K -1.96%; the dot4 prompt path was already better. `main` carries a later port of the same switch from 12-06, off by default and not measured on these cards. |
| `port/mega`, `stranded/mega` | Persistent kernels for Ornith 122B two-card decode. | Correct and no faster: 96.6 tok/s plain, 96.4 persistent. It cannot run with `TP_BRANCHES`, so in practice chat decode was 91.0 against 103.8. |
| `stranded/hyfast` | A model-file check, first step of another project. | Cannot build: it includes a header that no commit adds. |
| `pr2226` | A follow-up to the persistent hyper-connection read (#2226): build on gfx12, reset after a timed-out read. | The feature itself is in `main`. Upstream solved the gfx12 build its own way the same day (595686f6a) and the reset code never landed. No speed direction: -1.0% and +0.1%. |
| `lane/dsv41-engram` | DeepSeek engine: faster reads of its on-disk table. | Disk waits fell, speed did not: 61.786 to 61.551 tok/s. The engine is gone from Strata. |
| `lane/dsv41-prof` | DeepSeek engine: profiler fix, and skipping an empty CPU handshake. | The skip changed nothing where it acts (6.900 to 6.940 ms); four hardware queues were 8.0% slower. The engine is gone from Strata. |
| `lane/dsv41-tp` | DeepSeek engine: tensor parallel on a model whose FFN splits into 9 blocks. | Never run in the engine. The engine is gone from Strata. |

Two stashes were in the clone as well. One was a local hack to get a build through an upstream sync (an `#ifdef` commented
out). The other was a Q8 bit-plane head kernel that was never compiled.

## The MTP drafter campaign (`basalt38/mtp-quant`, 11-04 and 11-05)

One result came out of it: the GPTQ-rounded 2-bit drafter, in use since. Everything else lost to it or stayed on paper.

| Tried | Result |
|---|---|
| GPTQ rounding of the 2-bit drafter experts | **Adopted.** +2.0% agent (151.90 against 148.99 tok/s), same size, same VRAM, edits unchanged (-0.01%). |
| All-4-bit drafter ("q4n") | Led three windows (+2.3%, +2.5%, +1.4%), then failed the deciding one: flat on agent, -1% on edits, +675 MiB on card 1. |
| Upgrading only the most-used experts to 4-bit; reweighted 2-bit; 4-bit projections | All below plain GPTQ: +1.2% and +1.6% at more memory, +0.8%, -1.3%. |
| Calibrating on a broader 45-prompt corpus | No better: -0.2% against the adopted drafter. |
| IQ2_XXS gate/up (38 MiB smaller) | +1.1% against GPTQ's +2.0%. |
| 2-bit gate/up with a 4-bit down matrix | Better on paper (+2.5%), slower in the engine: -1.3%, its rounds are 3% longer. The custom kernel for it was designed and never written. |
| Training the scale factors (QAT) | No better than its starting point; the higher learning rate diverged. |
| A shorter draft vocabulary | Every shorter list loses accepted length: -1.8% at 32,768 rows, -7.5% at 16,384, and 10-22% on edits. |
| A trained adapter on the drafter | Memorises its training set (+77%) and is 34-36% worse on unseen data. |
| The drafter's second guess | Right on 36-42% of misses; parked with `mtp-top4` (table above). |
| Other target models and quants | Measured, nothing switched: abliteration costs acceptance (2.451 tokens a round against 2.552 at the same quant), smaller quants are faster and worse. |

The offline replay used to rank these was too kind: "Offline gains are NOT decision-grade below ~3%."

## Already in `main`

Nothing to recover: the code is in `main`, and what stayed behind was a report, a doc paragraph or a copy from before a
rebase.

`cl-hcdown/1020`, `cl-mlock/1020`, `cl-nodes/1020`, `cl-perm/1020`, `cl-prompt/1020`, `cl-qa/1020`, `cx/deep-ctx`,
`cx/iq-prompt-tile`, `cx/iq2s-decode`, `cx/lookup-resync`, `cx/lookup-resync-final`, `cx/mtp-chain`, `cx/pl-penalties`,
`cx/pr2231-gfx1030`, `integration/gfx1030-sync`, `stack/1020`, `stranded/vis`, `basalt38/integrate`, `basalt38/head`,
`basalt38/bimodal`, `basalt38/live-1105`.
