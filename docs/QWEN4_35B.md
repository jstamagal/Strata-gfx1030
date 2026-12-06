# Qwen4-35B-A3B on 3x Tesla V100 (q4_lite)

Qwen4-35B-A3B is the first public model on the `qwen4exp` architecture at the `q4_lite` shape.  The engine has the
shape (`-DSTRATA_GEOMETRY=q4_lite`); the published GGUF needs three conversions first.  This page is the recipe that
ran on 3x V100-PCIE-16GB (GPUs 1-3, 48 GiB total), CUDA 12.6, engine 0.1.73.

## 1. Build

```sh
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j 10
```

## 2. The trunk view and the pack

The published file is `block_count` 41 (40 trunk + the in-file MTP block `blk.40`) and uses llama.cpp's merged
tensors.  Write the 40-block trunk view, then pack it:

```sh
python terminal/tools/qwen4_split_gguf.py \
    --gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --out  qwen4-35b-a3b-trunk40.gguf

python terminal/tools/iq_pack.py \
    --gguf qwen4-35b-a3b-trunk40.gguf --out pack-trunk40 --compat-bf16
```

`qwen4_split_gguf.py` cuts `block_count`, `nextn_predict_layers`, `compress_ratios` and `recurrent_layers` to the
trunk and splits `attn_qkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject` along the output dimension in llama.cpp's
order.  A quantized row is self-contained, so the parts are byte-exact slices of the source - Q8_0/Q5_K/Q4_K/IQ4_XS
bytes are not re-quantized.  The PLE/engram table (`per_layer_token_embd.weight`, 11.5 GB, IQ4_NL) stays in the
original shard 2 and is read with `--ple-gguf`.

## 3. Run

```JSON
{
 "exe": "build-q4lite/strata",
 "args": ["--pack", "pack-trunk40",
          "--native", "qwen4-35b-a3b-trunk40.gguf",
          "--native-dense-gguf", "qwen4-35b-a3b-trunk40.gguf",
          "--ple-gguf", "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
          "--expert-profile", "expert-profile.bin",
          "--expert-cache", "auto", "--prefill", "4096",
          "--max-context", "32768", "--kv", "fp16",
          "--spec", "2", "--vram-reserve-mib", "512"],
 "gpu": [1, 2, 3], "layer_split": "auto",
 "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "STRATA_NO_ARENA_THP": "1"}
}
```

`--native-dense-gguf` must name the trunk view: with only `--native` the engine adds the `--ple-gguf` file to the
dense list as well, and every tensor it holds twice is refused as a duplicate.  `--ple-gguf` is **shard 2** (the
file that holds `per_layer_token_embd.weight`), not shard 1.

The expert profile is a uniform 40 x 256 ranking (the pack's table; `tools/make_profile.py --no-base --n-layer 40 --n-expert 256`).

## 4. Measured

3x V100-PCIE-16GB, layer split 12/14/14 (0-11, 12-25, 26-39), `--kv fp16`, `--prefill 4096`, Q4_K_M.
`tools/strata_bench.py`, 2 runs, thinking off:

| Test | Result |
| --- | --- |
| chat decode (100 tokens) | 100.6-104.3 tok/s, first token 0.30-0.42 s |
| 4K prompt | 2,550-2,626 tok/s, first token 1.55-1.60 s |
| 16K prompt | 4,490-4,756 tok/s, first token 3.41-3.61 s |
| agent turn decode | 98.8 tok/s median, cache hit 70.7% |

Native context (`--max-context 1048576 --kv int8 --kv-resident 20480`): 1,048,576 cells live; a 1,035,830-token
prompt answered its needle correctly after reading 560,694 new tokens at 2,883 tok/s (475,136 reused), 110 tok/s
decode.  480,822-token prompt: 4,583 tok/s, 87 s.  94,518-token prompt: 6,327 tok/s, 15 s.  Pinned K/V for the full
context is 3.09 GiB.

Raw report: [2026-12-03-qwen4-35b-a3b-3x-v100](bench-results/2026-12-03-qwen4-35b-a3b-3x-v100/README.md).

## 5. Not yet

- **MTP drafting.** The published `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` sidecar is a 41-block `qwen4exp` file whose
  block uses `nextn.hc_head_down/up/norm`; the current runtime (`core/mtp.cpp`) is Flash-Next's `fc_*` layout.  The
  engine runs without it (`--spec 2` still gives lookup drafting; 2-5 drafts/check accepted on the probes above).
- **KV formats.** `--kv fp16|int8|fp8|k8v4|q4_0`. Only the 10 full-attention layers have a cache (2 KV heads x 256), so the cache is small: per token 20,480 B in fp16,
  10,560 B in int8 and fp8 (one fp16 scale per 64 values), 8,160 B in k8v4 (int8 K, rotated 4-bit V), 5,760 B in q4_0; at 32K tokens 0.62 / 0.32 / 0.32 / 0.25 / 0.18 GiB, at 256K 5.0 / 2.6 / 2.6 / 2.0 / 1.4 GiB.
  fp8 is E4M3 with the int8 pool layout (CUDA, builds with the q4_lite geometry). Measured on UD-Q4_K_XL (RTX A6000, 36 probes, KL against the fp16-KV run of the same engine):
  int8 0.0070, fp8 0.0080, k8v4 0.0101, q4_0 0.0113; the needle at 4K and 32K is found in every format; int8 prompt processing is the fastest (3,604 against 2,841 tok/s at 32K), decode is the same within noise.
  The recommended default for this path is int8.

## 6. Multi-GPU and parallel slots (all measured)

Every run is `--kv int8`, thinking off, GPUs 1-3 (GPU 0 stays on the production NAMD job), stock `strata_bench.py`
suite unless marked "concurrency" (8 simultaneous 128-token requests through `/v1/chat/completions`).

### Default suite, one request at a time (c=1), 256K context

| Cards | chat decode | 4K prompt | 16K prompt | agent decode |
| --- | ---: | ---: | ---: | ---: |
| 2x V100 | 101.7 tok/s (TTFT 0.28 s) | 2,548 tok/s (1.61 s) | 4,083 tok/s (3.98 s) | 96.7 tok/s |
| 1x V100 | 77.8 tok/s | 2,498 tok/s | 2,606 tok/s | 81.0 tok/s |

Raw reports: [2x V100](bench-results/2026-12-03-qwen4-35b-a3b-2x-v100/README.md),
[1x V100](bench-results/2026-12-03-qwen4-35b-a3b-1x-v100/README.md).

### Parallel streams (3x V100)

| Config | Total KV | Per stream | Aggregate decode | Per stream |
| --- | ---: | ---: | ---: | ---: |
| 4 slots, 256K total | 262,144 | 65,536 | 166.6 tok/s | 47-72 tok/s |
| 8 slots, 256K total (mini) | 262,144 | 32,768 | 205.0 tok/s | 28-50 tok/s |
| 8 slots, 1M total | 1,048,576 | 131,072 | 200.2 tok/s | 24-51 tok/s |

The 8-slot 1M run keeps the K/V in 1.29 GiB of pinned RAM per slot (10.3 GiB total), the expert arena in
RAM, and lands at 10.2 / 11.5 / 13.1 GiB of the three cards' 16 GiB.  Two cards at the same 256K/8 slots:
218.5 tok/s aggregate, 13.9 / 14.5 GiB used.

## 7. 2M total KV across 8 streams (optimization pass)

Target: 8 slots x 262,144 cells = 2,097,152 total, int8 KV, KV pinned in RAM, prefill strong, decode good for
several users.  Config: `strata-qwen4-35b-a3b-2m-8s.json` (8 slots, `--kv int8 --kv-resident 20480
--prefill 2048 --no-prefill-borrow --vram-reserve-mib 256`, `STRATA_BATCH_DECODE_SHARE=2.0`, GPUs 1-3).

`--expert-cache auto` fits **all 10,240 profiled pairs** (3,072 + 3,584 + 3,584 slots, 5.31 / 6.34 / 7.11 GiB), so
no expert misses are left to buy with VRAM; the free 2.4-4.5 GiB per card is prompt-path headroom.  Cards sit at
11.5 / 12.8 / 13.6 GiB of 16.

### Long decode (512 new tokens each)

| Streams | Aggregate | Per stream |
| ---: | ---: | ---: |
| 4 | 145-181 tok/s | 62-75 tok/s (one outlier at 42) |
| 8 | 224-250 tok/s | 35-58 tok/s |

c=4 is the per-stream sweet spot (62-75 tok/s, the 50-60 target at 256K context); c=8 trades per-stream for
aggregate throughput.

### One reader + writers (45K-token prompt while 3 streams decode)

The reader runs at ~5,900 tok/s (7.5 s for 44.6K tokens) and the writers fall to 9-33 tok/s during it (aggregate
28-65 across runs).  This is compute contention, not expert-cache thrash: every expert is resident.  Tried and
measured, none fixed it: `--batch-groups 2` (worse solo), `--prefill 8192` (same prompt speed, worse solo),
`STRATA_BATCH_DECODE_SHARE=2.0` + `--no-prefill-borrow` (no gain here).  Interleaving decode inside a prefill
chunk is the next engine change, not a flag.

## 8. Production profile for 8 concurrent users

`strata-qwen4-35b-a3b-2m-8s.json`: 8 slots x 262,144 (2M total), `--kv int8 --kv-resident 65536`,
`--prefill 2048`, `--no-prefill-borrow`, `STRATA_BATCH_DECODE_SHARE=2.0`, `--vram-reserve-mib 256`, GPUs 1-3.
All 10,240 expert pairs resident; cards at 11.8 / 13.1 / 15.1 GiB of 16.

| Workload (512-token decodes) | Aggregate | Per stream |
| ---: | ---: | ---: |
| 4 streams | 136-176 tok/s | 51-81 tok/s |
| 8 streams | 232-266 tok/s | 38-54 tok/s |

### The known limit: one reader beside writers

A 45K-token prompt read beside 3 decoding streams still slows the writers to 9-33 tok/s (reader ~5,900-6,000
tok/s).  Not a cache problem: every expert is resident.  Measured and rejected: `--batch-groups 2` (solo decode
-25%), `--batch-groups 1` (reader 2,061 tok/s, writers 4.5), `--prefill 512`/8192, decode-share 4.0,
`STRATA_BATCH_YIELD_CHUNKS=1`, and a server-side decode-aware BYIELD (the pipelined read, which is what
`--batch-groups > 1` uses, never yields by design; the non-pipelined path is ~3x slower end to end).

The fix is engine-level continuous batching: split a prefill piece into sub-pieces and run a decode window
between them *inside the pipeline*, with a token budget per step (the SGLang/vLLM chunked-prefill model), not a
timer outside it.  No engine change for this is shipped here; the measurements above are the baseline for it.

## 9. MTP draft layer (the published sidecar)

The published `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` is a full `blk.40` + `nextn.*` block, not Flash-Next's `fc_*`
layout.  `tools/mtp_qwen4_rt.py` converts it into a drafter runtime without engine changes:

- `nextn.eh_proj` `[2N, N]` is split into `fc_embedding` (columns 0..N-1, applied to `enorm(e)`) and `fc_hidden`
  (columns N..2N-1, per hc stream): `eh_proj·[e;h] = E·e + H·h`, which is what the runtime already computes.
- `hc_attn_*` / `hc_ffn_*` become `attn_hyper_connection.*` / `mlp_hyper_connection.*`; the sidecar's fused
  `down_inject` `[hc_dim, hc_lr+hc]` is split into the down matrix and the 4-row inject.
- `nextn.hc_head_*` becomes `hyper_connection_mixer.*`; `ffn_*_shexp` becomes `mlp.shared_expert.*`; the 256 Q8_0
  gate/up/down experts are sliced into the native `[gate | up | down]` blob (0.86 GB).

Run: `python terminal/tools/mtp_qwen4_rt.py --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp/rt`, then
`--mtp mtp/rt --spec 4`.  The drafter is 1.96 GB of VRAM; with `STRATA_MTP_STAGE0=1` it sits on the first card.

Measured (standard suite, c=1, 256K ctx, int8; MTP vs no MTP):

| Cards | chat decode | agent decode | 4K prompt | 16K prompt |
| --- | ---: | ---: | ---: | ---: |
| 2x V100 | 116.8 vs 101.7 tok/s (+15%) | 122.6 vs 96.7 (+27%) | 2,443 vs 2,548 | 3,794 vs 4,083 |
| 1x V100 | 82.7 vs 77.8 (+6%) | 102.5 vs 81.0 (+27%) | 2,406 vs 2,498 | 2,527 vs 2,606 |

Draft acceptance is 40.3% at `--spec 4` (129 drafts, 52 accepted in the smoke request).  Decode-heavy work wins;
long prompts pay a few percent for the verify windows.

Raw reports: [2x MTP](bench-results/2026-12-03-qwen4-35b-a3b-2x-v100-mtp/README.md),
[1x MTP](bench-results/2026-12-03-qwen4-35b-a3b-1x-v100-mtp/README.md).

## 10. Vision (picture reader) on the CPU, resident in RAM

Qwen4-35B-A3B ships `mmproj-BF16.gguf` (0.9 GB, `qwen3vl_merger`).  The reader that works with this model is the
0.2.25 own-tower `strata-vision` (no llama.cpp inside); the 0.1.59 `strata-vision` binary fails on the file's
`qwen4` tokenizer ("unknown pre-tokenizer type").  Build it from the source tree:

```sh
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j 8
```

Run it on the CPU and keep it resident (no VRAM, no unload between pictures):

```json
"vision": {
  "exe": "build-vision/bin/strata-vision",
  "mmproj": "mmproj-BF16.gguf",
  "model": "qwen4-35b-a3b-trunk40.gguf",
  "gpu": false, "max_tokens": 300, "threads": 28
}
```

The server adds `--vision` to the engine's arguments when the section is present.  Verified with a four-quadrant
image: "Top-left: Red / Top-right: Green / Bottom-left: Blue / Bottom-right: Yellow", 1.0 s for encode + answer,
reader at 916 MB RSS, `images: true` in `/health`.

### Concurrent read + decode (`STRATA_PIPED_CONCURRENT=1`)

The engine's reader-thread path (`generate.cpp:21161`, documented in BATCHING.md) decodes while a prompt is being
read.  It was not on in the earlier runs; with it on:

| Mixed workload | Writers before | Writers now | Reader now |
| --- | ---: | ---: | ---: |
| 3 writers + one 45K read | 9-33 tok/s | **29-47 tok/s** | 4,442 tok/s (was 5,900) |
| 7 writers + one 45K read | 7-14 tok/s | **22-38 tok/s** | 4,260 tok/s (was 5,900) |

Solo throughput does not regress; the 8-stream 512-token decode reaches **277.7 tok/s aggregate** (best measured),
4 streams 132 tok/s at 53-72 per stream.  The trade is the reader: it reads about 25% slower while the slots
decode.  This is the zero-engine-change answer to "one user reading must not stop the others"; the offline
chunked-prefill work (a decode window between chunks) is only needed if the remaining gap matters.

## 11. Mixed-workload matrix, split balance, and DFlash2

All on the 2M/8-stream config (8 x 256K, int8, KV pinned, MTP, vision, `STRATA_PIPED_CONCURRENT=1`).  Writers
decode a forced 600-token counting prompt (no early EOS); readers send a unique ~45K-token prompt.

| Writers + readers | Writer tok/s each | Reader prompt tok/s |
| --- | ---: | ---: |
| 8 + 0 | **51.7-54.1** (407-412 aggregate steady; 317 on the first run after a restart) | - |
| 7 + 1 | 34.2-37.0 | 3,166 |
| 6 + 2 | 32.4-32.8 | 4,156 / 4,405 |
| 5 + 3 | 34.0-34.4 | 4,210 / 4,446 / 5,188 |
| 4 + 4 | 41.0-41.5 | 4,133-5,201 |

The 8-writer run is the target: **52-54 tok/s per stream at 256K context** (407-412 tok/s aggregate; warm runs).  Readers cost the writers throughput
(they share the cards), but with `STRATA_PIPED_CONCURRENT=1` no writer falls below ~32 tok/s.

**Split balance.** `--layer-split 12,28` (16 layers on CUDA1, 12 on the head card CUDA2) measured 389.9 tok/s
aggregate, 50.4-53.9 per stream - slightly *worse* than the automatic split's steady 407-412.  `--batch-mtp` is
refused on a layer split ("the pipelined groups run no slot drafts") and measured 315.7.  Both stay off.

**DFlash2.** The RadixArk/Qwen4-35B-A3B-Dflash2 checkpoint (395M, 5 GQA layers, taps [19,23,27,31,35], width 8)
packs with the existing `tools/dflash2_pack.py`: 81 tensors, 539.4 MB, taps carried in the pack and read by
`df2.tap_layers()`.  Section 13 has the server keys, the corrected block-input tap and the engine geometry port
that still blocks it; the numbers above are raw decode, no slot drafting.

## 12. 16 x 128K profile (more users, same aggregate KV)

16 slots x 131,072 = 2,097,152 cells total, `--kv int8 --kv-resident 20480`, 16K answer cap, vision off.
The win over the first 16-slot attempt is the **split and the prefill chunk**, not new engine code:

- split **12,28** (CUDA1 layers 12-27, CUDA2 28-39 + head) instead of auto: every stage's expert cache now
  holds all of its pairs (4,096 / 3,072), 16 writers **477.4 tok/s aggregate, 30.6-33.4 per stream** (auto was
  435.9 / 28-30; `--batch-groups 4` was 413.0; prefill 4096 was 425.0; prefill 8192 + kv-resident 65536 was 162.3).
- prefill 2048 stays the best chunk at this slot count.

**Prefill (unique 32K prompts, 8 concurrent):** 5,464-5,817 tok/s per stream, **5,238 tok/s overall**.
**16 streams x ~45.7K-token prompts (64K-context profile):** **5,214 tok/s aggregate prefill**, then **39.4-46.4
tok/s decode per stream (one 88.3 outlier) = 751 tok/s aggregate decode** for 128-token answers.
A fixed prompt sent from 8 streams returns byte-identical answers (conversation-cache hits make its measured
prefill number meaningless, so only the equality is reported).

### 16-slot mix matrix (128K slots, split 12,28, prefill 2048)

Writers force 600-token decodes; readers send unique ~45K prompts. Per-stream figures are each request's own engine
timings.

| Writers + readers | Writer tok/s each | Reader tok/s each |
| --- | ---: | ---: |
| 16 + 0 | 30.6-33.4 | - |
| 15 + 1 | 28.9-33.6 | 4,051 |
| 14 + 2 | 23.5-34.5 | 3,849-3,994 |
| 8 + 8 | **35.1-35.9** | 5,180-6,120 |
| 4 + 12 | **78.2-80.1** | 5,852-6,296 |

The even mix is the best writer experience: eight readers prefilling serially while eight slots decode costs the
writers nothing (35+ tok/s each, above the all-decode 30.6-33.4), and every reader still reads at 5.2-6.1K tok/s.
Fewer writers buy much faster per-stream decode (4+12: 78-80 tok/s). This is the profile to optimize for.

## 13. DFlash2 through the server: a config-chosen pack, the Qwen4 tap, and what still blocks it

Since this section was first written the server takes a run config's own drafter (strata_control/drafting.py):
`"drafting": "dflash2"` with either `"draft_model": "<path>"` or
`"dflash2": {"pack": "<path>", "family": "qwen4", "tap": "block-input"}`.  Naming the pack lifts the
Qwen3.8-Flash-Next family gate for that config only; `pack_ready()` checks the exact file (a whole DF2P v1 pack:
magic, version, an index whose tensors lie inside the file, and its own size + SHA-256 kept in a `.ok` marker
beside it - there is no repository pin to compare a locally made pack with), and nothing is fetched or converted
for it.  The pinned Flash-Next flow is byte-identical when none of the keys is present.  `"tap": "block-input"`
adds the engine's `--draft-tap block-input`.

**The tap is the one thing that had to change in the engine.**  A pinned pack reads each target layer's completed
output, averaged over the hyper-connection streams (`df2_tap_gr`).  The Qwen4/RadixArk checkpoint (and SGLang's
DFLASH taps) was trained on the *next* layer's input instead: after the hyper-connection mix and per-stream
GemmaRMSNorm, immediately before attention, shape [tokens, 2048] - vLLM captures it at `layer + 1`
(`aux_hidden_state_layers`, qwen4_dflash2_taps.diff).  The CUDA/HIP verifier now has `--draft-tap output|block-input`
(core/tap_plan.hpp): the default keeps the measured Flash-Next tap exactly, and block-input takes that tensor from
the verifier's `mixed` buffer of layer `target + 1` and shifts the layer split's per-stage share and slot0 with it.
The Metal engine refuses the flag (its window writes output taps only).

**What still blocks the Qwen4 drafter in Strata's engine (not fixed here):** `Dflash2Drafter::load` refuses the
pack's geometry outright - `NH_ != 32 || NKV_ != 8 || HD_ != 128 || rank_ != 256 || N_ != 2560` - and that is not a
conservative check: the attention kernel is written for 8 K/V heads x 4 query heads (32 queries) and the ring log's
activation row is 2560 bytes.  The Qwen4 pack is 16 heads / 2 K/V heads / hidden 2048.  Running it needs a second
kernel instantiation (64 queries per K/V head, a 2048-byte log row), a port, not a flag.  So a Qwen4 config now
reaches the engine with the right flags and fails there with the engine's own message until that port lands.

**The vLLM Qwen4 notes that do not apply to Strata:** the draft K/V is already a fixed ring (`kRing` 2064 slots per
layer, ~84 MB total, independent of the context; the "1520 MiB of draft head and buffers" in the old log is the
248320-row draft head, not K/V), so there is no full-sequence allocation to cap; the ring is the drafter's own and
has no attention-page divisibility constraint; and the selector reads exactly the rows it computed (`ndraft_`), so
there are no unfilled gathers to clamp.  The one measured opportunity left is QSA index sharing: Strata builds the
top-k per verify row, where vLLM's `index_share_for_mtp_iteration` reuses the anchor's blocks for the draft rows
(a speed/accuracy trade-off to measure, not a correctness fix).  Per-slot DFlash2 drafts on a layer split still
need serial windows (`--batch-groups 1`), where a draft-carrying window holds 8 rows: at 16 slots every row is a
slot's token, so nothing is left to draft with - the reason `--batch-mtp` reads the same there.

## 14. The n-gram (PLE) table is yours: none, any file, the hash that goes with it, and ways to look at it

For work on the table itself (another model's table, a cut one, one you trained or built). The engine takes the file
as it is. It never asks whose table it is.

### The hash follows the table

A table file holds rows. Which rows a token reads is decided by a hash, and a table only means something under the
hash it was filled with. Read under another hash it gives rows that are in range and look like any others, of the
wrong n-grams. Nothing fails. So the engines take the hash from the table, in this order:

1. `--ple-hash`, when you give it.
2. The settings the table file carries in its own metadata: the GGUF keys `<arch>.ple.layer_multipliers`,
   `.head_vocab_sizes` and `.head_offsets` (3, 16 and 16 numbers). The published `Qwen4-35B-A3B-PLE-Q8_0.gguf` carries
   them. A table you build can too, and then pointing at the file is all it takes.
3. The model's own hash.

One line at the start says which hash is used and how the table's row count sits against it. When nobody chose the hash
and the row count is the one another vocab base gives, that line is a warning and names the base.

| `--ple-hash` | The hash |
|---|---|
| `auto` (default) | the table file's own settings, else the model's |
| `model` | the model's own, whatever the table file says |
| `table` | the table file's, and stop when it carries none |
| `base=N[,seed=S][,vocab=V][,eos=E][,layer=L]` | the recipe both published models use, with these numbers; what is left out stays the model's. Head sizes are the 16 primes from N on. Qwen4-35B-A3B is `base=10000000`, Qwen3.8-Flash-Next `base=20000000`; both have seed 1234 and token vocab 248320, so their multipliers are the same |
| `FILE.json` | any hash: `{"layer_multipliers": [3], "head_vocab_sizes": [16], "head_offsets": [16], "eos_token_id": N}` |

What stays fixed: 16 rows a token (8 heads for 2-grams, 8 for 3-grams), the row width (128 values for Qwen4, the n-gram
layer's input divided by 16), and row numbers below 4,294,967,296.

### The options

| Option | What it does |
|---|---|
| `--ple-gguf FILE` | The table: any GGUF with `per_layer_token_embd.weight` of the engine's row width, in a format the reader knows. The row count is the file's own: a row past the end reads as zeros, extra rows are never read. |
| `--no-ple` | No table on purpose: the n-gram layer adds nothing. It wins over `--ple-gguf`. (`strata-q4-lite`; in `strata` it is refused together with `--native`.) |
| `--ple-hash ...` | Above. |
| `--ple-io auto\|direct\|ram\|mmap` | Where the table lives. `mmap` maps it without locking its size in RAM: the quick one while swapping tables. |
| `--ple-trace N` | `strata-q4-lite` only: the running engine prints the rows and the gathered vector of the first N tokens it looks up, with the position and how the call came (a prompt chunk, one token, a verify window). |
| `--ple-any` | `strata` only: take a table shorter than the hash reaches instead of ending the start. |

Host-only looks. They read the model file's header and the table, start no GPU, and exit. `strata-q4-lite` (the
`.strata` builds) and `strata` (the GGUF builds, both shapes) take the same ones, and each prints its own rows.

| Look | What it prints |
|---|---|
| `--ple-info` | the hash in use (where it came from, the multipliers, rows per head and their first row) beside the table's format, rows and size |
| `--ple-rows --ids 1,2,3` | the 16 rows each token reads (`*` = past the table's end); with a table, the gathered vector's norm and first values; and a check that one token at a time gives the same rows |
| `--ple-dump FILE --ids ...` | the gathered rows as float32 `[tokens][16 * width]`: what the engine uploads, before its own transform and the layer's projections |
| `--ple-compare OTHER.gguf --ids ...` | two tables at the same rows: how many tokens differ, the largest difference, the cosine |

The context before the first token is EOS, as at the start of a sequence. `strata` takes the model with `--native`
(its hash); without it the build's own constants stand in.

`tools/ple_probe.py` is the same hash and the same table read in plain Python, with none of the engine's code:
`rows`, `vec`, `check --engine EXE` (the engine's rows and vectors against its own) and `selftest`. Use it as the
reference when you fill a table.

### What was checked (2026-12-06, host only, no GPU)

Tokens 101, 202, 303. At token 303 the first 2-gram head and the first 3-gram head read:

| Hash | Rows | Checked with |
|---|---|---|
| Qwen4-35B-A3B (`base=10000000`) | 316499 and 86356991 | `strata-q4-lite` on `Qwen4-35B-A3B-Balanced.strata`, `strata` (Qwen4 shape) on a Qwen4 GGUF, `ple_probe.py` |
| Qwen3.8-Flash-Next (`base=20000000`) | 493037 and 168741164 | `strata` (Flash-Next shape), `strata-q4-lite --ple-hash base=20000000`, `ple_probe.py` |

- The engines' gathered vectors equal `ple_probe.py`'s read of the same file bit for bit: Qwen4 Q8_0 and the published
  PLE-Q8_0 through `strata-q4-lite`, Flash-Next BF16 through `strata`.
- Small made-up tables whose rows name themselves, read through both engines: a table that carries its own settings,
  one with other multipliers and uneven heads laid out back to front, and the same hash from a JSON file. Rows and
  gathered vectors matched the reference in every case (`tools/ple_probe.py selftest --engine EXE [--model FILE.strata]`).
  The recipe with another seed, EOS and layer gave the reference's rows through `strata-q4-lite`.
- A table of 16,826 rows under Qwen4's hash, with nothing said: the start line warns and names `base=1000`.
- `Qwen4-35B-A3B-PLE-Q8_0.gguf` (the `.strata` set's table) and a Q8_0 table taken from a Qwen4 GGUF set are not the
  same bytes: of 2,000 random rows 1,249 differ, by a few codes each. On these tokens both sit at cosine 0.999985 to
  the BF16 table.
- On these tokens a Qwen4 vector (16 x 128 values) has a norm near 11.0 and a Flash-Next one (16 x 160) near 0.39.

Not run: the engines on a GPU with a foreign table, a foreign hash, or no table; `--ple-trace`.

**The server** passes `--ple-gguf`, `--no-ple`, `--ple-io`, `--ple-hash` and `--ple-trace` to `strata-q4-lite`
unchanged. It never judges the table; it only says so when the file a config names is not on the disk.
