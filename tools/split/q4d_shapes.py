#!/usr/bin/env python3
"""A dense qwen4exp GGUF's shapes as q4d's shape header (src/split/src/q4d_shapes.hpp's constants), for a build of that model:

  q4d_shapes.py FIRST_SHARD.gguf OUT.hpp
  cmake ... -DSTRATA_SPLIT_MODELS=q4d -DSTRATA_SPLIT_Q4D_SHAPES=/abs/path/OUT.hpp

Reads the metadata (the first shard) and the tensor names (every shard), writes the constants, and says what it cannot take: a
file the engine cannot run fails here, not at load. The engine checks the same keys again when it loads the file.
gguf-py: GGUF_PY (a llama.cpp checkout's gguf-py), else ~/Repos/llama.cpp-ggml-org/gguf-py.
"""
import glob
import os
import re
import sys

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/Repos/llama.cpp-ggml-org/gguf-py")))
import gguf  # noqa: E402


def main(path, out):
    r = gguf.GGUFReader(path)
    kv = {}
    for k, f in r.fields.items():
        if k.startswith("tokenizer."):
            continue
        try:
            kv[k] = f.contents()
        except Exception:
            pass
    arch = kv["general.architecture"]
    p = arch + "."
    names = set(t.name for t in r.tensors)
    m = re.match(r"(.*-)(\d{5})(-of-)(\d{5})(\.gguf)$", path)
    if m:
        for s in sorted(glob.glob(m.group(1) + "?????" + m.group(3) + m.group(4) + m.group(5))):
            if s != path:
                names |= set(t.name for t in gguf.GGUFReader(s).tensors)

    def k(name, default=None):
        v = kv.get(p + name, default)
        if v is None:
            raise SystemExit(f"{path}: no {p}{name}")
        return v

    bad = []
    nn = int(k("nextn_predict_layers", 0))
    NL = int(k("block_count")) - nn
    N, HC, LR = int(k("embedding_length")), int(k("hyper_connection.count")), int(k("hyper_connection.low_rank"))
    NKH, NVH, HS = int(k("ssm.group_count")), int(k("ssm.time_step_rank")), int(k("ssm.state_size"))
    NQH, NKVH, HD, NROT = int(k("attention.head_count")), int(k("attention.head_count_kv")), int(k("attention.key_length")), int(k("rope.dimension_count"))
    if int(k("attention.value_length")) != HD:
        bad.append("value_length != key_length")
    if int(k("ssm.inner_size")) != NVH * HS:
        bad.append("ssm.inner_size != time_step_rank x state_size")
    if int(k("full_attention_interval")) != 4:
        bad.append("full_attention_interval is not 4 (is_attn: every fourth layer)")
    if int(k("ssm.conv_kernel", 4)) != 4:
        bad.append("ssm.conv_kernel is not 4")
    QSA_HEADS, QSA_KEY, QSA_TOP_K = int(k("attention.indexer.head_count")), int(k("attention.indexer.key_length")), int(k("attention.indexer.top_k"))
    ple_layers = list(k("ple.layers"))
    if len(ple_layers) != 1:
        bad.append(f"ple.layers {ple_layers}: the engine runs one PLE layer")
    PLE_ORDERS, PLE_HPN, PLE_DIM = int(k("ple.ngram_size")), int(k("ple.heads_per_ngram")), int(k("embedding_length_per_layer_input"))
    if (PLE_ORDERS - 1) * PLE_HPN * PLE_DIM != N:
        bad.append(f"the PLE gather ({PLE_ORDERS - 1} orders x {PLE_HPN} heads x {PLE_DIM}) does not tile the width {N}")
    # the FFN: a dense one (ffn_gate/up/down), or a shared expert alone (ffn_*_shexp, gated by ffn_gate_inp_shexp)
    if "blk.0.ffn_gate.weight" in names and "blk.0.ffn_up.weight" in names and "blk.0.ffn_down.weight" in names:
        ffn = ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "", "false", p + "feed_forward_length")
        FFD = int(k("feed_forward_length"))
    elif "blk.0.ffn_gate_shexp.weight" in names and not any("_exps." in n for n in names):
        ffn = ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight",
               "true" if "blk.0.ffn_gate_inp_shexp.weight" in names else "false", p + "expert_shared_feed_forward_length")
        FFD = int(k("expert_shared_feed_forward_length"))
    else:
        raise SystemExit(f"{path}: no dense FFN (blk.0.ffn_gate/up/down.weight) and not a shared expert alone: not a dense qwen4exp file "
                         "(a file with routed experts runs on strata-split-N, the Flash-Next engine)")
    if any(n.startswith("blk.0.ffn_gate_up") for n in names):
        bad.append("a merged ffn_gate_up weight: the loader reads gate and up apart")
    for d, what in ((NQH, "query heads"), (NKVH, "KV heads"), (NKH, "key heads"), (NVH, "value heads")):
        if d % 2:
            bad.append(f"{what} {d} do not split over two cards")
    if bad:
        raise SystemExit(f"{path}: " + "; ".join(bad))
    wide = 1 if N >= 5120 else 0
    src = f'''// q4d's shapes for {os.path.basename(path)} (tools/split/q4d_shapes.py; general.architecture {arch}): build with
// -DSTRATA_SPLIT_Q4D_SHAPES=<this file>. The engine checks these against the file's keys at load.
constexpr int N = {N}, HC = {HC}, D = N * HC, LR = {LR};
constexpr int NL = {NL};   // block_count {NL + nn} less {nn} draft layer(s)
constexpr int NKH = {NKH}, NVH = {NVH}, HS = {HS};
constexpr int NQH = {NQH}, NKVH = {NKVH}, HD = {HD}, NROT = {NROT};
constexpr int FFD = {FFD};
constexpr int PLE_LAYER = {ple_layers[0]}, PLE_ORDERS = {PLE_ORDERS}, PLE_HPN = {PLE_HPN}, PLE_DIM = {PLE_DIM};
constexpr int QSA_KEY = {QSA_KEY}, QSA_HEADS = {QSA_HEADS}, QSA_TOP_K = {QSA_TOP_K};
#define Q4D_FFN_GATE "{ffn[0]}"
#define Q4D_FFN_UP "{ffn[1]}"
#define Q4D_FFN_DOWN "{ffn[2]}"
#define Q4D_FFN_OUT_GATE "{ffn[3]}"
constexpr bool Q4D_FFN_GATED = {ffn[4]};
constexpr const char* Q4D_FFN_KEY = "{ffn[5]}";
#define Q4D_ARCH "{arch}"
#define FNX_Q4D_WIDE {wide}   // the 27B's kernel choices (kernels.cu) for a model this wide
'''
    open(out, "w").write(src)
    print(src)
    print(f"draft layer: {'blk.%d (nextn)' % NL if nn and ('blk.%d.nextn.eh_proj.weight' % NL) in names else 'none in this file'}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
