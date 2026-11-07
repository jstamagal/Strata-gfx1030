// The dense qwen4exp model's shapes (FNX_MODEL=q4d, q4d_engine.cu): every constant the q4d build compiles from, in one place, and
// the GGUF keys each is checked against at load (model.cpp, Model::Model). A new dense qwen4exp model is this header: its GGUF's
// keys in, a rebuild, and the load refuses a file that disagrees.
//
// Sets (cmake -DSTRATA_SPLIT_Q4D_SHAPES=...; or a header tools/split/q4d_shapes.py writes from a GGUF: its path):
//   flashnext   Qwen3.8-Flash-Next's own layers with its shared expert as the dense FFN (the routed experts left out): a dense
//               qwen4exp model that exists today, so every part of the q4d engine runs on real weights against sFNX's Flash-Next
//               engine with the routed experts off (FNX_NO_ROUTED=1) on the same GGUF
//   qwen4_27b   Qwen4 27B, the stand-in until its GGUF is out (11-08): Qwen3.8-27B's dense trunk (5120 wide, 64 layers, 24 query
//               and 4 KV heads of 256, 48 recurrent value heads, FFN 17408) with Flash-Next's qwen4exp extras (4 streams, low
//               rank 320, PLE at layer 1, the 4 x 128 indexer); PLE 32 heads of 160 to tile 5120. Every value is a guess
//               until the file's keys replace it
//
// GGUF key (qwen4exp.*)             constant
//   embedding_length                N
//   general.architecture            Q4D_ARCH (the keys' prefix; "qwen4exp" unless the build defines another)
//   block_count                     NL (+ nextn_predict_layers when the file carries a draft layer)
//   feed_forward_length             FFD            (the dense FFN's width)
//   hyper_connection.count          HC
//   hyper_connection.low_rank       LR
//   ssm.group_count                 NKH            ssm.time_step_rank  NVH      ssm.state_size  HS
//   attention.head_count            NQH            attention.head_count_kv  NKVH   attention.key_length  HD
//   rope.dimension_count            NROT
//   attention.indexer.head_count    QSA_HEADS      attention.indexer.key_length  QSA_KEY   attention.indexer.top_k  QSA_TOP_K
//   ple.layers                      PLE_LAYER (one layer)   ple.ngram_size  PLE_ORDERS   ple.heads_per_ngram  PLE_HPN
//   embedding_length_per_layer_input PLE_DIM
#pragma once

namespace fnx {

#ifndef FNX_Q4D_SHAPES
#define FNX_Q4D_SHAPES 0
#endif
#define FNX_Q4D_FLASHNEXT 0
#define FNX_Q4D_QWEN4_27B 1
#define FNX_Q4D_FILE 2   // a header tools/split/q4d_shapes.py wrote from a GGUF (FNX_Q4D_SHAPES_FILE)

#if FNX_Q4D_SHAPES == FNX_Q4D_FLASHNEXT
constexpr int N = 2560, HC = 4, D = N * HC, LR = 320;
constexpr int NL = 48;
constexpr int NKH = 16, NVH = 48, HS = 128;
constexpr int NQH = 24, NKVH = 2, HD = 256, NROT = 64;
constexpr int FFD = 640;
constexpr int PLE_LAYER = 1, PLE_ORDERS = 3, PLE_HPN = 8, PLE_DIM = 160;
constexpr int QSA_KEY = 128, QSA_HEADS = 4, QSA_TOP_K = 2048;
// the dense FFN's tensors: Flash-Next's shared expert, gated by sigmoid(ffn_gate_inp_shexp . x) as Flash-Next gates it
#define Q4D_FFN_GATE "ffn_gate_shexp.weight"
#define Q4D_FFN_UP "ffn_up_shexp.weight"
#define Q4D_FFN_DOWN "ffn_down_shexp.weight"
#define Q4D_FFN_OUT_GATE "ffn_gate_inp_shexp.weight"
constexpr bool Q4D_FFN_GATED = true;
constexpr const char* Q4D_FFN_KEY = "qwen4exp.expert_shared_feed_forward_length";
#define FNX_Q4D_WIDE 0
#elif FNX_Q4D_SHAPES == FNX_Q4D_QWEN4_27B
constexpr int N = 5120, HC = 4, D = N * HC, LR = 320;
constexpr int NL = 64;
constexpr int NKH = 16, NVH = 48, HS = 128;
constexpr int NQH = 24, NKVH = 4, HD = 256, NROT = 64;
constexpr int FFD = 17408;
constexpr int PLE_LAYER = 1, PLE_ORDERS = 3, PLE_HPN = 16, PLE_DIM = 160;
constexpr int QSA_KEY = 128, QSA_HEADS = 4, QSA_TOP_K = 2048;
#define Q4D_FFN_GATE "ffn_gate.weight"
#define Q4D_FFN_UP "ffn_up.weight"
#define Q4D_FFN_DOWN "ffn_down.weight"
#define Q4D_FFN_OUT_GATE ""
constexpr bool Q4D_FFN_GATED = false;
constexpr const char* Q4D_FFN_KEY = "qwen4exp.feed_forward_length";
#define FNX_Q4D_WIDE 1
#elif FNX_Q4D_SHAPES == FNX_Q4D_FILE
#include FNX_Q4D_SHAPES_FILE
#else
#error "FNX_Q4D_SHAPES: 0 (flashnext), 1 (qwen4_27b) or 2 (FNX_Q4D_SHAPES_FILE)"
#endif
// the GGUF's general.architecture (its keys' prefix)
#ifndef Q4D_ARCH
#define Q4D_ARCH "qwen4exp"
#endif

constexpr int PLE_HEADS = (PLE_ORDERS - 1) * PLE_HPN;   // the PLE row's heads: PLE_HPN for each n-gram order from 2 to PLE_ORDERS
static_assert(PLE_HEADS * PLE_DIM == N, "the PLE gather tiles PLE_HEADS rows of PLE_DIM into one embedding row");
// what the shared engine and the kernels compiled beside it name (Flash-Next's MoE constants): the q4d build routes no experts
constexpr int NEXP = 512, TOPK = 10, FF = FFD < 640 ? FFD : 640, FF_SH = FF;

}  // namespace fnx
