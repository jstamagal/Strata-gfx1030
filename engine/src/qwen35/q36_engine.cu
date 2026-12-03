// src/qwen35/q36_engine.cu - strata-q36: the engine path for Qwen3.6-35B-A3B (GGUF architecture qwen35moe),
// NEW-MODELS-PLAN.md T1.  A driver of its own beside Flash-Next's (generate/verify/prefill stay untouched, so the
// Flash-Next identity gate cannot move), built from Strata's kernels:
//
//   * weights straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ), the 1-D tensors and
//     the F32 projections (ssm_alpha/beta, the router, the shared-expert gate) as f32, the routed experts repacked at
//     load into native expert blobs [gate | up | down] per (layer, expert) for `native_expert_grouped`;
//   * the plain pre-norm residual layer driver: x += mixer(rms(x) * attn_norm); x += moe(rms(x) * post_attention_norm);
//   * GDN: fused conv + L2 and the fused step with the SiLU-gated norm (per token, the state carried);
//   * attention without an indexer: dense, 16 query heads over 2 KV heads, split-K over 256-cell chunks with a
//     log-sum-exp merge, causal for a batch of queries (the prompt) and for one (decode);
//   * MoE: the native router (256 / top-8), the experts grouped per expert on the device (one weight read per expert
//     for the whole batch), the shared expert with its sigmoid gate, the native combine;
//   * the prompt read in chunks of --chunk tokens through the same driver (batched matmuls, ncols <= 8 per launch);
//   * decode one token at a time from a captured graph (positions on the device), or with --no-graph eagerly.
//
// Modes: --serve (serve/server.py's engine protocol: READY / GEN / T / DONE / STOP / PP), --tokens IDS [--n N]
// [--force IDS] [--dump-full-logits F] (tools/qwen35/kl.py's reference interface), --bench-pp N / --bench-tg N.
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/q36_prompt_route.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/fused_tile_rule.hpp"
#include "strata/prefill/own_only_switches.hpp"
#include "strata/core/volta_forever.hpp"
#include "strata/prefill/moe_fused_q36.hpp"
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/qwen35/context_fit.hpp"
#include "strata/qwen35/engine.hpp"
#include "strata/qwen35/sampling.hpp"
#include "strata/qwen35/expert_info.hpp"
#include "strata/qwen35/hybrid_fit.hpp"
#include "q36_kernels.cuh"
#include "q36_pack.hpp"
#include "q36_rope.cuh"
#include "q36_q4_dense.cuh"
#include "q36_tp_plan.hpp"
#include "q36_tp_collective.cuh"
#include "q36_tp_moe_join.cuh"
#include "q36_tp_fuse2.cuh"
#include "q36_tp_router_pair.cuh"
#include "q36_tp_skew.cuh"
#include "q36_tp_join_row.cuh"
#include "q36_tp_join_fast.cuh"
#include "q36_tp_partial_split.cuh"
#include "q36_tp_fuse3.cuh"
#include "q36_decode.cuh"
#include "q36_tpx_dense_trace.hpp"
#include "q36_experts.hpp"
#include "q36_mtp_policy.h"
#if defined(STRATA_Q36_CPU_POOL)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include "q36_tp_branches.cuh"
#include "q36_tp_launch_stats.cuh"
#include "q36_attn_rows.cuh"

namespace {

using namespace q36attn;

namespace K = strata::kernels;
namespace MMQ = strata::prefill::mmq;
namespace PF = strata::prefill::fused;          // the grouping and the int8 sizes (shape-free)
namespace FQ = strata::prefill::fused_q36;      // the fused kernels for Qwen3.6's shape (CUDA)

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "strata-q36: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::fflush(stdout);                                                                                       \
            std::fflush(stderr);                                                                                       \
            std::_Exit(1); /* exit() would wait on stdin's lock: --serve's reader thread holds it in getline */         \
        }                                                                                                              \
    } while (0)

#include "q36_layer_dump.cuh"

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kConvTile = 16;     // tokens per block of the prompt conv (k_conv_seq tile mode)

// ------------------------------------------------------------------------------------------------ small kernels
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(expf(v)); }

/// y[r] = rms(x[r]) * w, one block per row of n.
__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
/// x[r] += y[r]; h[r] = rms(x[r]) * w (one block per row of n): the residual add and the next norm in one launch.
/// out[r * ld_out + i] = rms(x[r * ldx + ..]) * w (one block per row of n): a norm into a slice of a wider row.
__global__ void k_rms_ld(const float* x, int ldx, const float* w, float* out, int ld_out, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
#include "q36_mtp_fuse.cuh"
__global__ void k_add_rms(float* x, const float* y, const float* w, float* h, int n, float eps) {
    __shared__ float sh[kThreads];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = xr[i] * r * w[i];
}
/// The MoE block's end for one token row (block per row): x += sum_k w_k part_k (in pick order, FMA after the first
/// product, as native_moe_combine) + sigmoid(sgate) * shared; then, with `wn`, h = rms(x) * wn (the next layer's
/// attention norm).  Replaces combine + gate + add + rms.
__global__ void k_moe_out(float* x, const float* parts, const int32_t* prow, const float* wts, int K_,
                          const float* shared, const float* sgate, int sg_stride, const float* wn, float* h, int n,
                          float eps) {
    __shared__ float sh[kThreads];
    __shared__ const float* pk[16];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)   // pick k's row: t * K + k, or its sorted row (`prow`, the prompt's MMQ order)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigm(sgate[(size_t) t * sg_stride]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        const float v = xr[i] + acc;
        xr[i] = v;
        s += v * v;
    }
    if (wn == nullptr) return;
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[(size_t) t * n + i] = xr[i] * r * wn[i];
}
/// GDN alpha and beta for T <= 8 rows in one launch, their epilogues applied: rows [0, HV) of the output are
/// softplus(alpha . x + dt) * ssm_a, rows [HV, 2 HV) sigmoid(beta . x).  Warp per row (grid (ceil(2 HV / 8), T)).
__global__ void k_gdn_ab(const float* Wa, const float* Wb, const float* x, const float* dt, const float* ssm_a,
                         float* alpha, float* beta, int n_in, int HV) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= 2 * HV) return;
    const bool isb = o >= HV;
    const int r = isb ? o - HV : o;
    const float4* wr = (const float4*) ((isb ? Wb : Wa) + (size_t) r * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane != 0) return;
    if (isb) beta[(size_t) blockIdx.y * HV + r] = sigm(acc);
    else alpha[(size_t) blockIdx.y * HV + r] = softplus(acc + dt[r]) * ssm_a[r];
}
__global__ void k_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
__global__ void k_swiglu(const float* g, const float* u, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
/// y[t][o] = W[o] . x[t] for f32 W [n_out][n_in], n_in a multiple of 128: one warp per row, float4 loads, 8 rows per
/// block (grid (ceil(n_out / 8), T)).
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = (const float4*) (W + (size_t) o * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
unsigned rows8(int n) { return (unsigned) ((n + 7) / 8); }
/// GDN gate / beta in place for T rows of HV: alpha -> softplus(alpha + dt) * ssm_a, beta -> sigmoid(beta).
__global__ void k_gdn_gb(float* alpha, const float* dt, const float* ssm_a, float* beta, int HV, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HV * T) return;
    const int h = i % HV;
    alpha[i] = softplus(alpha[i] + dt[h]) * ssm_a[h];
    beta[i] = sigm(beta[i]);
}
/// sh[t] *= sigmoid(gate[t]) (the shared expert's scalar gate), rows of n.
__global__ void k_gate_rows(float* sh, const float* gate, int n, int T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n * T) return;
    sh[i] *= sigm(gate[i / n]);
}

/// The attention layer's per-token preparation for T rows at positions *pos0 + t: q (from the [q | gate] pairs) and k
/// RMS-normed per head with their weights, NEOX RoPE over the first n_rot dims, k / v into the cache, the gate kept.
/// Rotary position of a cell: the cell itself (text) plus *rdelta (what the pictures before a text run did not use
/// of their cells, see mrope), or, with `mtab` (a request's prompt cells, device int32 [cell][3] = t, h, w), the
/// interleaved M-RoPE position (llama.cpp's IMROPE with sections 11 / 11 / 10: pair p takes stream p % 3).
/// SCALED: --rope-scaling linear / yarn (q36_rope.cuh).  --kv-resident: each K / V row also into the session's ring.
/// grid (H + HKV, T), block 256 (HD <= 256).
template <bool SCALED>
__global__ void k_attn_prep(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                            float* q, float* gate, float* kc, float* vc, int H, int HKV, int HD, int n_rot,
                            const int32_t* pos0, int ctx, float base, float eps, const int32_t* rdelta,
                            const int32_t* mtab, RowSel rs, strata::kernels::RopeKernelArgs rope, KvStream stream) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    if (rs.kc) {
        kc = rs.kc[rs.slot[t]];
        vc = rs.vc[rs.slot[t]];
        if (rs.kc_hot) {
            stream.khot = rs.kc_hot[rs.slot[t]];
            stream.vhot = rs.vc_hot[rs.slot[t]];
        }
    }
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    // An int8 K / V row takes its scale from a block-wide (Int8) or 64-value (Int8G64) max: every thread of the block
    // must reach it, so the threads past HD stay (with zeros) instead of returning here.
    const bool int8_kv = !isq && (rs.cache_type == KvType::Int8 || rs.cache_type == KvType::Int8G64);
    if (i >= HD && !int8_kv) return;
    float v = i < HD ? buf[i] : 0.f;
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? __ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        if constexpr (SCALED) strata::kernels::rope_scaled_angle(theta, rope.freq_scale, rope.corr_low, rope.corr_high,
                                                                    rope.ext_factor, rope.attn_factor, p, cs, sn);
        else sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H;
        const size_t row = (size_t) kh * ctx + pos;
        const float vv = i < HD ? vx[((size_t) t * HKV + kh) * HD + i] : 0.f;
        // --kv-resident: the same row into the ring (cell pos at pos % resident) beside the host copy
        const bool ring = stream.resident > 0 && stream.khot != nullptr;
        const size_t hrow = ring ? (size_t) kh * stream.resident + (size_t) (pos % stream.resident) : 0;
        if (rs.cache_type == KvType::F32) {
            kc[row * HD + i] = v;
            vc[row * HD + i] = vv;
            if (ring) {
                stream.khot[hrow * HD + i] = v;
                stream.vhot[hrow * HD + i] = vv;
            }
        } else if (rs.cache_type == KvType::F16) {
            reinterpret_cast<__half*>(kc)[row * HD + i] = __float2half(v);
            reinterpret_cast<__half*>(vc)[row * HD + i] = __float2half(vv);
            if (ring) {
                reinterpret_cast<__half*>(stream.khot)[hrow * HD + i] = __float2half(v);
                reinterpret_cast<__half*>(stream.vhot)[hrow * HD + i] = __float2half(vv);
            }
        } else if (rs.cache_type == KvType::Int8) {
            const float km = block_max(fabsf(v), sh), vm = block_max(fabsf(vv), sh);
            const float ks = km > 0.f ? km / 127.f : 1.f, vs = vm > 0.f ? vm / 127.f : 1.f;
            auto put = [&](float* kb, float* vb, size_t r_) {
                char* kr = reinterpret_cast<char*>(kb) + r_ * kv_row_bytes(rs.cache_type, HD);
                char* vr = reinterpret_cast<char*>(vb) + r_ * kv_row_bytes(rs.cache_type, HD);
                if (i == 0) {
                    *reinterpret_cast<float*>(kr) = ks;
                    *reinterpret_cast<float*>(vr) = vs;
                }
                if (i < HD) {
                    reinterpret_cast<int8_t*>(kr + sizeof(float))[i] = (int8_t) fminf(127.f, fmaxf(-127.f, nearbyintf(v / ks)));
                    reinterpret_cast<int8_t*>(vr + sizeof(float))[i] = (int8_t) fminf(127.f, fmaxf(-127.f, nearbyintf(vv / vs)));
                }
            };
            put(kc, vc, row);
            if (ring) put(stream.khot, stream.vhot, hrow);
        } else {
            // Int8G64: the max of each 64 values from two 32-lane maxima; the scale rounded to half before the codes
            // are taken, so a code times its stored scale is what the quantizer meant
            __shared__ float gk[kThreads / 32], gv[kThreads / 32];
            float ka = fabsf(v), va = fabsf(vv);
            for (int o = 16; o > 0; o >>= 1) {
                ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o, 32));
                va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o, 32));
            }
            if ((i & 31) == 0) {
                gk[i >> 5] = ka;
                gv[i >> 5] = va;
            }
            __syncthreads();
            if (i < HD) {
                const int gi = i / kKvGroup;
                const float ks = __half2float(__float2half_rn(fmaxf(gk[2 * gi], gk[2 * gi + 1]) / 127.f));
                const float vs = __half2float(__float2half_rn(fmaxf(gv[2 * gi], gv[2 * gi + 1]) / 127.f));
                const int kq = ks > 0.f ? max(-127, min(127, __float2int_rn(v / ks))) : 0;
                const int vq = vs > 0.f ? max(-127, min(127, __float2int_rn(vv / vs))) : 0;
                const size_t so = (size_t) (HD / kKvGroup) * sizeof(__half);
                auto put = [&](float* kb, float* vb, size_t r_) {
                    char* kr = reinterpret_cast<char*>(kb) + r_ * kv_row_bytes(KvType::Int8G64, HD);
                    char* vr = reinterpret_cast<char*>(vb) + r_ * kv_row_bytes(KvType::Int8G64, HD);
                    reinterpret_cast<int8_t*>(kr + so)[i] = (int8_t) kq;
                    reinterpret_cast<int8_t*>(vr + so)[i] = (int8_t) vq;
                    if (i % kKvGroup == 0) {
                        reinterpret_cast<__half*>(kr)[gi] = __float2half_rn(ks);
                        reinterpret_cast<__half*>(vr)[gi] = __float2half_rn(vs);
                    }
                };
                put(kc, vc, row);
                if (ring) put(stream.khot, stream.vhot, hrow);
            }
        }
    }
}

/// The routed entries (T tokens x K picks, entry e = t * K + k) grouped per expert, on the device: one group per
/// expert used (ascending id), its blob address, its entries in entry order.  One block.
__global__ void k_group(const int32_t* ids, int n_ent, int K_, int n_expert, const uint8_t* blobs, unsigned long long blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                        int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) x * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// k_group for the hybrid mode: only the entries whose expert has a VRAM slot (slot_of[x] >= 0) are grouped, each
/// group's blob at blobs + slot * blob; the others are the CPU pool's (their rows come from k_merge_cpu).  One block.
__global__ void k_group_hy(const int32_t* ids, int n_ent, int K_, int n_expert, const int32_t* slot_of,
                           const uint8_t* blobs, unsigned long long blob, unsigned long long* grp_ptr, int32_t* grp_start,
                           int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x)
        if (slot_of[ids[e]] >= 0) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) slot_of[x] * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            if (slot_of[ids[e]] < 0) continue;
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// The CPU pool's expert rows into the entries' rows: parts[e] = cpu[e] where miss[e].  grid (n_ent), block 256.
/// A hybrid layer's routing and rows written straight into pinned host memory: a copy command costs its fences
/// (~16-40 us of idle GPU on gfx1030 each), far more than these bytes.  grid1(max(n_ent, n)).
__global__ void k_to_host(const int32_t* ids, int n_ent, const float* h, int n, int32_t* h_ids, float* h_h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h_h[i] = h[i];
    if (i < n_ent) h_ids[i] = ids[i];
    __threadfence_system();
}
/// The CPU half's rows into the entries' rows; `cpu` and `miss` may be pinned host memory (only the missed rows cross
/// the bus then).  grid (n_ent).
__global__ void k_merge_cpu(float* parts, const float* cpu, const int32_t* miss, int n) {
    const int e = blockIdx.x;
    if (!miss[e]) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = cpu[(size_t) e * n + i];
}
/// The prompt attention's FP16 operands: cells [0, P) of each KV head's K / V (cache rows ctx apart) into compact
/// [kvh][P][HD] halves.  STREAM (--kv-resident, P <= the ring): each cell from the ring or its host row (the staging
/// window is not passed: it shares these halves' memory).  grid1(HKV * P * HD).
template <bool STREAM>
__global__ void k_kv_f16(const float* kc, const float* vc, __half* k16, __half* v16, int ctx, int P, int HD, int HKV, KvType type,
                         KvStream stream) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * P * HD) return;
    const int64_t per = (int64_t) P * HD;
    const int64_t kvh = i / per, rest = i % per;
    if constexpr (!STREAM) {
        const size_t src = (size_t) kvh * ctx * HD + rest;
        k16[i] = __float2half(kv_load(kc, src / HD, (int) (src % HD), HD, type));
        v16[i] = __float2half(kv_load(vc, src / HD, (int) (src % HD), HD, type));
    } else {
        const int cell = (int) (rest / HD), d = (int) (rest % HD);
        size_t kr = 0, vr = 0;
        const float* kb = q36kvstream::at(kc, stream.khot, nullptr, (int) kvh, cell, ctx, stream, P, kr);
        const float* vb = q36kvstream::at(vc, stream.vhot, nullptr, (int) kvh, cell, ctx, stream, P, vr);
        k16[i] = __float2half(kv_load(kb, kr, d, HD, type));
        v16[i] = __float2half(kv_load(vb, vr, d, HD, type));
    }
}
/// The prompt's causal softmax: row (h, t) of S (ld floats, P cells) -> softmax(S * scale) over the cells
/// [0, pos0 + t], 0 past them, as FP16 probabilities (S16, the same row offsets, ld halves).  grid (T, H), block 256.
__global__ void k_attn_softmax16(const float* S, __half* S16, int ld, int T, int P, int pos0, float scale) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, h = blockIdx.y;
    const float* row = S + ((size_t) h * T + t) * ld;
    __half* out = S16 + ((size_t) h * T + t) * ld;
    const int n = min(P, pos0 + t + 1);
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, row[p] * scale);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) sum += expf(row[p] * scale - mx);
    sum = block_sum(sum, sh);
    const float inv = 1.0f / sum;
    for (int p = threadIdx.x; p < P; p += blockDim.x) out[p] = __float2half(p < n ? expf(row[p] * scale - mx) * inv : 0.f);
}
/// att *= sigmoid(gate) (the attention output gate), n values.
__global__ void k_gate_mul(float* att, const float* gate, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) att[i] *= sigm(gate[i]);
}

/// Picture rows over the embeddings of a chunk: x[r] = img[map[r]] for the rows with map[r] >= 0 (the rows of a picture's
/// <|image_pad|> cells).  grid (T), block 256.
__global__ void k_put_rows(float* x, const float* img, const int32_t* map, int n) {
    const int r = blockIdx.x;
    const int m = map[r];
    if (m < 0) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[(size_t) r * n + i] = img[(size_t) m * n + i];
}

/// The prompt's routed entries sorted by expert for MMQ: bounds[x] .. bounds[x + 1] are expert x's rows; sorted row r
/// holds entry dst[r] (= t * K + k, the row of the per-slot outputs) of token src[r].  The order inside an expert is the
/// atomics' (no output depends on it: every row's products are its own).  cnt / cur: n_expert ints of scratch.
// map (optional): expert -> the index its entries sort under (the split MMQ order: slots, then host slots)
__global__ void k_route_count(const int32_t* ids, int n_ent, int32_t* cnt, const int32_t* map) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_ent) atomicAdd(&cnt[map ? map[ids[e]] : ids[e]], 1);
}
__global__ void k_route_scan(const int32_t* cnt, int n_expert, int32_t* bounds, int32_t* cur, int32_t* max_rows) {
    if (threadIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_expert; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = max(mx, cnt[x]);
    }
    bounds[n_expert] = pos;
    *max_rows = mx;
}
__global__ void k_route_scatter(const int32_t* ids, int n_ent, int K_, int32_t* cur, int32_t* dst, int32_t* src,
                                int32_t* inv, const int32_t* map) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_ent) return;
    const int r = atomicAdd(&cur[map ? map[ids[e]] : ids[e]], 1);
    dst[r] = e;
    src[r] = e / K_;
    inv[e] = r;   // entry e's sorted row: where its down product lands
}

/// The greedy pick of one logits row: out = argmax (lowest id on ties).  Stage 1: `gridDim.x` blocks each write the
/// best of their stride into (pv, pi); stage 2 (one block, n = the stage-1 block count) reads those.
__global__ void k_argmax(const float* x, int n, int32_t* out, float* pv, int32_t* pi, bool stage2) {
    __shared__ float bv[kThreads];
    __shared__ int bi[kThreads];
    // row blockIdx.y: its logits (stage 1, n = the vocabulary) and its kArgBlocks partials
    x += (size_t) blockIdx.y * (stage2 ? 0 : n);
    pv += (size_t) blockIdx.y * 128;
    pi += (size_t) blockIdx.y * 128;
    out += blockIdx.y;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (stage2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (pv[i] > v || (pv[i] == v && pi[i] < id)) { v = pv[i]; id = pi[i]; }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v) { v = x[i]; id = i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (stage2) *out = bi[0];
        else { pv[blockIdx.x] = bv[0]; pi[blockIdx.x] = bi[0]; }
    }
}
constexpr int kArgBlocks = 128;   // (the row stride of k_argmax's partials)

/// Coupled drafts (Gumbel-max): the noise of token `tok` at cell `pos` of a request, the same bits on the host and the
/// device.  The host samples the target as argmax(log p + G), the MTP block drafts argmax(logit / T + G) with the same
/// G: the target is an exact sample whatever the drafts are, and close distributions give the same token.
__host__ __device__ inline uint64_t q36_mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__host__ __device__ inline float q36_unif(uint64_t seed, int64_t pos, int tok) {
    const uint64_t h = q36_mix(seed ^ q36_mix((uint64_t) pos * 0x100000001B3ull + (uint64_t) tok));
    return ((float) (h >> 40) + 0.5f) * (1.0f / 16777216.0f);
}
/// One block: the noise on the k largest of x (the sampler's top-k; the threshold by bisection on the count), the
/// others out of the draw.  The first kR x blockDim values stay in registers for the 24 counts; wave sums, one
/// barrier a count (the counts are exact, so the threshold is the one a tree of sums finds).
__global__ void __launch_bounds__(1024) k_gumbel(float* x, int n, float inv_t, uint64_t seed, int64_t pos, int k) {
    constexpr int kR = 32;
    __shared__ float red[32];
    __shared__ int cnt[2][32];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nw = blockDim.x >> 5, B = blockDim.x;
    float v[kR];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < kR; ++j) {
        const int i = tid + j * B;
        v[j] = i < n ? x[i] : -INFINITY;
        mx = fmaxf(mx, v[j]);
    }
    for (int i = tid + kR * B; i < n; i += B) mx = fmaxf(mx, x[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o, 32));
    if (lane == 0) red[w] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < nw; ++i) mx = fmaxf(mx, red[i]);
    float lo = mx - 64.f, hi = mx;   // count(x >= lo) >= k, count(x >= hi) >= 1
    for (int it = 0; it < 24; ++it) {
        const float mid = 0.5f * (lo + hi);
        int c = 0;
#pragma unroll
        for (int j = 0; j < kR; ++j) c += v[j] >= mid;
        for (int i = tid + kR * B; i < n; i += B) c += x[i] >= mid;
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o, 32);
        if (lane == 0) cnt[it & 1][w] = c;
        __syncthreads();
        int s = 0;
        for (int i = 0; i < nw; ++i) s += cnt[it & 1][i];
        if (s >= k) lo = mid; else hi = mid;
    }
#pragma unroll
    for (int j = 0; j < kR; ++j) {
        const int i = tid + j * B;
        if (i < n) x[i] = v[j] >= lo ? v[j] * inv_t - logf(-logf(q36_unif(seed, pos, i))) : -INFINITY;
    }
    for (int i = tid + kR * B; i < n; i += B)
        x[i] = x[i] >= lo ? x[i] * inv_t - logf(-logf(q36_unif(seed, pos, i))) : -INFINITY;
}

#include "q36_mtp_conf.cuh"

/// The sampler's penalties on draft logits (sample()'s arithmetic): ids[j] seen cnt[j] times in the window.
__global__ void k_penalize(float* x, int n, const int32_t* ids, const float* cnt, int m, float rep, float freq, float pres) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    const int id = ids[j];
    if (id < 0 || id >= n) return;
    float v = x[id];
    if (rep != 1.f) v = v > 0 ? v / rep : v * rep;
    x[id] = v - (cnt[j] * freq + pres);
}

/// The softmax probability of the largest of x[0 .. n): one block (the drafts' confidence, --spec-min-p).
__global__ void k_top_prob(const float* x, int n, float* out) {
    __shared__ float red[1024];
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, x[i]);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __expf(x[i] - mx);
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = 1.f / red[0];
}

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }

/// out[t][o] = W[o] . x[t] in FP32 for a prompt chunk's small F32 projections (the router, the GDN alpha / beta,
/// the shared expert's gate: n_out <= 256): a (16 TM) x 64 output tile per block, K in steps of 16 through shared
/// memory, TM x 4 outputs per thread (TM = 4 for the router, 1 for the 32-wide alpha / beta: more blocks).  hipBLAS
/// picked 8 x 8 / 16 x 16 tiles for these shapes (~10% of a prompt).  K % 4 == 0.
template <int TM>
__global__ void __launch_bounds__(256) k_sgemm_nt(const float* __restrict__ W, const float* __restrict__ x,
                                                  float* __restrict__ out, int K, int n_out, int T, int ldo, int kz) {
    constexpr int BM = 16 * TM, BN = 64, BK = 16;
    const int kb = blockIdx.z * kz, ke = min(K, kb + kz);   // split-K: this block's K range, its own partial
    out += (size_t) blockIdx.z * T * ldo;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tm = (tid / 16) * TM, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;   // this thread's loads: row lr of each tile, k lk .. lk + 3
    float acc[TM][4] = {};
    for (int k0 = kb; k0 < ke; k0 += BK) {
        if (lr < BM) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + lr < T && k0 + lk < ke) a = *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk);
            As[lk][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        }
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n0 + lr < n_out && k0 + lk < ke) b = *reinterpret_cast<const float4*>(W + (size_t) (n0 + lr) * K + k0 + lk);
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = As[k][tm + i];
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (m0 + tm + i < T && n0 + tn + j < n_out) out[(size_t) (m0 + tm + i) * ldo + n0 + tn + j] = acc[i][j];
}

/// out[i] = the sum of the split-K partials part[z][i] in order (deterministic), n values each.
__global__ void k_sum_splits(const float* part, float* out, int64_t n, int splits) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.f;
    for (int z = 0; z < splits; ++z) a += part[(size_t) z * n + i];
    out[i] = a;
}

/// x f32 -> FP16 bits (the prompt GEMMs' activations).
__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

/// The GDN conv for T tokens in ONE launch (the prompt): one block per 128-channel head, thread = channel, the
/// 3-entry history carried in registers across the tokens and written back at the end; SiLU, then the L2 norm of the
/// q/k heads (block < qk_heads) per token - fused_gdn_conv_l2's arithmetic, token after token.  History [channel][3].
__global__ void __launch_bounds__(128) k_conv_seq(float* hist, const float* qkv, const float* w, float* h, int C,
                                                  int qk_heads, float eps, int T, bool write,
                                                  float* const* hist_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                  const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    __shared__ float part[4];
    if (hist_tab) {   // batch rows, grid y = group: group g's history is session slot_rows[g]'s; its rows are
                      // grow0[g] .. + gcnt[g] - 1 (one row at row g when there are no group arrays)
        const int g = blockIdx.y, r0 = grow0 ? grow0[g] : g;
        hist = hist_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        qkv += (size_t) r0 * C;
        h += (size_t) r0 * C;
    }
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    // TILE mode (a prompt chunk: grid y > 1, no batch tables): the tiles of kConvTile tokens run side by side.  A tile's history
    // is the three inputs before its first token (exactly the values the sequential loop carries); tile 0 reads the old history,
    // and, as the only writer, stores the new one: the last three of (old history, inputs).  The arithmetic per token is the same.
    int t_first = 0, t_end = T;
    const bool tiled = hist_tab == nullptr && gridDim.y > 1;
    if (tiled) {
        t_first = (int) blockIdx.y * kConvTile;
        t_end = min(T, t_first + kConvTile);
        if (t_first == 0 && write) {
            const float o0 = v0, o1 = v1, o2 = v2;
            const float old3[3] = {o0, o1, o2};
            for (int k = 0; k < 3; ++k) {
                const int idx = T - 3 + k;
                hist[c * 3 + k] = idx >= 0 ? qkv[(size_t) idx * C + c] : old3[idx + 3];
            }
        }
        if (t_first > 0) {
            v0 = qkv[(size_t) (t_first - 3) * C + c];
            v1 = qkv[(size_t) (t_first - 2) * C + c];
            v2 = qkv[(size_t) (t_first - 1) * C + c];
        }
        if (t_first >= T) return;
    }
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int t = t_first; t < t_end; ++t) {
        const float x = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = sum / (1.0f + __expf(-sum));
        if (qk) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            __syncthreads();
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write || tiled) return;   // a verify window: the history is commit()'s to move; tiles: tile 0 stored it
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/// The gated delta rule + SiLU-gated norm for T tokens in ONE launch (the prompt): fused_gdn_step_norm's kernel
/// (block = one V head, 128 columns x 4 row groups, state [row][head][col]) with its 32 state rows per thread kept in
/// registers across the tokens.  h (T, C) = q | k | v, gate / beta (T, HV), z / y (T, ZV).
__global__ void __launch_bounds__(512) k_gdn_seq(float* state, const float* h, int C, const float* gate,
                                                 const float* beta, const float* z, const float* gamma, float eps,
                                                 float* y, int h_k, int h_v, int T, bool write,
                                                 float* const* state_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                 const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    constexpr int S = 128, RG = 4, RPG = 32;
    if (state_tab) {   // batch rows, grid y = group (see k_conv_seq)
        const int g = blockIdx.y, r = grow0 ? grow0[g] : g;
        state = state_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        h += (size_t) r * C;
        gate += (size_t) r * h_v;
        beta += (size_t) r * h_v;
        z += (size_t) r * h_v * S;
        if (y) y += (size_t) r * h_v * S;
    }
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { sk[tid] = ht[h_k * S + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0 && y != nullptr) {   // (the commit runs without outputs)
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * ZV + head * S + col];
            y[(size_t) t * ZV + head * S + col] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
        }
        __syncthreads();   // sk / sq / the reductions are rewritten by the next token
    }
    if (!write) return;   // a verify window: the state is commit()'s to write
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

/// The prompt's gated delta rule with more parallelism: a state column's update needs only that column (kv, delta and
/// the output o all reduce over the rows), so a V head splits into kGdnColGroups blocks of 128 / kGdnColGroups columns,
/// each with 16 row groups of 8 rows (512 threads, 8 state values per thread in registers).  Writes the raw outputs
/// o (T, HV * 128); k_gdn_norm applies the SiLU-gated RMS norm.  grid (HV, kGdnColGroups), block (32, 16).
constexpr int kGdnColGroups = 4;
__global__ void __launch_bounds__(512) k_gdn_seq_cols(float* state, const float* h, int C, const float* gate,
                                                      const float* beta, float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = S / kGdnColGroups, RG = 16, RPG = S / RG;
    // two barriers per token (was three): sk / sq are double-buffered, and the output sum of token t is done after token t + 1's first
    // barrier, off the chain of the recurrence (red_o is read between that barrier and the next one, written after it)
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][NC];
    __shared__ float red_o[RG][NC];
    const int head = blockIdx.x, cl = threadIdx.x, rg = threadIdx.y, tid = rg * NC + cl;
    const int col = blockIdx.y * NC + cl;
    const int qh = head % h_k;
    float sv[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sv[r] = base[r * row_stride];
    // the next token's inputs are loaded while this one is computed (the loads were the head of every iteration)
    float nsk = 0.0f, nsq = 0.0f, nvv = 0.0f, ngate = 0.0f, nbeta = 0.0f;
    auto load = [&](int t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { nsk = ht[h_k * S + qh * S + tid]; nsq = ht[qh * S + tid]; }
        nvv = ht[2 * h_k * S + head * S + col];
        ngate = gate[(size_t) t * h_v + head];
        nbeta = beta[(size_t) t * h_v + head];
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const int par = t & 1;
        if (tid < S) { sk[par][tid] = nsk; sq[par][tid] = nsq; }
        const float vcur = nvv, gcur = ngate, bcur = nbeta;
        if (t + 1 < T) load(t + 1);
        __syncthreads();
        if (t > 0 && rg == 0) {   // token t - 1's output
            float oc = 0.0f;
#pragma unroll
            for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
            o_raw[(size_t) (t - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
        }
        const float g = __expf(gcur);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(sv[r], sk[par][rg * RPG + r], kv);
        red_kv[rg][cl] = kv;
        __syncthreads();
        float kv_col = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) kv_col += red_kv[i][cl];
        const float delta = (vcur - g * kv_col) * bcur;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sv[r] = fmaf(g, sv[r], sk[par][rg * RPG + r] * delta);
            o = fmaf(sv[r], sq[par][rg * RPG + r], o);
        }
        red_o[rg][cl] = o;
    }
    __syncthreads();
    if (T > 0 && rg == 0) {   // the last token's output
        float oc = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
        o_raw[(size_t) (T - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = sv[r];
}
/// y = rms(o) * gamma * SiLU(z) per (token, V head): grid (HV, T), block 128.
__global__ void __launch_bounds__(128) k_gdn_norm(const float* o_raw, const float* z, const float* gamma, float eps,
                                                  float* y, int h_v) {
    __shared__ float part[4];
    const size_t i = ((size_t) blockIdx.y * h_v + blockIdx.x) * 128 + threadIdx.x;
    const float oc = o_raw[i];
    float sq = oc * oc;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    const float scale = rsqrtf(ss / 128.0f + eps);
    const float zz = z[i];
    y[i] = oc * scale * gamma[threadIdx.x] * (zz / (1.0f + __expf(-zz)));
}

// ------------------------------------------------------------------------------------------------ the model
struct Mat {
    const uint8_t* d = nullptr;   // device, GGUF blocks
    int type = -1;
    int n_in = 0, n_out = 0;
    std::string name;             // trace label; empty for an absent optional matrix
};

struct Layer {
    bool attn = false;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    // GDN
    Mat qkv, zg, ssm_out;
    const float *alpha = nullptr, *beta = nullptr, *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *ssm_norm = nullptr;
    // attention
    Mat wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // MoE
    const float* router = nullptr;   // [n_expert][N] f32
    float* router_ext = nullptr;     // the same with the shared expert's gate row appended: [n_expert + 1][N]
    Mat sh_gate, sh_up, sh_down;
    const float* sh_gate_inp = nullptr;   // [N]
    K::NativeExpertLayout L;
    uint8_t* blobs = nullptr;   // n_expert blobs, `stride` bytes apart (L.bytes rounded up to whole blocks of every
    size_t stride = 0;          // part's type, so MMQ can step over them by blocks), then kMmqTail zero bytes
                                // (hybrid mode: n_slots slots, see place_experts)
    // the GGUF's expert tensors (the mapped file stays open): place_experts builds the blobs from them
    const uint8_t *src_g = nullptr, *src_u = nullptr, *src_d = nullptr;
    size_t src_gsz = 0, src_dsz = 0;
    uint8_t* hblobs = nullptr;  // hybrid mode: every expert's blob in host memory, `stride` apart
    int tp_rank = -1;           // TP: a half-FF shard of every expert
    q36pack::Cache* cache = nullptr;
    size_t cache_layer = 0;
    std::vector<int> initial_rank;
    bool use_initial_rank = false;
    int n_slots = 0;            // hybrid mode: the experts resident in VRAM
};

struct Model {
    std::shared_ptr<q36pack::Cache> expert_cache;
    mutable q36pack::Trace expert_trace; // observational counters; weights stay const
    strata::core::ModelGeometry g;
    std::shared_ptr<strata::GgufModel> file;   // kept mapped: the experts are placed after the engine's buffers
    bool hybrid = false;                       // not every expert fits in VRAM: slots + the CPU pool
    // the packed Q8_0 decode copies (gguf weights, packed copy, bytes): given back when that lets every expert fit
    std::vector<std::tuple<const uint8_t*, uint8_t*, size_t>> packed;
    std::vector<int> packed_dev;   // the device of each (a layer split)
    // the GGUF-native MTP block (blk.<n_layers>, loaded with --mtp): eh_proj over [enorm(e) | hnorm(h)], then an
    // attention + MoE layer, shared_head_norm, the main head
    bool has_mtp = false;
    Layer mtp;
    Mat eh_proj;
    Mat mtp_head;                 // optional nextn.shared_head_head; otherwise the main head
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shnorm = nullptr;
    const uint8_t* mtp_embd = nullptr; // optional nextn.embed_tokens; otherwise the main table
    int mtp_embd_type = -1;
    size_t mtp_embd_row = 0;
    int64_t top_k = 8;
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64;
    std::vector<Layer> layers;
    const float* out_norm = nullptr;
    Mat head;
    const uint8_t* embd = nullptr;
    int embd_type = -1;
    size_t embd_row = 0;
    // a layer split (--layer-split): the token table on every device (the first device embeds the prompt, the last one
    // the MTP block's tokens); [0] = embd on one device
    std::vector<const uint8_t*> embd_dev;
};

constexpr size_t kMmqTail = 4096;
size_t gcd_sz(size_t a, size_t b) { return b ? gcd_sz(b, a % b) : a; }
size_t lcm_sz(size_t a, size_t b) { return a / gcd_sz(a, b) * b; }
size_t block_bytes(int type) {
    int be = 0, bb = 0;
    return strata::block_geometry((uint32_t) type, be, bb) ? (size_t) bb : 1;
}   // zeroed bytes after the last expert (MMQ reads a little past a matrix)

size_t row_bytes(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE binary16 -> f32 by hand. __ushort_as_half is a __device__ intrinsic and
// upload_f32 runs on the host, so a CUDA toolkit older than 12.5 refuses the
// call; widen the bits here instead, the way bf16_to_f32 does.
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t exponent = (h >> 10) & 0x1f;
    const uint32_t mantissa = h & 0x3ff;
    uint32_t u;
    if (exponent == 0) {
        if (mantissa == 0) {
            u = sign;                                               // +-0
        } else {
            uint32_t m = mantissa, shift = 0;                        // subnormal: normalize it
            while ((m & 0x400) == 0) {
                m <<= 1;
                ++shift;
            }
            u = sign | ((uint32_t) (127 - 14 - shift) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (exponent == 0x1f) {
        u = sign | 0x7f800000u | (mantissa << 13);                   // inf / nan
    } else {
        u = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// A tensor as f32 on the device (F32 as it is, BF16 / F16 widened).
float* upload_f32(const strata::TensorInfo& t, const uint8_t* src) {
    std::vector<float> h((size_t) t.elements());
    if (t.type == 0) std::memcpy(h.data(), src, h.size() * 4);
    else if (t.type == 30)
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 1)   // F16
        for (size_t i = 0; i < h.size(); ++i)
            h[i] = f16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 8 && h.size() % 32 == 0) {
        // Q8_0 (the Q8_0 file stores ssm_alpha / ssm_beta so): blocks of an fp16 scale and 32 int8, widened here
        for (size_t b = 0; b < h.size() / 32; ++b) {
            const uint8_t* q = src + b * 34;
            const float d = f16_to_f32((uint16_t) (q[0] | (q[1] << 8)));
            for (int j = 0; j < 32; ++j) h[b * 32 + j] = d * (float) (int8_t) q[2 + j];
        }
    } else if (((t.type >= 11 && t.type <= 14) || t.type == 23) && h.size() % 256 == 0) {
        // Q3_K..Q6_K, IQ4_XS (mixed GGUFs store ssm_alpha / ssm_beta so): 256-value super-blocks
        static const struct { void (*f)(const uint8_t*, float*); size_t bytes; } kq[] = {
            {strata::dequantize_q3_K, 110}, {strata::dequantize_q4_K, 144}, {strata::dequantize_q5_K, 176},
            {strata::dequantize_q6_K, 210}, {strata::dequantize_iq4_xs, 136}};
        const auto& k = kq[t.type == 23 ? 4 : t.type - 11];
        for (size_t b = 0; b < h.size() / 256; ++b) k.f(src + b * k.bytes, h.data() + b * 256);
    } else {
        std::fprintf(stderr, "strata-q36: %s is %s, expected F32, BF16, F16, Q8_0, Q3_K..Q6_K or IQ4_XS\n", t.name.c_str(), t.type_name());
        std::exit(1);
    }
    float* d = nullptr;
    CK(cudaMalloc(&d, h.size() * 4));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

#if defined(STRATA_Q36_GGML_QUANT)
// ggml's quantizer (ggml-base, where the build has it): the dense requantization of STRATA_Q36_DENSE_Q
extern "C" size_t ggml_quantize_chunk(int type, const float* src, void* dst, int64_t start, int64_t nrows, int64_t n_per_row,
                                      const float* imatrix);

/// STRATA_Q36_DENSE_Q=T (opt-in; 13 = Q5_K, 12 = Q4_K, 6 = Q5_0): a Q8_0 dense matrix requantized to ggml type T at load
/// - fewer bytes read per decode step, the outputs no longer the file's.  Rows on several threads.
std::vector<uint8_t> requant_q8_0(const uint8_t* src, int n_in, int n_out, int type) {
    const size_t rb = row_bytes(type, n_in);
    std::vector<uint8_t> out((size_t) n_out * rb);
    const int nthr = std::max(1, std::min(16, (int) std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int t = 0; t < nthr; ++t)
        th.emplace_back([&, t] {
            std::vector<float> row((size_t) n_in);
            for (int r = t; r < n_out; r += nthr) {
                const uint8_t* q = src + (size_t) r * (n_in / 32) * 34;
                for (int b = 0; b < n_in / 32; ++b) {
                    const uint8_t* blk = q + (size_t) b * 34;
                    const float d = f16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
                    for (int j = 0; j < 32; ++j) row[(size_t) b * 32 + j] = d * (float) (int8_t) blk[2 + j];
                }
                ggml_quantize_chunk(type, row.data(), out.data() + (size_t) r * rb, 0, 1, n_in, nullptr);
            }
        });
    for (auto& x : th) x.join();
    return out;
}
#endif

/// `dev_of` (a layer split): the device of each layer, the MTP block's at [n_layers] (the last device, which also holds
/// the head); empty = the current device for everything.
bool load(const std::string& path, Model& m, std::string& err, bool want_mtp, const std::vector<int>& dev_of = {},
          int n_dev = 1, int tp_rank = -1) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    const strata::GgufModel& gm = *m.file;
    if (!strata::core::geometry_from_gguf(gm.meta(), m.g, m.top_k, err)) return false;
    if (m.g.family != strata::ModelFamily::Qwen35Moe) {
        err = "strata-q36 runs Qwen3.6-35B-A3B (qwen35moe) files only";
        return false;
    }
    size_t checked = 0;
    if (!strata::core::check_gguf_layout(gm, m.g, err, &checked)) return false;
    std::unique_ptr<q36tp::Plan> tp_plan;
    if (tp_rank >= 0) {
        tp_plan = std::make_unique<q36tp::Plan>(m.g);
        m.g = tp_plan->local;
    }
    const auto& g = m.g;
    if (g.head_dim != 256 || g.ssm_state_size != 128 || g.ssm_d_conv != 4 || g.n_expert > 512 || m.top_k > 15) {
        err = "a geometry this driver's kernels do not take (head 256, state 128, conv 4, <= 512 experts, top-k <= 15)";
        return false;
    }
    const std::string p = "qwen35moe.";
    if (const strata::MetaValue* v = gm.meta().get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.dimension_count")) m.n_rot = (int) v->u;
    uint64_t bytes = 0;
    const bool tp_router_alias = tp_rank >= 0 && q36tp::enabled("STRATA_Q36_TP_ROUTER_ALIAS");
    uint64_t tp_saved = 0;
    auto find = [&](const std::string& name, size_t& s) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = gm.find(name, &s);
        if (!t) {
            std::fprintf(stderr, "strata-q36: missing %s\n", name.c_str());
            std::exit(1);
        }
        return t;
    };
    auto f32 = [&](const std::string& name) -> const float* {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        strata::TensorInfo shard = *t;
        const uint8_t* src = gm.shard(s).tensor_data(*t);
        std::vector<uint8_t> data;
        if (tp_plan) data = q36tp::gather(shard, src, tp_plan->slice(name, tp_rank));
        bytes += shard.elements() * 4;
        return upload_f32(shard, data.empty() ? src : data.data());
    };
    auto mat = [&](const std::string& name) -> Mat {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        const uint8_t* src = gm.shard(s).tensor_data(*t);
        strata::TensorInfo shard = *t;
        std::vector<uint8_t> data;
        if (tp_plan) {
            data = q36tp::gather(shard, src, tp_plan->slice(name, tp_rank));
            if (!data.empty()) src = data.data();
            t = &shard;
        }
        Mat w;
        w.name = name;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        if (!K::native_mmvq_supported(w.type)) {
            std::fprintf(stderr, "strata-q36: %s is %s, which the native MMVQ does not take\n", name.c_str(), t->type_name());
            std::exit(1);
        }
        static const int dense_q = std::getenv("STRATA_Q36_DENSE_Q") ? std::atoi(std::getenv("STRATA_Q36_DENSE_Q")) : 0;
#if !defined(STRATA_Q36_GGML_QUANT)
        static const bool dense_q_note = dense_q > 0 &&
            std::fprintf(stderr, "strata-q36: STRATA_Q36_DENSE_Q is ignored: this build has no ggml quantizer\n") > 0;
        (void) dense_q_note;
#else
        if (dense_q > 0 && w.type == 8 && name != "output.weight" && w.n_in % 256 == 0 && K::native_mmvq_supported(dense_q) &&
            row_bytes(dense_q, w.n_in) > 0) {
            const std::vector<uint8_t> rq = requant_q8_0(src, w.n_in, w.n_out, dense_q);
            uint8_t* d = nullptr;
            CK(cudaMalloc(&d, rq.size()));
            CK(cudaMemcpy(d, rq.data(), rq.size(), cudaMemcpyHostToDevice));
            bytes += rq.size();
            w.d = d;
            w.type = dense_q;
            return w;
        }
#endif
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
        bytes += nb;
        w.d = d;
        // STRATA_Q8_PACKED (on by default here): the lossless qs / d plane copy the Q8_0 decode kernels read instead,
        // bitwise the same outputs
        if (w.type == 8 && K::native_q8_0_packed_enabled() && K::native_q8_0_packed_eligible(w.n_in, w.n_out)) {
            std::vector<uint8_t> packed(nb);
            K::native_q8_0_pack_host(src, packed.data(), w.n_in, w.n_out);
            uint8_t* pd = nullptr;
            CK(cudaMalloc(&pd, nb));
            CK(cudaMemcpy(pd, packed.data(), nb, cudaMemcpyHostToDevice));
            K::native_q8_0_packed_register(d, pd, w.n_in, w.n_out);
            m.packed.emplace_back(d, pd, (size_t) nb);
            int dv = 0;
            CK(cudaGetDevice(&dv));
            m.packed_dev.push_back(dv);
            bytes += nb;
        }
        return w;
    };
    auto L = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    m.layers.resize((size_t) g.n_layers);
    // the MTP block whenever the file has one, with or without drafts (--mtp): the VRAM it takes is then the same
    // either way, so the hybrid mode's slot tables - and with them the greedy text - do not depend on --mtp
    (void) want_mtp;
    m.has_mtp = g.n_mtp_layers > 0;
    if (!dev_of.empty() && dev_of.size() != (size_t) g.n_layers + 1) {
        err = "the layer split names " + std::to_string(dev_of.size()) + " layers, the file has " +
              std::to_string(g.n_layers + 1);
        return false;
    }
    const int home = dev_of.empty() ? -1 : dev_of.back();
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) {
        const bool is_mtp = l == g.n_layers;
        if (!dev_of.empty()) CK(cudaSetDevice(dev_of[(size_t) l]));
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];
        y.attn = is_mtp || strata::core::is_qsa_layer(g, l);
        y.attn_norm = f32(L(l, "attn_norm.weight"));
        y.post_norm = f32(L(l, "post_attention_norm.weight"));
        if (!y.attn) {
            y.qkv = mat(L(l, "attn_qkv.weight"));
            y.zg = mat(L(l, "attn_gate.weight"));
            y.ssm_out = mat(L(l, "ssm_out.weight"));
            y.alpha = f32(L(l, "ssm_alpha.weight"));
            y.beta = f32(L(l, "ssm_beta.weight"));
            y.dt = f32(L(l, "ssm_dt.bias"));
            y.ssm_a = f32(L(l, "ssm_a"));
            y.conv = f32(L(l, "ssm_conv1d.weight"));
            y.ssm_norm = f32(L(l, "ssm_norm.weight"));
        } else {
            y.wq = mat(L(l, "attn_q.weight"));
            y.wk = mat(L(l, "attn_k.weight"));
            y.wv = mat(L(l, "attn_v.weight"));
            y.wo = mat(L(l, "attn_output.weight"));
            y.q_norm = f32(L(l, "attn_q_norm.weight"));
            y.k_norm = f32(L(l, "attn_k_norm.weight"));
        }
        y.router = f32(L(l, "ffn_gate_inp.weight"));
        y.sh_gate = mat(L(l, "ffn_gate_shexp.weight"));
        y.sh_up = mat(L(l, "ffn_up_shexp.weight"));
        y.sh_down = mat(L(l, "ffn_down_shexp.weight"));
        y.sh_gate_inp = f32(L(l, "ffn_gate_inp_shexp.weight"));
        CK(cudaMalloc(&y.router_ext, (size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemcpy(y.router_ext, y.router, (size_t) g.n_expert * g.n_embd * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(y.router_ext + (size_t) g.n_expert * g.n_embd, y.sh_gate_inp, (size_t) g.n_embd * 4,
                      cudaMemcpyDeviceToDevice));
        bytes += (size_t) (g.n_expert + 1) * g.n_embd * 4;
        if (tp_router_alias) {
            const size_t nb = (size_t) g.n_expert * g.n_embd * sizeof(float);
            CK(cudaFree((void*) y.router));
            y.router = y.router_ext; // its first n_expert rows are the original F32 router, byte for byte
            bytes -= nb;
            tp_saved += nb;
        }
        // the routed experts: [gate | up | down] per expert, the native expert layout
        size_t sg = 0, su = 0, sd = 0;
        const strata::TensorInfo* tg = find(L(l, "ffn_gate_exps.weight"), sg);
        const strata::TensorInfo* tu = find(L(l, "ffn_up_exps.weight"), su);
        const strata::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
        if (tg->type != tu->type) {
            err = L(l, "ffn_gate_exps / ffn_up_exps differ in type");
            return false;
        }
        if (!K::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff)) {
            err = L(l, "experts are ") + tg->type_name() + "/" + td->type_name() + ", which the native expert kernels " +
                  "do not take (build with -DSTRATA_Q6K_EXPERTS=ON for Q6_K)";
            return false;
        }
        if (tp_plan) {
            int be = 0, bb = 0;
            if (!strata::block_geometry(td->type, be, bb) || g.n_ff % be) {
                err = L(l, "TP expert down split crosses a quant block"); return false;
            }
        }
        y.L = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff);
        const size_t gsz = (size_t) g.n_ff * y.L.gu_row, dsz = (size_t) g.n_embd * y.L.d_row;
        // a stride in whole blocks of both parts' types (MMQ steps over the experts by blocks), 16-byte aligned
        const size_t al = lcm_sz(lcm_sz(block_bytes(y.L.gu_type), block_bytes(y.L.d_type)), 16);
        y.stride = (y.L.bytes + al - 1) / al * al;
        y.src_g = gm.shard(sg).tensor_data(*tg);
        y.src_u = gm.shard(su).tensor_data(*tu);
        y.src_d = gm.shard(sd).tensor_data(*td);
        y.src_gsz = tp_plan ? gsz * 2 : gsz;
        y.src_dsz = tp_plan ? dsz * 2 : dsz;
        y.tp_rank = tp_rank;
    }
    if (home >= 0) CK(cudaSetDevice(home));   // the MTP block's own matrices, the output norm and the head
    if (m.has_mtp) {
        const int64_t l = g.n_layers;
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));
        m.mtp_enorm = f32(L(l, "nextn.enorm.weight"));
        m.mtp_hnorm = f32(L(l, "nextn.hnorm.weight"));
        const std::string norm_name = L(l, "nextn.shared_head_norm.weight");
        if (gm.find(norm_name)) m.mtp_shnorm = f32(norm_name);
        const std::string head_name = L(l, "nextn.shared_head_head.weight");
        if (gm.find(head_name)) m.mtp_head = mat(head_name);
        const std::string emb_name = L(l, "nextn.embed_tokens.weight");
        size_t s = 0;
        if (const strata::TensorInfo* t = gm.find(emb_name, &s)) {
            m.mtp_embd_type = (int) t->type;
            m.mtp_embd_row = row_bytes(m.mtp_embd_type, (int64_t) t->shape[0]);
            const uint64_t nb = strata::tensor_payload_bytes(*t);
            uint8_t* d = nullptr;
            CK(cudaMalloc(&d, nb));
            CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
            m.mtp_embd = d;
            bytes += nb;
        }
    }
    m.out_norm = f32("output_norm.weight");
    m.head = mat("output.weight");
    if (m.has_mtp && !m.mtp_shnorm) m.mtp_shnorm = m.out_norm;
    {
        size_t s = 0;
        const strata::TensorInfo* t = find("token_embd.weight", s);
        m.embd_type = (int) t->type;
        m.embd_row = row_bytes(m.embd_type, (int64_t) t->shape[0]);
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        m.embd_dev.assign((size_t) std::max(1, n_dev), nullptr);
        for (int d_ = 0; d_ < (int) m.embd_dev.size(); ++d_) {
            if (home >= 0 && d_ != home) continue;   // a layer split embeds on the last device (it has the MTP block)
            if (home >= 0) CK(cudaSetDevice(d_));
            uint8_t* d = nullptr;
            CK(cudaMalloc(&d, nb));
            CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
            m.embd_dev[(size_t) d_] = d;
            bytes += nb;
        }
        m.embd = m.embd_dev[(size_t) std::max(0, home)];
        if (home >= 0) CK(cudaSetDevice(home));
    }
    std::fprintf(stderr, "strata-q36: %s: %zu tensors (layout checked), %.2f GiB on the GPU in %.1f s (the routed "
                 "experts are placed after the engine's buffers)\n", path.c_str(), checked, (double) bytes / (1 << 30),
                 ms_since(t0) / 1000.0);
    if (tp_router_alias)
        std::fprintf(stderr, "strata-q36: TP rank %d: STRATA_Q36_TP_ROUTER_ALIAS=1 saved %.1f MiB of dense VRAM\n",
                     tp_rank, tp_saved / 1048576.0);
    return true;
}

int initial_expert(const Layer& L, size_t e) {
    return L.use_initial_rank ? L.initial_rank.at(e) : int(e);
}

/// Expert e of layer L as its native blob [gate | up | down] (L.L.bytes) at dst (host memory).
void expert_blob(const Layer& L, int64_t e, uint8_t* dst) {
    e = initial_expert(L, size_t(e));
    if (L.tp_rank >= 0) {
        const size_t gu = L.src_gsz / 2, dr = L.L.d_row;
        std::memcpy(dst, L.src_g + e * L.src_gsz + L.tp_rank * gu, gu);
        std::memcpy(dst + L.L.up_off, L.src_u + e * L.src_gsz + L.tp_rank * gu, gu);
        for (size_t r = 0; r < L.src_dsz / (2 * dr); ++r)
            std::memcpy(dst + L.L.down_off + r * dr, L.src_d + e * L.src_dsz + (2 * r + L.tp_rank) * dr, dr);
        return;
    }
    std::memcpy(dst, L.src_g + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.up_off, L.src_u + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.down_off, L.src_d + (size_t) e * L.src_dsz, L.src_dsz);
}

#define Q36_PACK_TP 1
#include "q36_pack_runtime.cuh"

// ------------------------------------------------------------------------------------------------ the engine
float* dalloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
template <class T> T* dalloc_t(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

/// A picture in a prompt: its first cell, its rows, and the hash the conversation cache compares it by.
struct ImgKey {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const ImgKey& o) const { return cell == o.cell && n == o.n && hash == o.hash; }
};

struct Engine {
    q36dump::Layers layer_dump;
    void dump_begin(int T, int64_t p0, bool verify, bool mtp = false) {
        if (layer_dump.enabled()) layer_dump.begin((int)m->g.n_embd, (int)m->layers.size(), T, p0, verify, mtp, cur,
            warming, mtp ? tok_m : tok, rows_mode ? d_rcell : nullptr, rows_mode ? d_rslot : nullptr, st);
    }
    const Model* m = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 32768, tmax = 512;
    KvType cache_type = KvType::F16;
    size_t cache_row_bytes() const { return kv_row_bytes(cache_type, (int) m->g.head_dim); }
    float* alloc_cache() const {
        float* p = nullptr;
        CK(cudaMalloc((void**) &p, (size_t) m->g.n_head_kv * ctx * cache_row_bytes()));
        CK(cudaMemset(p, 0, (size_t) m->g.n_head_kv * ctx * cache_row_bytes()));   // as dalloc() did for the fp32 cache
        return p;
    }
    std::string dump_profile;   // --dump-expert-profile PATH: the routing counts as an STRP profile
    // --peer-device N: the second card's expert tier.  q36 keeps its own blob layout, so this is a direct loader - one
    // arena on the peer device and a slot table per layer - never strata::core::PeerExperts, whose ExpertSource
    // refuses every geometry against a layout q36 never registers.
    struct PeerTier {
        int device = -1;
        int slots = 0;                     // slots per layer
        int64_t resident = 0;              // (layer, expert) pairs on the second card
        uint8_t* arena = nullptr;          // slots * stride per layer, kMmqTail zero bytes after each
        size_t bytes = 0;
        std::vector<size_t> off, stride;  // per layer: its blobs' byte offset in the arena, and their stride
        std::vector<std::vector<int>> slot_of, exp_in_slot;   // per layer: expert -> slot (-1: not there), slot -> expert
        bool has(int li, int64_t e) const {
            return li >= 0 && (size_t) li < slot_of.size() && e >= 0 && (size_t) e < slot_of[(size_t) li].size() &&
                   slot_of[(size_t) li][(size_t) e] >= 0;
        }
        const uint8_t* slot_ptr(int li, int64_t e) const {   // that expert's blob on the peer device (null: not there)
            if (!has(li, e)) return nullptr;
            const size_t s = (size_t) slot_of[(size_t) li][(size_t) e];
            return arena + off[(size_t) li] + s * stride[(size_t) li];
        }
        // ---- the compute side (S3): a batch's entries whose expert is here are computed on this card, with card 0's
        // kernels and card 0's own q8_1 activation image, and their rows go straight into the pinned rows the CPU
        // pool fills: the rest of the graph reads them as CPU rows and cannot tell the difference.  Allocated once at
        // open, only when the tier holds an expert; a failed allocation leaves `comp` null and the pool keeps every
        // entry, which is the flag-off behaviour.
        cudaStream_t comp = nullptr;                     // the peer's stream: its tables, its activations, its launches
        cudaEvent_t ev_xq = nullptr, ev_done = nullptr;   // card 0's image is ready / the rows are in the pinned rows
        void* xq = nullptr;                             // the batch's q8_1 image, the bytes card 0's kernels read
        size_t xq_bytes = 0;                            // per token
        void* xq_stage = nullptr;                      // pinned: the image's way across when the cards cannot peer-copy
        void* escr = nullptr;                           // native_expert_scratch_bytes(cap_ent, n_ff)
        size_t escr_bytes = 0;
        void* tab = nullptr;                            // per layer: n_groups | grp_start | ent_dst | ent_tok | grp_ptr
        void* tab_h = nullptr;                          // the same tables, pinned (built on the host each layer)
        size_t off_ng = 0, off_gs = 0, off_ed = 0, off_et = 0, off_gp = 0, tab_bytes = 0;
        int64_t cap_ent = 0, cap_groups = 0;            // a batch of entries, and the groups it can make
        int64_t entries = 0, launches = 0;              // routed entries computed here, layer launches that carried any
        bool xq_peer_copy = true;                       // the image goes device to device (else through the host)
        // S6: the tier's own slot motion (a swap takes an expert neither card holds into the least-used of this
        // layer's slots, by the counts card 0 keeps), and the expert blobs it copied to get there
        long long swaps = 0, swap_bytes = 0;
    };
    PeerTier peer;
    int peer_device = -1, peer_slots = 0, peer_reserve_mib = 600;
    std::string expert_profile, native_path;
    int64_t pos = 0;   // cells holding a processed token
    // activations [tmax][...]
    float *x, *h, *y, *qkv, *hc, *z, *alpha, *beta, *gdn_y, *qg, *kx, *vx, *q, *gate, *att, *logits_r, *eparts, *moe_out,
        *sg, *su, *shh, *sy, *sgate, *ewts, *logits;
    float* hmain = nullptr;   // [tmax][N] the main model's final normed hidden of each row (the MTP seeds)
    float* hlast = nullptr;   // [N] that of the last processed position (zeros before the first): the current session's
    void *q8, *xq, *escr;
    int32_t *ids, *grp_start, *n_groups, *ent_dst, *ent_tok, *tok, *pos0, *pick;
    int32_t* hpin = nullptr;   // pinned staging: [0] decode token, [1] position, [2..9] picks, [10] max rows, [16..] tokens
    unsigned long long* grp_ptr;
    float *pacc, *pm, *pl, *amv;
    int32_t* ami;
    int n_chunk = 0, att_rows = 0;   // attention partials: att_rows query rows x n_chunk chunks
    std::vector<float*> conv, S, kc, vc, kc_hot, vc_hot; // current session; MTP at index n_layers
    int kv_resident = 0, kv_prefetch = 0; // hot ring + shared prefetch <= --kv-resident; 0: fully resident
    float *pref_kc = nullptr, *pref_vc = nullptr; // per-card cold-window staging aliases idle prompt FP16 scratch
    // verify windows (T <= kVerify): the GDN inputs of every row per layer, kept for the commit
    static constexpr int kVerify = 8;
    static_assert(kVerify == q36kvstream::rollback_guard);
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;
    // the MTP block (when loaded)
    float *mtp_cat = nullptr, *hmtp = nullptr, *logits_m = nullptr;
    int32_t *tok_m = nullptr, *pos0_m = nullptr, *pick_m = nullptr;
    // graphs: [0] the decode step, [T] a verify window of T rows, mtp1 the MTP draft step
    // (the graphs hold the current session's state pointers as kernel arguments: one set per session)
    struct GSet {
        cudaGraphExec_t g1 = nullptr, gv[kVerify + 1] = {}, gm1 = nullptr;
    };
    std::vector<GSet> gsets;
    GSet& gs() { return gsets[(size_t) cur]; }
    std::unique_ptr<strata::prefill::Gemm> gemm;
    cublasHandle_t blas = nullptr;
    float* att_s = nullptr;            // the prompt attention's scores / probabilities, kAttScoreFloats floats
    static constexpr int kSplitK = 16;
    float* sk_part = nullptr;          // the split-K partials of the F32 projections: [kSplitK][tmax][<= 257]
    __half* att_p16 = nullptr;         // the probabilities in FP16 (kAttScoreFloats halves)
    __half *k16 = nullptr, *v16 = nullptr, *q16 = nullptr;   // the prompt attention's FP16 operands
    size_t kAttScoreFloats = (size_t) 64 << 20;   // 256 MB (16 M floats when the experts' fit is close)
    // the prompt's experts on Strata's fused int8 kernels (moe_fused_iq_q36.cu, CUDA): per layer (fused_on), the rest on MMQ
    // where it has a tile, else the native grouped kernels.  use_pf: every layer's prompt chunks have one of the two, so the
    // hybrid mode streams each layer's experts for a chunk (the strategy MMQ had alone before)
    std::vector<char> fused_on;   // by state index (the MTP block last)
    // our int8 expert kernels (native_expert_i8) for the layers neither the fused kernels nor MMQ take (q36_layer_route, include/strata/kernels/q36_prompt_route.hpp): the layer's
    // rows are quantized once, the groups come from group_entries, the output is the grouped kernels' (eparts by entry); a chunk with few rows per expert takes the grouped kernels
    std::vector<char> i8_on;      // by state index
    size_t n_i8 = 0;
    int i8_few = 0;               // native_expert_i8_few_rows_limit()
    void* i8x = nullptr;          // the activation image native_expert_i8 reads (native_expert_i8_quantize)
    bool use_pf = false;          // this device's (Q36_DEV): every layer has a streamed prompt route
    void* f_scr = nullptr;        // the grouping tables (fused::group_bytes)
    void *f_xq = nullptr, *f_ha = nullptr;   // the layer's input and H in the kernels' int8 form (fused::act_bytes)
    int32_t *f_slot = nullptr, *f_src = nullptr;
    bool pf_whole = false;        // some layer on the fused / our int8 kernels: prompt chunks stream whole layers (stream_split)
    // the prompt's MMQ experts.  use_mmq: every device has the streamed prompt path (use_pf: fused / our int8 kernels / MMQ),
    // the condition for the hybrid mode's staging and streamed chunks; dev_mmq[d] is device d's own
    bool use_mmq = false;
    std::unique_ptr<MMQ::Context> mctx;
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    void *mq_x = nullptr, *mq_hq = nullptr;
    float *mq_gu = nullptr, *mq_h = nullptr;
    __half* x16 = nullptr;
    bool use_graph = true;
    bool rope_scaled = false;
    strata::kernels::RopeKernelArgs rope_args;
    int mtp_d = 0;   // MTP drafts per speculative step (0: none; greedy requests only)
    strata::qwen35::mtp::Stats mtp_stats;
    bool mtp_adapt = false, mtp_ngram = false;
    bool mtp_conf = false, mtp_conf_active = false, mtp_short_head = false, mtp_cost = false;
    float mtp_conf_p = 0.25f;
    bool mtp_fuse_norm = q36tp::enabled("STRATA_Q36_MTP_FUSE_NORM");
    bool mtp_tpx = q36tp::enabled("STRATA_Q36_MTP_TPX");
    bool mtp_lookup = q36tp::enabled("STRATA_Q36_MTP_LOOKUP");
    bool mtp_cum = q36tp::enabled("STRATA_Q36_MTP_CUM");
    bool mtp_device_chain = q36tp::enabled("STRATA_Q36_MTP_DEVICE_CHAIN");
    bool mtp_split_head = q36tp::enabled("STRATA_Q36_MTP_SPLIT_HEAD");
    bool mtp_split_eh = q36tp::enabled("STRATA_Q36_MTP_SPLIT_EH");
    bool mtp_input_detail = q36tp::enabled("STRATA_Q36_MTP_INPUT_DETAIL");
    bool mtp_lookup_active = false, mtp_cum_active = false, mtp_device_chain_active = false;
    float mtp_cum_p = 0.1f;
    int32_t* mtp_chain_picks = nullptr;
    float* mtp_chain_probs = nullptr;
    long long mtp_chain_steps = 0, mtp_chain_calls = 0;
    uint8_t* mtp_head_peer = nullptr;
    int mtp_head_peer_rows = 0;
    cudaEvent_t mtp_eh_done[2] = {};
    cudaEvent_t mtp_input_events[2][4] = {};
    double mtp_input_phase_ms[2][2][3] = {};
    long long mtp_input_phase_calls[2] = {};
    void prepare_mtp_split_head();
    void tp_split_draft_head(int T);
    bool tp_split_eh_eligible(int T) const;
    bool tp_split_eh_proj(int T, const float* seeds);
    double mtp_block_ms = 0., mtp_head_ms = 0., mtp_input_ms = 0., mtp_mixer_ms = 0., mtp_moe_ms = 0.;
    long long mtp_cost_calls = 0, mtp_head_calls = 0;
    double mtp_t1_input_ms = 0., mtp_t1_mixer_ms = 0., mtp_t1_moe_ms = 0., mtp_t1_head_ms = 0.;
    long long mtp_t1_calls = 0, mtp_t1_head_calls = 0;

    // ---- sessions: the conversation states.  One for a single-request engine; --batch N keeps N, each with its own
    // recurrent state and KV cache, so N requests run at once: their rows share one decode window (forward_rows).  The
    // members conv / S / kc / vc / pos / hlast above are the CURRENT session's (select() swaps them).
    // ---- GDN checkpoints (STRATA_Q36_CKPT_N / STRATA_Q36_CKPT_EVERY).  The GDN / SSM layers hold only the recurrent
    // state at the END of the held run (Sess::conv, Sess::S), so a session could only be continued where its run ended
    // (the all-or-nothing match_len).  A ring of pinned host copies of every GDN layer's conv and S at the positions the
    // run crossed lets a request whose prompt diverges inside the held run resume at the newest checkpoint at or below
    // the divergence (Serve::resume_len), so a rewritten tail costs the tail instead of the whole conversation.
    // STRATA_Q36_CKPT_N=0 disables the feature: nothing is allocated or copied and the old all-or-nothing path stands.
    /// A pinned host buffer (cudaHostAlloc).  A copy owns its bytes: Sess is copied by value (resize, copy_session).
    struct Pin {
        float* p = nullptr;
        size_t n = 0;   // floats
        Pin() = default;
        Pin(const Pin& o) {
            if (o.p) {
                alloc(o.n);
                std::memcpy(p, o.p, n * 4);
            }
        }
        Pin& operator=(const Pin& o) {
            if (this == &o) return *this;
            if (!o.p) { drop(); return *this; }
            if (n != o.n) { drop(); alloc(o.n); }
            std::memcpy(p, o.p, n * 4);
            return *this;
        }
        Pin(Pin&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
        Pin& operator=(Pin&& o) noexcept {
            if (this == &o) return *this;
            drop();
            p = o.p; n = o.n;
            o.p = nullptr; o.n = 0;
            return *this;
        }
        ~Pin() { drop(); }
        void ensure(size_t floats) {
            if (p != nullptr && n == floats) return;
            drop();
            alloc(floats);
        }
        void alloc(size_t floats) {
            if (floats == 0) return;
            void* ptr = nullptr;
            CK(cudaHostAlloc(&ptr, floats * 4, cudaHostAllocPortable));   // (a layer split copies from every device)
            p = (float*) ptr;
            n = floats;
        }
        void drop() {
            if (p) (void) cudaFreeHost(p);
            p = nullptr;
            n = 0;
        }
    };
    /// One checkpoint: the tokens its state covers, the session's rotary offset there, and every GDN layer's conv bytes
    /// followed by its S bytes (then hlast, so the MTP block's seed row of the first fresh token is the prefix's own).
    struct Ckpt {
        int64_t pos = -1;      // -1: this ring slot holds no checkpoint
        int32_t rdelta = 0;
        Pin buf;
    };
    int ckpt_n = 0;                    // STRATA_Q36_CKPT_N (ring depth; 0: the feature is off)
    int64_t ckpt_every = 4096;         // STRATA_Q36_CKPT_EVERY (tokens between checkpoints)
    int ckpt_layers = 0;               // GDN layers checkpointed (the MTP block has none)
    size_t ckpt_conv_bytes = 0;        // per GDN layer: C * (dconv - 1) floats
    size_t ckpt_S_bytes = 0;           // per GDN layer: v_heads * state_size^2 floats
    size_t ckpt_h_bytes = 0;           // hlast, once per checkpoint
    size_t ckpt_bytes = 0;             // one checkpoint (0: nothing to save: the feature stays off)
    struct Sess {
        std::vector<float*> conv, S, kc, vc, kc_hot, vc_hot;
        std::vector<float*> kc_host, vc_host; // CPU addresses of mapped pinned backing
        float* hlast = nullptr;
        int64_t pos = 0;
        int32_t rdelta = 0;                 // rotary offset of the text after the last picture (see k_attn_prep)
        std::vector<int32_t> live;          // the tokens whose state it holds (cell i = live[i])
        std::vector<ImgKey> imgs;           // the pictures among them
        bool active = false;                // a batch slot is decoding in it
        uint64_t used = 0;                  // when it was last used (the LRU pick)
        // STRATA_Q36_SNAPSHOT (on; =0 off): the recurrent state (conv / S / hlast) as it was when the last prompt was read,
        // so a request that matches that prompt but not the reply after it (a client that re-sends the reply as text
        // that tokenizes differently) resumes there instead of reading the whole conversation again.  The K / V cells
        // below snap_pos are untouched by the reply, so only the recurrent state needs a copy.
        std::vector<float*> snap_conv, snap_S;
        float* snap_hlast = nullptr;
        int64_t snap_pos = 0;               // 0: no snapshot; else live[0 .. snap_pos) is the prompt it was taken after
        int32_t snap_rdelta = 0;
        std::vector<ImgKey> snap_imgs;
        std::vector<Ckpt> ckpts;            // the GDN checkpoint ring (empty until the feature is on and a save happens)
        int ckpt_next = 0;                  // the ring's next slot
        int64_t ckpt_last_k = -1;           // the last interval multiple a checkpoint was taken at
    };
    std::vector<Sess> sess;
    int n_sess = 1, cur = 0;
    uint64_t use_clock = 0;
    // device tables for batch rows: per state index (layer, then the MTP block) the session pointers
    float **d_conv_tab = nullptr, **d_S_tab = nullptr, **d_kc_tab = nullptr, **d_vc_tab = nullptr;
    float **d_kc_hot_tab = nullptr, **d_vc_hot_tab = nullptr;
    int32_t *d_rcell = nullptr, *d_rslot = nullptr, *d_rdelta = nullptr;   // [kVerify] the rows' cell / session / rotary offset
    // the GDN layers run a slot's rows in sequence: per group (a slot) its session, its first row and its row count
    int32_t *d_gslot = nullptr, *d_grow0 = nullptr, *d_gcnt = nullptr;
    int rows_G = 0;                                                        // groups of the rows being run
    int32_t* hrow = nullptr;                                                // pinned staging for the rows
    bool rows_mode = false;                                                 // layer(): the rows are sessions' (not consecutive cells)
    bool bmtp = false;                                                      // --batch-mtp: batch windows verify MTP proposals
    int64_t rows_pmax = 0;                                                  // (eager) the highest cell of the rows
    // pictures (--vision): the request's rows replace the embeddings of its <|image_pad|> cells; M-RoPE
    bool vision = false;
    int32_t* d_mtab = nullptr;          // [ctx][3] t, h, w of the current request's prompt cells (vision)
    const int32_t* mtab_now = nullptr;  // set for a forward over prompt cells that need it, else null
    int32_t* d_delta = nullptr;         // device scalar: the current session's rotary offset (decode graphs read it)
    float* d_img = nullptr;             // the request's picture rows [n][N]
    size_t img_cap = 0;                 // floats
    int32_t* d_map = nullptr;           // [tmax] a chunk's row -> picture row (or -1)
    int32_t* h_map = nullptr;           // pinned
    bool map_on = false;                // this forward's embeddings take picture rows
    std::vector<int32_t> img_map;       // the request's cell -> picture row (-1: text)
    int64_t img_prompt_cells = 0;       // the request's prompt length: cells below it use the table

    // ---- the hybrid mode (Model::hybrid): per state index (the layers, then the MTP block) the slot tables; a
    // batch of up to hybrid_t rows runs its VRAM-resident experts on the GPU and the others on the CPU pool, side by
    // side; a bigger prompt chunk streams each layer's experts into a staging buffer for MMQ (two, double-buffered)
    struct Hy {
        std::vector<int> slot_of, exp_in_slot;
        // host memory holds only the experts without a VRAM slot: expert x's blob is host slot hpos[x] (-1: in VRAM),
        // host_exp[h] the expert in host slot h (a rebalance swaps the two places)
        std::vector<int> hpos, host_exp;
        std::vector<double> score;   // routing counts, halved at each rebalance
        int32_t* slot_of_d = nullptr;
        // the split stream (stream_split): expert x's index in the MMQ order - its slot, or S + its host slot
        std::vector<int32_t> vmap;
        int32_t* vmap_d = nullptr;
        void fill_vmap(int S) {
            vmap.resize(slot_of.size());
            for (size_t x = 0; x < slot_of.size(); ++x) vmap[x] = slot_of[x] >= 0 ? slot_of[x] : S + hpos[x];
        }
#if defined(STRATA_Q36_CPU_POOL)
        strata::kernels::cpu::NativeFmt fmt;
#endif
    };
    std::vector<Hy> hy;
    int hybrid_t = 32;
    bool main_hybrid = false;   // some main layer is hybrid (else only the MTP block is: the decode graph stays)
    // #5012: the expert placement, for the INFO line (the Monitor's "expert cache: slots / experts"; strata/qwen35/expert_info.hpp)
    strata::qwen35::ExpertInfo expert_info;
    bool mtp_graph = true;      // the MTP draft step may be a graph (not when its layer is hybrid)
    /// state index li's layer runs hybrid (its experts not all in VRAM)
    bool lhy(size_t li) const {
        if (!m->hybrid) return false;
        const Layer& L = li < m->layers.size() ? m->layers[li] : m->mtp;
        return L.n_slots < (int) m->g.n_expert;
    }
#if defined(STRATA_Q36_CPU_POOL)
    std::unique_ptr<strata::kernels::cpu::ExpertPool> pool;
    std::vector<strata::kernels::cpu::ExpertJobMulti> jobs;
#endif
    float *h_h = nullptr, *cpu_out = nullptr, *ecpu = nullptr;
    int32_t *h_ids = nullptr, *h_miss = nullptr, *d_miss = nullptr, *h_cnt = nullptr;
    long long prompt_chunks = 0;      // prompt chunks run on card 0 alone (the tier serves decode only)
    bool prompt_tier_logged = false;  // the one line saying so, per run
    long long peer_prompt_refusals = 0;   // rows past hybrid_t offered to the tier (must stay 0: a prompt chunk is card 0's)
    uint8_t* acts = nullptr;   // per token: its quantized activation (kNativeActBytes)
    std::vector<int8_t> h_kind;   // per batch entry: 0 card 0's slot, 1 the CPU pool, 2 the second card (peer_share)
    std::vector<int> peer_ent;    // the peer's entries of the layer being launched, grouped per expert
    float* cpu_chk = nullptr;    // STRATA_Q36_PEER_VERIFY: the CPU's own rows for the peer's entries, bit-compared
    long long chk_rows = 0, chk_bad = 0;
    double chk_max = 0;
    cudaEvent_t ev_route = nullptr;
    uint8_t* stage[2] = {};
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_copy[2] = {}, ev_used[2] = {};
    std::vector<int> stream_seq;   // the state indices a streamed forward visits, in order
    int stream_pos = 0;
    long long hy_cpu = 0, hy_gpu = 0, hy_swaps = 0;   // entries computed on the CPU / GPU, slot replacements
    double hy_cpu_ms = 0;
    double hy_reb_ms[2] = {};             // time in rebalance: [0] the decode / verify boundaries, [1] after a prompt
    long long hy_reb_n[2] = {}, hy_reb_sw[2] = {};
    // ---- S7: the tier, measured.  Flag off, every counter stays zero and nothing is printed.  A "hit" is a batch
    // entry whose expert card 1 held (its row is computed there); a "miss" is an entry card 1 held no expert for, so
    // the CPU pool took it.  Entries card 0's own slot holds never reach the tier and are in neither count.
    long long tier_hits = 0, tier_misses = 0;
    unsigned long long tier_blob = 0;               // expert-blob bytes card 1 read out of its own VRAM for those rows
    unsigned long long tier_in = 0, tier_out = 0;   // PCIe: the activation image and tables up / the rows back
    double tier_wait_ms = 0, tier_launch_ms = 0;     // host time blocked on card 1's event / spent issuing its work
    struct TierSnap {
        long long hits, misses;
        unsigned long long blob, in, out;
        double wait, launch;
    };
    TierSnap tier_snap() const {
        return TierSnap{tier_hits, tier_misses, tier_blob, tier_in, tier_out, tier_wait_ms, tier_launch_ms};
    }
    /// One line for the counters between two snapshots: hit rate, the rows card 1 served, the PCIe volume in and out,
    /// the blob bytes it read (hits x blob bytes is what the rows cost there), and the wait on the peer.
    void tier_line(const TierSnap& a, const char* where) const {
        const TierSnap b = tier_snap();
        const long long th = b.hits - a.hits, tm = b.misses - a.misses, n = th + tm;
        std::fprintf(stderr, "strata-q36: tier%s: %lld rows on card %d, %lld misses to the CPU pool (%.1f%% hit of "
                     "%lld entries), PCIe %.2f MiB up + %.2f MiB back, %.2f MiB of blobs read there, waited %.1f ms "
                     "on card %d, %.1f ms issuing its work\n", where, th, peer.device, tm,
                     n ? 100.0 * (double) th / (double) n : 0.0, n, (double) (b.in - a.in) / (double) (1 << 20),
                     (double) (b.out - a.out) / (double) (1 << 20), (double) (b.blob - a.blob) / (double) (1 << 20),
                     b.wait - a.wait, peer.device, b.launch - a.launch);
    }
    // decode / verify rows: their routing is counted once the rows are kept (commit), so a verify window's rejected
    // drafts never move the slots; the slots follow the counts at every kRebalanceEvery-th position exactly (a
    // window never steps over one), so plain and speculative decoding see the same slot tables at every position
    static constexpr int kRebalanceEvery = 32;
    bool rows_deferred = false;          // set while a decode step or a verify window runs
    std::vector<std::vector<int32_t>> row_ids;   // [main layer][row * top_k + k] of the last such call
    void count_rows(int n) {
        const int Kp = (int) m->top_k;
        auto count = [&] {
            for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li)
                if (!row_ids[li].empty())
                    for (int e = 0; e < n * Kp; ++e) hy[li].score[(size_t) row_ids[li][(size_t) e]] += 1.0;
        };
        if (tp) { for (int d = 0; d < 2; ++d) { use_dev(d); count(); } use_dev(home); }
        else count();
    }
    void after_rows(int n) {   // a decode step / verify window kept n rows: count them, rebalance at the boundary
        if (!m->hybrid) return;
        count_rows(n);
        if (pos % kRebalanceEvery == 0 || (n_dev > 1 && (pos - n) / kRebalanceEvery != pos / kRebalanceEvery)) {
            CK(cudaStreamSynchronize(st));
            rebalance(8);
            peer_rebalance(8);   // S6: the tier follows the same counts, on its own stream
        }
    }

    /// --kv-resident: the host copy of one K or V cache (every cell), and the ring a device keeps of it.
    size_t kv_full_bytes() const { return (size_t) m->g.n_head_kv * ctx * cache_row_bytes(); }
    size_t kv_ring_bytes() const { return (size_t) m->g.n_head_kv * kv_resident * cache_row_bytes(); }
    /// One K or V cache of a layer: device memory at the context, or (--kv-resident) mapped pinned host memory for
    /// every cell (`cache` the device's address of it, `host` the CPU's) and a device ring of the last cells.
    void alloc_kv(std::vector<float*>& cache, std::vector<float*>& hot, std::vector<float*>& host) const {
        if (!kv_resident) {
            cache.push_back(alloc_cache());
            hot.push_back(nullptr);
            host.push_back(nullptr);
            return;
        }
        float *h = nullptr, *d = nullptr, *r = nullptr;
        CK(cudaHostAlloc((void**) &h, kv_full_bytes(), cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(h, 0, kv_full_bytes());   // zeroed as alloc_cache() zeroes the device cache
        CK(cudaHostGetDevicePointer((void**) &d, h, 0));
        CK(cudaMalloc((void**) &r, kv_ring_bytes()));
        CK(cudaMemset(r, 0, kv_ring_bytes()));
        cache.push_back(d);
        hot.push_back(r);
        host.push_back(h);
    }
    void alloc_session(Sess& ss) const {
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels;
        for (const Layer& L : m->layers) {
            CK(cudaSetDevice(tp ? cur_dev : dev_of[ss.conv.size()]));
            if (L.attn) {
                ss.conv.push_back(nullptr);
                ss.S.push_back(nullptr);
                alloc_kv(ss.kc, ss.kc_hot, ss.kc_host);
                alloc_kv(ss.vc, ss.vc_hot, ss.vc_host);
                ss.snap_conv.push_back(nullptr);
                ss.snap_S.push_back(nullptr);
            } else {
                ss.conv.push_back(dalloc(C * (g.ssm_d_conv - 1)));
                ss.S.push_back(dalloc((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size));
                ss.kc.push_back(nullptr);
                ss.vc.push_back(nullptr);
                ss.kc_hot.push_back(nullptr);
                ss.vc_hot.push_back(nullptr);
                ss.kc_host.push_back(nullptr);
                ss.vc_host.push_back(nullptr);
                ss.snap_conv.push_back(snap_on ? dalloc(C * (g.ssm_d_conv - 1)) : nullptr);
                ss.snap_S.push_back(snap_on ? dalloc((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size) : nullptr);
            }
        }
        CK(cudaSetDevice(tp ? cur_dev : home));
        if (m->has_mtp) {   // the MTP block's own K / V (an attention layer at index n_layers)
            ss.conv.push_back(nullptr);
            ss.S.push_back(nullptr);
            alloc_kv(ss.kc, ss.kc_hot, ss.kc_host);
            alloc_kv(ss.vc, ss.vc_hot, ss.vc_host);
            ss.snap_conv.push_back(nullptr);
            ss.snap_S.push_back(nullptr);
        }
        ss.hlast = dalloc((size_t) g.n_embd);
        if (snap_on) ss.snap_hlast = dalloc((size_t) g.n_embd);
        CK(cudaSetDevice(cur_dev));
    }

    /// The current session: `i`'s state, cache and position become the engine's (conv / S / kc / vc / pos / hlast).
    void select(int i) {
        if (i == cur) return;
        sess[(size_t) cur].pos = pos;
        cur = i;
        load_cur();
    }
    void load_cur() {
        Sess& ss = sess[(size_t) cur];
        if (tp) for_devs([&](int) { conv = ss.conv; S = ss.S; kc = ss.kc; vc = ss.vc;
                                    kc_hot = ss.kc_hot; vc_hot = ss.vc_hot; hlast = ss.hlast; });
        else { conv = ss.conv; S = ss.S; kc = ss.kc; vc = ss.vc;
               kc_hot = ss.kc_hot; vc_hot = ss.vc_hot; hlast = ss.hlast; }
        pos = ss.pos;
        ss.used = ++use_clock;
        set_delta(ss.rdelta);
    }
    /// The rotary offset the decode graphs read (a device scalar), for the current session.
    void set_delta(int32_t d) {
        sess[(size_t) cur].rdelta = d;
        for_devs([&](int) {
            if (!d_delta) return;
            hpin[60] = d;
            CK(cudaMemcpyAsync(d_delta, hpin + 60, 4, cudaMemcpyHostToDevice, st));
            CK(cudaStreamSynchronize(st));   // (the pinned word is reused)
        });
    }

    void init(const Model& model, int ctx_, int tmax_, int n_sessions = 1, bool vision_ = false) {
        m = &model;
        ctx = ctx_;
        n_sess = std::max(1, std::min(n_sessions, kVerify));
        vision = vision_;
        tmax = std::max(tmax_, kVerify);
        const auto& g = m->g;
        const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        const size_t C = (size_t) g.ssm_conv_channels;
        if (dev_of.empty()) dev_of.assign(m->layers.size() + 1, cur_dev);
        devs.resize((size_t) n_dev);
        CK(cudaHostAlloc((void**) &hpin, 64 * sizeof(int32_t), cudaHostAllocPortable));
        if (n_sess > 1) CK(cudaHostAlloc((void**) &hrow, 128 * sizeof(int32_t), cudaHostAllocPortable));
        if (vision) CK(cudaHostAlloc((void**) &h_map, T * sizeof(int32_t), cudaHostAllocPortable));
        n_chunk = (ctx + kChunkCells - 1) / kChunkCells;
        // the split-K partials for kVerify query tokens a batch: every window that path takes (decode, verify, batch
        // rows; a prompt chunk takes the GEMMs, past a --kv-resident ring the split-K in batches of kVerify), sized so
        // a long context does not cost 64 tokens' partials (2 GiB at 262144 cells)
        att_rows = (int) (g.n_head * std::min<int64_t>((int64_t) T, kVerify));
        // every device's own buffers (one device: the members), the last one allocated last stays active
        for (int d = 0; d < n_dev; ++d) {
            use_dev(d);
            alloc_dev();
        }
        use_mmq = true;
        for (int d = 0; d < n_dev; ++d) use_mmq = use_mmq && dev_mmq[(size_t) d];
        for (const Layer& L : m->layers) {   // the verify windows' GDN inputs (one set, whichever session runs)
            CK(cudaSetDevice(dev_of[v_qkv.size()]));
            if (L.attn) {
                for (auto* v : {&v_qkv, &v_hc, &v_alpha, &v_beta}) v->push_back(nullptr);
            } else {
                v_qkv.push_back(dalloc((size_t) kVerify * C));
                v_hc.push_back(dalloc((size_t) kVerify * C));
                v_alpha.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
                v_beta.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
            }
        }
        use_dev(home);
        CK(cudaSetDevice(home));
        sess.resize((size_t) n_sess);
        {   // the sessions' caches: said before they fail (a slot's K / V at the context - with --kv-resident its ring -
            // for the attention layers and the MTP block, and its recurrent state)
            size_t n_attn = m->has_mtp ? 1 : 0, n_gdn = 0;
            for (const Layer& L : m->layers) (L.attn ? n_attn : n_gdn) += 1;
            const size_t per = (size_t) g.n_head_kv * cache_row_bytes() * 2 * (size_t) (kv_resident ? kv_resident : ctx) * n_attn +
                               (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4 * n_gdn;
            size_t fr0 = 0, tot0 = 0;
            CK(cudaMemGetInfo(&fr0, &tot0));
            if (n_sess > 1)
                std::fprintf(stderr, "strata-q36: %d sessions (--batch): %.2f GiB of VRAM each at a context of %d (%.2f GiB in "
                             "all), %.2f GiB free before them\n", n_sess, (double) per / (1 << 30), ctx,
                             (double) per * n_sess / (1 << 30), (double) fr0 / (1 << 30));
            if (n_sess > 1 && n_dev == 1 && per * (size_t) n_sess + ((size_t) 1 << 30) > fr0) {
                std::fprintf(stderr, "strata-q36: not enough VRAM for %d slots at a context of %d (%.2f GiB each, %.2f GiB "
                             "free): use fewer slots (\"parallel\" / --batch) or a shorter --max-context\n", n_sess, ctx,
                             (double) per / (1 << 30), (double) fr0 / (1 << 30));
                std::exit(1);
            }
        }
        for (Sess& ss : sess) alloc_session(ss);
        if (n_sess > 1) {   // the batch rows' tables: per state index the session pointers, on every device
            const size_t ns = sess[0].conv.size();
            std::vector<float*> hc(ns * (size_t) n_sess), hs(hc), hk(hc), hv(hc), hkh(hc), hvh(hc);
            for (size_t li = 0; li < ns; ++li)
                for (int s_ = 0; s_ < n_sess; ++s_) {
                    hc[li * n_sess + s_] = sess[(size_t) s_].conv[li];
                    hs[li * n_sess + s_] = sess[(size_t) s_].S[li];
                    hk[li * n_sess + s_] = sess[(size_t) s_].kc[li];
                    hv[li * n_sess + s_] = sess[(size_t) s_].vc[li];
                    hkh[li * n_sess + s_] = sess[(size_t) s_].kc_hot[li];
                    hvh[li * n_sess + s_] = sess[(size_t) s_].vc_hot[li];
                }
            for_devs([&](int) {
                const std::pair<float***, std::vector<float*>*> tabs[6] = {{&d_conv_tab, &hc}, {&d_S_tab, &hs},
                    {&d_kc_tab, &hk}, {&d_vc_tab, &hv}, {&d_kc_hot_tab, &hkh}, {&d_vc_hot_tab, &hvh}};
                for (const auto& tb : tabs) {
                    CK(cudaMalloc((void**) tb.first, tb.second->size() * sizeof(float*)));
                    CK(cudaMemcpy((void*) *tb.first, tb.second->data(), tb.second->size() * sizeof(float*),
                                  cudaMemcpyHostToDevice));
                }
                d_rcell = dalloc_t<int32_t>(kVerify);
                d_rslot = dalloc_t<int32_t>(kVerify);
                d_rdelta = dalloc_t<int32_t>(kVerify);
                d_gslot = dalloc_t<int32_t>(kVerify);
                d_grow0 = dalloc_t<int32_t>(kVerify);
                d_gcnt = dalloc_t<int32_t>(kVerify);
            });
        }
        cur = 0;
        load_cur();
        for_devs([&](int) { CK(cudaDeviceSynchronize()); });   // every legacy-stream cudaMemset of the buffers above is done
        {   // GDN checkpoints: the two knobs and the geometry each one costs (nothing hardcoded: the runtime's own sizes).
            // Not under TP (tp_init): each rank's recurrent state is its own and the ring keeps one copy.
            auto envn = [](const char* name, long long dflt) -> long long {
                const char* v = std::getenv(name);
                if (v == nullptr || *v == '\0') return dflt;
                char* e = nullptr;
                const long long x = std::strtoll(v, &e, 10);
                return e == v ? dflt : x;
            };
            ckpt_n = (int) std::max<long long>(0, envn("STRATA_Q36_CKPT_N", 4));
            ckpt_every = std::max<long long>(1, envn("STRATA_Q36_CKPT_EVERY", 4096));
            if (ckpt_n > 0) {
                ckpt_conv_bytes = (size_t) g.ssm_conv_channels * (size_t) (g.ssm_d_conv - 1) * 4;
                ckpt_S_bytes = (size_t) g.ssm_v_heads * (size_t) g.ssm_state_size * (size_t) g.ssm_state_size * 4;
                ckpt_h_bytes = (size_t) g.n_embd * 4;
                ckpt_layers = 0;
                for (const Layer& L : m->layers)
                    if (!L.attn) ++ckpt_layers;
                ckpt_bytes = ckpt_layers > 0 ? (size_t) ckpt_layers * (ckpt_conv_bytes + ckpt_S_bytes) + ckpt_h_bytes : 0;
                if (ckpt_bytes > 0)
                    std::fprintf(stderr, "strata-q36: GDN checkpoints: %d per session x %.2f MiB pinned host (%.2f MiB in all "
                                 "for %d) every %lld tokens; %d GDN layers, conv %zu B + S %zu B + hlast %zu B each\n",
                                 ckpt_n, (double) ckpt_bytes / (1 << 20), (double) ckpt_bytes * ckpt_n / (1 << 20), n_sess,
                                 (long long) ckpt_every, ckpt_layers, ckpt_conv_bytes, ckpt_S_bytes, ckpt_h_bytes);
            }
        }
        for_devs([&](int d) {
            if (kv_resident) {
                size_t layers = m->has_mtp && d == home ? 1 : 0;
                for (size_t li = 0; li < m->layers.size(); ++li) if (m->layers[li].attn && (tp || dev_of[li] == d)) ++layers;
                std::fprintf(stderr, "strata-q36: device %d --kv-resident: K / V rings %.2f GiB of VRAM, host copies %.2f GiB "
                             "(%d slots, %zu attention blocks)\n", d, (double) (2 * kv_ring_bytes() * layers * n_sess) / (1ull << 30),
                             (double) (2 * kv_full_bytes() * layers * n_sess) / (1ull << 30), n_sess, layers);
            }
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            std::fprintf(stderr, "strata-q36: %scontext %d cells, prompt chunk %d%s, %.2f GiB of VRAM free\n",
                         n_dev > 1 ? ("device " + std::to_string(d) + ": ").c_str() : "", ctx, tmax,
                         m->has_mtp && d == home ? ", MTP block loaded" : "", (double) fr / (1 << 30));
        });
    }

    std::vector<bool> attn_rows_device;

    /// One device's own buffers (the active device's members): activations, the prompt's GEMM / MMQ / attention
    /// scratch, the argmax and routing tables, the input words, the vision tables.
    void alloc_dev() {
        attn_rows_device.resize((size_t) n_dev, false);
#if defined(__HIPCC__)
        hipDeviceProp_t ap;
        CK(hipGetDeviceProperties(&ap, cur_dev));
        const char* ar = std::getenv("STRATA_Q36_ATTN_ROWS");
        attn_rows_device[(size_t) cur_dev] = (!ar || ar[0] != '0') && ap.warpSize == 32 &&
            std::strncmp(ap.gcnArchName, "gfx1030", 7) == 0 && (ap.gcnArchName[7] == '\0' || ap.gcnArchName[7] == ':');
#endif
        const auto& g = m->g;
        const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        const size_t C = (size_t) g.ssm_conv_channels;
        kAttScoreFloats = (size_t) 64 << 20;
        embd_d = tp || m->embd_dev.empty() ? m->embd : m->embd_dev[(size_t) cur_dev];
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        x = dalloc(T * N); h = dalloc(T * N); y = dalloc(T * N); hmain = dalloc(T * N);
        qkv = dalloc(T * C); hc = dalloc(T * C); z = dalloc(T * g.ssm_value_dim);
        alpha = dalloc(T * g.ssm_v_heads); beta = dalloc(T * g.ssm_v_heads); gdn_y = dalloc(T * g.ssm_value_dim);
        qg = dalloc(T * 2 * g.n_head * g.head_dim); kx = dalloc(T * g.n_head_kv * g.head_dim);
        vx = dalloc(T * g.n_head_kv * g.head_dim); q = dalloc(T * g.n_head * g.head_dim);
        gate = dalloc(T * g.n_head * g.head_dim); att = dalloc(T * g.n_head * g.head_dim);
        logits_r = dalloc(T * (g.n_expert + 1));
        eparts = dalloc(T * Kp * N); moe_out = dalloc(T * N);
        sg = dalloc(T * g.n_ff_shexp); su = dalloc(T * g.n_ff_shexp); shh = dalloc(T * g.n_ff_shexp); sy = dalloc(T * N);
        sgate = dalloc(T); ewts = dalloc(T * Kp); logits = dalloc((size_t) kVerify * g.n_vocab);
        const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, g.n_ff_shexp});
        CK(cudaMalloc(&q8, K::native_q8_1_bytes(max_in, 1) * T));
        CK(cudaMalloc(&xq, K::native_q8_1_bytes((int) N, 1) * T));
        x16 = dalloc_t<__half>(T * (size_t) max_in);
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-q36: cuBLAS handle failed\n");
            std::exit(1);
        }
        att_s = dalloc(kAttScoreFloats);
        sk_part = dalloc((size_t) kSplitK * T * (g.n_expert + 1));
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
        // --kv-resident: a prompt past the ring takes the split-K attention (forward), so the prompt's FP16 operands
        // need the ring's cells, not the context's: a longer --max-context does not take VRAM from the experts here
        const size_t prompt_cells = kv_resident ? (size_t) kv_resident : (size_t) ctx;
        const size_t prompt_elems = (size_t) g.n_head_kv * prompt_cells * g.head_dim;
        k16 = dalloc_t<__half>(prompt_elems);
        v16 = dalloc_t<__half>(prompt_elems);
        if (kv_prefetch) {
            // The GEMM operands are idle once a prompt grows beyond the ring, which is exactly when the staging window
            // can hold cells: it lives in them instead of a second device KV allocation past the --kv-resident cap.
            if ((size_t) g.n_head_kv * kv_prefetch * cache_row_bytes() > prompt_elems * sizeof(__half)) {
                std::fprintf(stderr, "strata-q36: streamed KV prefetch exceeds prompt scratch\n");
                std::exit(1);
            }
            pref_kc = reinterpret_cast<float*>(k16);
            pref_vc = reinterpret_cast<float*>(v16);
        }
        q16 = dalloc_t<__half>(T * g.n_head * g.head_dim);
        const bool mmq_avail = MMQ::built() && std::getenv("STRATA_Q36_NO_MMQ") == nullptr;
        auto mmq_ok = [&](const Layer& L) {
            return MMQ::supported(L.L.gu_type) && MMQ::supported(L.L.d_type) && MMQ::fits(L.L.gu_type, 2 * g.n_ff) &&
                   MMQ::fits(L.L.d_type, g.n_embd);
        };
        const size_t n_state = m->layers.size() + (m->has_mtp ? 1 : 0);
        fused_on.assign(n_state, 0);
        // (HIP: gfx12 only, STRATA_PF_FUSED=1, which this engine sets itself in a build without MMQ: fused_tile::q36_takes_gfx12)
        // Strata's fused kernels where they cover the layer's pair on this card: the default on the cards the Flash-Next engine's rule takes (sm_86-class and sm_120 cards
        // with 80+ SMs, the staged launches on 40-79 SMs: fused_tile::q36_takes, the rule of takes_by_default), STRATA_PF_FUSED=1 on every card that covers the pair,
        // STRATA_PF_FUSED=0 keeps every layer on MMQ; HIP builds, cards under 40 SMs and compute capability below 8 are as before (MMQ)
        if (g.n_embd == FQ::kQ36Embd && g.n_ff == FQ::kQ36FF)
            for (size_t i = 0; i < n_state; ++i) {
                const Layer& L = layer_at((int) i);
                fused_on[i] = FQ::native_layer_ext(L.L.gu_type, L.L.d_type) ? 1 : 0;
            }
        // the route of each layer (q36_layer_route): fused > our int8 kernels (STRATA_EXPERT_I8=1) > MMQ > our int8 kernels > the grouped kernels.  A build without MMQ reads an unset
        // STRATA_EXPERT_I8 as 1 (the standalone engine does not link prefill.cpp's start-up list, so it tells the kernel library itself).
        const bool mmq_free = !MMQ::built();
        if (mmq_free) K::native_expert_i8_set_mmq_free();
        const int i8_raw = K::i8_switch_parse(std::getenv("STRATA_EXPERT_I8"));
        i8_on.assign(n_state, 0);
        i8_few = K::native_expert_i8_few_rows_limit();
        use_pf = true;
        bool any_mmq = false;
        size_t n_fused = 0, n_grouped = 0;
        for (size_t i = 0; i < n_state; ++i) {
            const Layer& Li = layer_at((int) i);
            const bool mmq_takes = !fused_on[i] && mmq_avail && mmq_ok(Li);
            const K::Q36Route r = K::q36_layer_route(fused_on[i] != 0, i8_raw, mmq_free, mmq_takes, !fused_on[i] && K::native_expert_i8_supported(Li.L));
            const bool mq = r == K::Q36Route::Mmq;
            i8_on[i] = r == K::Q36Route::Int8 ? 1 : 0;
            if (r == K::Q36Route::Grouped) ++n_grouped;
            any_mmq = any_mmq || mq;
            n_fused += fused_on[i] ? 1 : 0;
            n_i8 += i8_on[i];
        }
        use_pf = K::q36_prompt_path_ok((int) n_state, (int) n_grouped);
        if (!use_pf) {   // a layer has no route faster than the grouped kernels: every prompt chunk on the native grouped kernels, as before
            std::fill(fused_on.begin(), fused_on.end(), 0);
            std::fill(i8_on.begin(), i8_on.end(), 0);
            n_fused = 0;
            n_i8 = 0;
            any_mmq = false;
        }
        const bool dev_use_mmq = use_pf && any_mmq;   // this device's MMQ context (the engine's use_mmq is set in init)
        if (n_i8 > 0) CK(cudaMalloc(&i8x, K::native_q8_1_bytes((int) N, 1) * T));
        if (use_pf) {
            const int64_t ne = (int64_t) T * Kp;
            rcnt = dalloc_t<int32_t>((size_t) g.n_expert);
            rcur = dalloc_t<int32_t>((size_t) g.n_expert);
            rbounds = dalloc_t<int32_t>((size_t) g.n_expert + 1);
            rmax = dalloc_t<int32_t>(1);
            rinv = dalloc_t<int32_t>((size_t) ne);
            if (n_fused > 0) {
                CK(cudaMalloc(&f_scr, PF::group_bytes(ne, (int) g.n_expert)));
                CK(cudaMalloc(&f_xq, PF::act_bytes((int64_t) T, g.n_embd)));
                CK(cudaMalloc(&f_ha, PF::act_bytes(ne, g.n_ff)));
                f_slot = dalloc_t<int32_t>((size_t) ne);
                f_src = dalloc_t<int32_t>((size_t) ne);
            }
        }
        if (dev_use_mmq) {
            const int64_t ne = (int64_t) T * Kp;
            mctx = std::make_unique<MMQ::Context>();
            // The row table (ids) is read past its end by llama.cpp's MMQ: mul_mat_q copies ids_dst[col_low + jt*J + j] for a whole J-column tile before it
            // compares the tile with the expert's rows, and its stream-k fixup does the same for every tile up to roundup(max_rows, J) from an expert's first row,
            // which can be the table's last (mmq.cuh; J goes to 128).  mmq_ids_table_rows adds roundup(max_rows, 128) + 128 entries, max_rows <= T (an expert takes at
            // most one row per token): the margin the Flash-Next prompt path already uses (prefill.cpp mmq_ids_rows, PR #5108).  An exact table of ne ints (64 KB at the
            // default chunk) was read past its end: compute-sanitizer on the same size in the Qwen3.6 one-layer test (z440-20261111-2224-d478), 311 invalid reads of size 4
            // in mul_mat_q<Q8_0, 96>, 29 to 57+ bytes after a 65,536-byte allocation.  The identity is written over the whole table, as there.
            const int64_t ids_rows = (int64_t) MMQ::mmq_ids_table_rows((uint64_t) ne, (uint64_t) T);
            if (ids_rows <= 0) { std::fprintf(stderr, "strata-q36: the MMQ row table does not fit\n"); std::exit(1); }
            ident = dalloc_t<int32_t>((size_t) ids_rows);
            CK(cudaDeviceSynchronize());   // ident's cudaMemset (legacy stream) before the iota on the non-blocking stream
            MMQ::iota(ident, ids_rows, st);
            CK(cudaMalloc(&mq_x, MMQ::q8_bytes(ne, g.n_embd)));
            CK(cudaMalloc(&mq_hq, MMQ::q8_bytes(ne, g.n_ff)));
            mq_gu = dalloc((size_t) ne * 2 * FF);
            mq_h = dalloc((size_t) ne * FF);
        }
        if (cur_dev == 0) {
            if (n_i8 > 0)
                std::fprintf(stderr, "strata-q36: prompt experts: %zu of %zu layers on the fused int8 kernels, %zu on our int8 kernels, %zu on MMQ (int8)\n", n_fused, n_state, n_i8,
                             n_state - n_fused - n_i8);
            else if (n_fused == n_state)
                std::fprintf(stderr, "strata-q36: prompt experts on the fused int8 kernels\n");
            else if (n_fused > 0)
                std::fprintf(stderr, "strata-q36: prompt experts on the fused int8 kernels (%zu of %zu layers), the rest on MMQ (int8)\n",
                             n_fused, n_state);
            else
                std::fprintf(stderr, "strata-q36: prompt experts on %s\n", dev_use_mmq ? "MMQ (int8)" : "the native grouped kernels");
        }
        // dev_mmq[d]: device d has a streamed prompt route for every layer (fused / our int8 kernels / MMQ: use_pf); the engine's
        // use_mmq is every device's (init), and a layer split's staging follows each device's own
        if (dev_mmq.size() < devs.size()) dev_mmq.resize(devs.size(), false);
        dev_mmq[(size_t) cur_dev] = use_pf;
        // the split stream (only the slotless experts staged) feeds MMQ's per-expert bounds only: a layer on the fused or our
        // int8 kernels indexes the staged blobs by expert id, so any such layer streams whole layers (stream_split)
        if (n_fused + n_i8 > 0) pf_whole = true;
        {
            std::string gerr;
            int64_t big = 0;
            auto take = [&](const Layer& L) {
                for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
                    big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            };
            for (const Layer& L : m->layers) take(L);
            if (m->has_mtp) {
                take(m->mtp);
                big = std::max<int64_t>(big, (int64_t) m->eh_proj.n_in * m->eh_proj.n_out);
            }
            gemm = std::make_unique<strata::prefill::Gemm>();
            if (!gemm->init(st, big, gerr)) {
                std::fprintf(stderr, "strata-q36: prompt GEMM: %s\n", gerr.c_str());
                std::exit(1);
            }
        }
        CK(cudaMalloc(&escr, K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF)));
        ids = dalloc_t<int32_t>(T * Kp);
        grp_ptr = dalloc_t<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        grp_start = dalloc_t<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        n_groups = dalloc_t<int32_t>(1);
        ent_dst = dalloc_t<int32_t>(T * Kp);
        ent_tok = dalloc_t<int32_t>(T * Kp);
        tok = dalloc_t<int32_t>(T);
        pos0 = dalloc_t<int32_t>(1);
        pick = dalloc_t<int32_t>(kVerify);
        amv = dalloc((size_t) kArgBlocks * kVerify);
        ami = dalloc_t<int32_t>((size_t) kArgBlocks * kVerify);
        pacc = dalloc((size_t) att_rows * n_chunk * g.head_dim);
        pm = dalloc((size_t) att_rows * n_chunk);
        pl = dalloc((size_t) att_rows * n_chunk);
        if (m->has_mtp) {
            mtp_cat = dalloc(T * 2 * N);
            hmtp = dalloc(T * N);
            logits_m = dalloc((size_t) g.n_vocab);
            tok_m = dalloc_t<int32_t>(T);
            pos0_m = dalloc_t<int32_t>(1);
            pick_m = dalloc_t<int32_t>(1);
        }
        gsets.resize((size_t) n_sess);
        {   // the sessions' caches: said before they fail (a slot's K / V at the context, at the --kv width, for the attention
            // layers and the MTP block, and its recurrent state)
            size_t n_attn = m->has_mtp ? 1 : 0, n_gdn = 0;
            for (const Layer& L : m->layers) (L.attn ? n_attn : n_gdn) += 1;
            // K and V of every attention layer per cell at the --kv-cache-type width; --kv-resident keeps a ring of
            // that many cells in VRAM (the rest is host-mapped), so the device's share per context cell is scaled to it
            const size_t kv_cells = kv_resident ? std::min<size_t>((size_t) kv_resident, (size_t) ctx) : (size_t) ctx;
            const size_t kv_tok_1 = (size_t) g.n_head_kv * cache_row_bytes() * 2 * n_attn * kv_cells / (size_t) ctx;
            const size_t per = kv_tok_1 * (size_t) ctx +
                               (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4 * n_gdn;
            size_t fr0 = 0, tot0 = 0;
            CK(cudaMemGetInfo(&fr0, &tot0));
            if (n_sess > 1)
                std::fprintf(stderr, "strata-q36: %d sessions (--batch): %.2f GiB of VRAM each at a context of %d (%.2f GiB in "
                             "all), %.2f GiB free before them\n", n_sess, (double) per / (1 << 30), ctx,
                             (double) per * n_sess / (1 << 30), (double) fr0 / (1 << 30));
            if (n_sess > 1 && per * (size_t) n_sess + ((size_t) 1 << 30) > fr0) {
                std::fprintf(stderr, "strata-q36: not enough VRAM for %d slots at a context of %d (%.2f GiB each, %.2f GiB "
                             "free): use fewer slots (\"parallel\" / --batch) or a shorter --max-context\n", n_sess, ctx,
                             (double) per / (1 << 30), (double) fr0 / (1 << 30));
                std::exit(1);
            }
            if (n_sess == 1) {   // #5715: one session whose context cannot fit, said in words before the allocation fails
                const size_t shared_tok = (size_t) g.n_head_kv * g.head_dim * 2 * 2;   // the fp16 K / V copy (k16 / v16 above)
                const size_t kv_tok = kv_tok_1;
                const size_t ne = (size_t) g.n_expert;
                size_t total_main = 0, max_layer = 0, packed = 0;
                for (const Layer& L : m->layers) {
                    total_main += L.stride * ne + kMmqTail;
                    max_layer = std::max(max_layer, L.stride * ne);
                }
                if (m->has_mtp) max_layer = std::max(max_layer, m->mtp.stride * ne);
                for (const auto& pk : m->packed) packed += std::get<2>(pk);
                const size_t peer_headroom = peer_device >= 1 ? ((size_t) 192 << 20) : 0;
                const strata::qwen35::OneSessionFit f = strata::qwen35::one_session_fit(
                    {(size_t) ctx, kv_tok, shared_tok, per - kv_tok * (size_t) ctx, fr0, total_main, packed,
                     kAttScoreFloats > ((size_t) 16 << 20) ? (kAttScoreFloats - ((size_t) 16 << 20)) * 6 : 0,
                     strata::qwen35::one_session_staging_counted(dev_use_mmq, n_i8 > 0, use_pf, MMQ::built())
                         ? 2 * (max_layer + kMmqTail) : 0, T * Kp * N * 4 + T * Kp * 4, peer_headroom});
                if (f.refuse) {   // the old ending: the bare cudaMalloc line in alloc_session, or the hybrid buffers' text in place_experts
                    std::fprintf(stderr, "strata-q36: %s\n", strata::qwen35::one_session_fit_line(ctx, f).c_str());
                    std::exit(1);
                }
            }
        }
        if (vision) {
            d_mtab = dalloc_t<int32_t>((size_t) ctx * 3);
            d_map = dalloc_t<int32_t>(T);
        }
        d_delta = dalloc_t<int32_t>(1);
        (void) C;
    }

    /// The recurrent state and the cache to a fresh sequence.
    void reset() {
        const auto& g = m->g;
        for_devs([&](int d) {
            for (size_t l = 0; l < conv.size(); ++l) {
                if (!tp && dev_of[l] != d) continue;
                if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
                if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
            }
            CK(cudaStreamSynchronize(st));
        });
        CK(cudaMemsetAsync(hlast, 0, (size_t) g.n_embd * 4, st));
        CK(cudaStreamSynchronize(st));
        pos = 0;
        sess[(size_t) cur].pos = 0;
        sess[(size_t) cur].snap_pos = 0;
        set_delta(0);
        Sess& s0 = sess[(size_t) cur];   // a fresh sequence: the checkpoints of the old one are not its prefixes
        s0.ckpts.clear();
        s0.ckpt_next = 0;
        s0.ckpt_last_k = -1;
    }

    /// The newest GDN checkpoint of session ss at or below `l` (its position), or -1.
    int64_t ckpt_at_or_below(const Sess& ss, size_t l) const {
        int64_t best = -1;
        for (const Ckpt& c : ss.ckpts)
            if (c.pos > best && (size_t) c.pos <= l) best = c.pos;
        return best;
    }
    /// The checkpoints session ss holds.
    int ckpt_count(const Sess& ss) const {
        int n = 0;
        for (const Ckpt& c : ss.ckpts)
            if (c.pos >= 0) ++n;
        return n;
    }
    /// One checkpoint of session ss at position `p`: every GDN layer's conv and S (and hlast) to pinned host memory on
    /// the engine stream, the bytes read only once the stream is idle, then the position recorded and the ring advanced.
    void ckpt_save(Sess& ss, int64_t p) {
        if (ckpt_n <= 0 || ckpt_bytes == 0) return;
        if (ss.ckpts.empty()) ss.ckpts.resize((size_t) ckpt_n);
        Ckpt& c = ss.ckpts[(size_t) (ss.ckpt_next % ckpt_n)];
        c.buf.ensure(ckpt_bytes / 4);
        float* d = c.buf.p;
        // a layer split: each GDN layer from its own device on that device's stream, at its place among the GDN layers
        for_devs([&](int dv) {
            size_t off = 0;
            for (size_t l = 0; l < ss.conv.size(); ++l) {
                if (ss.conv[l] == nullptr) continue;
                if (dev_of[l] == dv) {
                    CK(cudaMemcpyAsync(d + off / 4, ss.conv[l], ckpt_conv_bytes, cudaMemcpyDeviceToHost, st));
                    CK(cudaMemcpyAsync(d + (off + ckpt_conv_bytes) / 4, ss.S[l], ckpt_S_bytes, cudaMemcpyDeviceToHost, st));
                }
                off += ckpt_conv_bytes + ckpt_S_bytes;
            }
            if (dv == home) CK(cudaMemcpyAsync(d + off / 4, ss.hlast, ckpt_h_bytes, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));   // the host bytes are complete before the checkpoint is recorded
        });
        c.pos = p;
        c.rdelta = ss.rdelta;
        ss.ckpt_next = (ss.ckpt_next + 1) % ckpt_n;
        ss.ckpt_last_k = p / std::max<int64_t>(1, ckpt_every);
    }
    /// The current session crossed a multiple of STRATA_Q36_CKPT_EVERY: take a checkpoint (once per multiple).
    void ckpt_maybe() {
        if (ckpt_n <= 0 || ckpt_bytes == 0 || warming) return;
        Sess& ss = sess[(size_t) cur];
        if (pos <= 0) return;
        const int64_t k = pos / ckpt_every;
        if (k <= ss.ckpt_last_k) return;
        ckpt_save(ss, pos);
    }
    /// Session ss resumes at the GDN checkpoint at `p`: its conv / S / hlast bytes back into the layers, the position and
    /// the rotary offset restored, and any checkpoints strictly past `p` invalidated so a diverged branch never resumes
    /// from stale suffix state.  The tokens after it are the caller's to drop (ss.live).  False: no such checkpoint.
    bool ckpt_resume(Sess& ss, int64_t p, int32_t& rdelta) {
        const Ckpt* c = nullptr;
        for (const Ckpt& ck : ss.ckpts)
            if (ck.pos == p && ck.buf.p != nullptr) { c = &ck; break; }
        if (c == nullptr) return false;
        const auto& g = m->g;
        // --kv-resident: the cells below p are right in the host copy, but the ones after it (and rejected drafts, up to
        // kVerify past the old position) took the ring rows of the cells a ring below them: those rows back (as snap_restore)
        const int64_t was = &ss == &sess[(size_t) cur] ? pos : ss.pos;
        const int64_t R = kv_resident, lo = std::max<int64_t>(0, p - R), hi = std::min<int64_t>(p, was + kVerify - R);
        for_devs([&](int dv) {
            size_t off = 0;
            for (size_t l = 0; l < ss.conv.size(); ++l) {
                if (ss.conv[l] == nullptr) continue;
                if (dev_of[l] == dv) {
                    CK(cudaMemcpyAsync(ss.conv[l], c->buf.p + off / 4, ckpt_conv_bytes, cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(ss.S[l], c->buf.p + (off + ckpt_conv_bytes) / 4, ckpt_S_bytes, cudaMemcpyHostToDevice, st));
                }
                off += ckpt_conv_bytes + ckpt_S_bytes;
            }
            if (dv == home) CK(cudaMemcpyAsync(ss.hlast, c->buf.p + off / 4, ckpt_h_bytes, cudaMemcpyHostToDevice, st));
            if (R > 0 && hi > lo) {
                const size_t rb = cache_row_bytes();
                for (size_t l = 0; l < ss.kc.size(); ++l) {
                    if (!ss.kc[l] || dev_of[l] != dv) continue;
                    for (int64_t c0 = lo; c0 < hi;) {   // [lo, hi) in ring order: at most one wrap
                        const int64_t n = std::min(hi - c0, R - c0 % R);
                        for (int v = 0; v < 2; ++v)
                            CK(cudaMemcpy2DAsync((char*) (v ? ss.vc_hot : ss.kc_hot)[l] + (size_t) (c0 % R) * rb, (size_t) R * rb,
                                                 (const char*) (v ? ss.vc_host : ss.kc_host)[l] + (size_t) c0 * rb, (size_t) ctx * rb,
                                                 (size_t) n * rb, (size_t) g.n_head_kv, cudaMemcpyHostToDevice, st));
                        c0 += n;
                    }
                }
            }
            CK(cudaStreamSynchronize(st));
        });
        ss.pos = p;
        rdelta = c->rdelta;
        for (Ckpt& ck : ss.ckpts)
            if (ck.pos > p) ck.pos = -1;
        ss.ckpt_last_k = p / std::max<int64_t>(1, ckpt_every);
        if (ss.snap_pos > p) ss.snap_pos = 0;   // STRATA_Q36_SNAPSHOT: a snapshot past the resume point is of the dropped branch
        if (&ss == &sess[(size_t) cur]) {   // the engine's own copies of the position / offset (the decode graphs read the latter)
            pos = p;
            set_delta(c->rdelta);
        }
        return true;
    }

#include "q36_decode_hooks.inl"

    /// y [T][n_out] = W x [T][n_in] on the native MMVQ, 8 columns per launch.
    void mm(const Mat& w, const float* xin, float* out, int T) {
        prep(xin, w.n_in, T, q8);
        apply(w, q8, out, T);
    }
    /// y [T][n_out] = W [n_out][n_in] (f32) x [T][n_in]: a decode batch on the warp-per-row kernel, a prompt chunk on
    /// cuBLAS's FP32 GEMM (the router and the GDN alpha / beta stay in FP32, as llama.cpp keeps them).
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
        if (T <= kGemmT) {
            k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        static const bool blas_f32 = std::getenv("STRATA_Q36_BLAS_F32") != nullptr;   // the hipBLAS / cuBLAS SGEMM (A/B)
        if (!blas_f32 && n_in % 4 == 0) {
            // K split so that about 128 blocks run (the partials summed in a fixed order: deterministic); TM = 4 rows per
            // thread for the 256-wide router, 1 for the narrow ones (alpha / beta 32, the gate 1)
            const int tm = n_out > 64 ? 4 : 1;
            const int gx = (n_out + 63) / 64, gy = (T + 16 * tm - 1) / (16 * tm);
            const int want = std::max(1, std::min(kSplitK, 128 / std::max(1, gx * gy)));
            const int kz = (n_in / want + 15) / 16 * 16;
            const int splits = (n_in + kz - 1) / kz;
            float* dst = splits > 1 ? sk_part : out;
            if (tm == 4) k_sgemm_nt<4><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            else k_sgemm_nt<1><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            if (splits > 1)
                k_sum_splits<<<grid1((int64_t) T * n_out), kThreads, 0, st>>>(sk_part, out, (int64_t) T * n_out, splits);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
            CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-q36: cublasSgemm failed\n");
            std::exit(1);
        }
    }

    /// A batch above kGemmT tokens (a prompt chunk) runs its projections as GEMMs (prefill::Gemm::native: the GGUF
    /// blocks dequantized to FP16, the activations FP16); a decode batch on the native MMVQ (q8_1 activations).
    static constexpr int kGemmT = 8;
    void prep(const float* xin, int n, int T, void* q) {
        if (T > kGemmT) k_to_f16<<<grid1((int64_t) n * T), kThreads, 0, st>>>(xin, x16, (int64_t) n * T);
        else quant(xin, n, T, q);
    }
    void apply(const Mat& w, const void* q, float* out, int T) {
        if (T > kGemmT) gemm->native((const uint16_t*) x16, w.type, w.d, out, T, w.n_out, w.n_in);
        else mmq(w, q, out, T);
    }
    /// x [T][n] -> its q8_1 image (T contiguous columns: one vector of T * n), for every matrix that reads x.
    void quant(const float* xin, int n, int T, void* q) { K::native_quantize_q8_1(xin, q, n * T, 1, st); }
    // ---- decode kernels of this engine (q36_kernels.cuh), each the old kernel's bits (STRATA_Q36_VERIFY=1 compares)
    bool fast_k = std::getenv("STRATA_Q36_OLD_KERNELS") == nullptr;
    bool router_fast = [] {
        const char* v = std::getenv("STRATA_Q36_ROUTER_FAST");
        return !v || std::strcmp(v, "0") != 0;
    }();
    bool verify_k = std::getenv("STRATA_Q36_VERIFY") != nullptr;
    float* vbuf = nullptr;                       // verify scratch
    long long v_calls = 0, v_bad = 0;
    std::map<std::string, long long> v_checked;
    std::map<std::string, long long> v_by;   // mismatches per check
    void verify_cmp(const char* what, const float* a, const float* b, size_t n, const std::string& tag = "") {
        CK(cudaStreamSynchronize(st));
        std::vector<float> ha(n), hb(n);
        CK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        ++v_checked[what];
        if (std::memcmp(ha.data(), hb.data(), n * 4) != 0) {
            ++v_bad;
            size_t i = 0;
            while (i < n && std::memcmp(&ha[i], &hb[i], 4) == 0) ++i;
            if (++v_by[what] <= 3)
                std::fprintf(stderr, "strata-q36 VERIFY MISMATCH %s%s: first at %zu of %zu: new %g old %g (bits %08x %08x)\n", what,
                             tag.c_str(), i, n, (double) ha[i], (double) hb[i], *(unsigned*) &ha[i], *(unsigned*) &hb[i]);
        }
    }
    /// A Q8_0 matrix that is not on the packed decode kernel (the shared expert, attention k / v: fewer than 2048
    /// rows) for T <= 8 columns: one warp per row (q36k::k_q8_rows) in place of the 4-warp block of
    /// native_small_mmvq_kernel; the same bits.
    bool q8_small(const Mat& w, const void* q, float* out, int T) {
        if (!fast_k || w.type != 8 || T < 1 || T > 8 || w.n_in % 32 != 0) return false;
        const bool tp_rows = tp && tp_small_rows && w.n_out <= 16384; // verification scratch holds 8 x 16384
        if (!tp_rows && K::native_q8_0_packed_eligible(w.n_in, w.n_out) &&
            K::native_q8_0_packed_enabled()) return false;
        const int nb = w.n_in / 32;
        if (nb > (tp_rows ? 128 : 64)) return false;
        if (nb > 64 && T > 4) return false; // keep the larger per-row register image to short TP windows
        const void* wp = w.d;
        const half* dpl = nullptr;
#define Q36_Q8(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (nb <= 32) q36k::launch_q8_rows<NCV, 1, false>(wp, dpl, q, out, nb, w.n_out, st);                 \
        else if (nb <= 64) q36k::launch_q8_rows<NCV, 2, false>(wp, dpl, q, out, nb, w.n_out, st);            \
        else if (nb <= 96) q36k::launch_q8_rows<NCV, 3, false>(wp, dpl, q, out, nb, w.n_out, st);            \
        else q36k::launch_q8_rows<NCV, 4, false>(wp, dpl, q, out, nb, w.n_out, st);                           \
        break;
        switch (T) { Q36_Q8(1) Q36_Q8(2) Q36_Q8(3) Q36_Q8(4) Q36_Q8(5) Q36_Q8(6) Q36_Q8(7) Q36_Q8(8) }
#undef Q36_Q8
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
            for (int c0 = 0; c0 < T; c0 += 8) {
                const int nc = std::min(8, T - c0);
                K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, vbuf + (size_t) c0 * w.n_out, w.n_in, w.n_out,
                               nc, st);
            }
            verify_cmp("q8_small", out, vbuf, (size_t) T * w.n_out,
                       " n_in " + std::to_string(w.n_in) + " n_out " + std::to_string(w.n_out) + " T " + std::to_string(T));
        }
        return true;
    }
    bool q4_dense(const Mat& w, const void* q, float* out, int T) {
        if (!q36tp::enabled("STRATA_Q36_Q4_DENSE") || w.type != 2 || T < 1 || T > 8 || w.n_in % 32) return false;
        q36q4::launch(w.d, q, out, w.n_in, w.n_out, T, st);
        if (verify_k) {
            float* ref = nullptr;
            const size_t n = (size_t)T * w.n_out;
            CK(cudaMalloc((void**)&ref, n * sizeof(float)));
            K::native_mmvq(w.type, w.d, q, ref, w.n_in, w.n_out, T, st);
            verify_cmp("q4 dense", out, ref, n, " n_in " + std::to_string(w.n_in) +
                       " n_out " + std::to_string(w.n_out) + " T " + std::to_string(T));
            CK(cudaFree(ref));
        }
        return true;
    }
    // ---- the q8_1 images produced by the norm kernels themselves (fast_k, T <= kGemmT): xq_ready = the layer's input h is
    // already quantized in xq (k_moe_out_small of the layer before), xq_post = the MoE input h is (k_add_rms_q)
    bool xq_ready = false, xq_post = false;
    void* vq = nullptr;
    void verify_q8(const char* what, const float* hsrc, int T, const std::string& tag) {
        const int N = (int) m->g.n_embd;
        const size_t qb = K::native_q8_1_bytes(N, 1);
        if (!vq) CK(cudaMalloc(&vq, qb * 8));
        K::native_quantize_q8_1(hsrc, vq, N * T, 1, st);
        const long long before = v_bad;
        verify_cmp(what, (const float*) xq, (const float*) vq, qb * (size_t) T / 4, tag);
        if (v_bad != before && std::getenv("STRATA_Q36_VDEBUG") && v_by[what] <= 2) {   // a mismatching block, on the host
            std::vector<uint8_t> a(qb * (size_t) T), b(qb * (size_t) T);
            std::vector<float> hv((size_t) N * T);
            CK(cudaMemcpy(a.data(), xq, a.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), vq, b.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), hsrc, hv.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t o = 0; o < a.size(); o += 36)
                if (std::memcmp(&a[o], &b[o], 36) != 0) {
                    const size_t blk = o / 36;
                    float v[32], t[32];
                    for (int l = 0; l < 32; ++l) v[l] = t[l] = hv[blk * 32 + (size_t) l];
                    for (int off = 16; off > 0; off >>= 1) {   // the xor butterfly, lane by lane
                        float u[32];
                        for (int l = 0; l < 32; ++l) u[l] = t[l] + t[l ^ off];
                        std::memcpy(t, u, sizeof(u));
                    }
                    unsigned ds_a, ds_b;
                    const __half t0h = __float2half(t[0]);   // host side: __half_as_ushort is __device__ only
                    unsigned short t0bits;
                    std::memcpy(&t0bits, &t0h, sizeof(t0bits));
                    std::memcpy(&ds_a, &a[o], 4);
                    std::memcpy(&ds_b, &b[o], 4);
                    std::fprintf(stderr, "VDEBUG block %zu: ds new %08x old %08x, qs bytes %s, cpu butterfly sum %.9g (half %04x)\n",
                                 blk, ds_a, ds_b, std::memcmp(&a[o + 4], &b[o + 4], 32) == 0 ? "equal" : "DIFFER", (double) t[0],
                                 (unsigned) t0bits);
                    break;
                }
        }
    }
    void prep_in(int T) {
        if (xq_ready && T <= kGemmT) {
            xq_ready = false;
            return;
        }
        xq_ready = false;
        prep(h, (int) m->g.n_embd, T, xq);
    }
    void add_rms_post(const Layer& L, int T) {
        const int N = (int) m->g.n_embd;
        xq_post = false;
        if (fast_k && T <= kGemmT) {
            if (verify_k) {
                if (!vx_) {
                    CK(cudaMalloc((void**) &vx_, (size_t) kGemmT * m->g.n_embd * sizeof(float)));
                    CK(cudaMalloc((void**) &vh_, (size_t) kGemmT * m->g.n_embd * sizeof(float)));
                }
                CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
                k_add_rms<<<T, kThreads, 0, st>>>(vx_, y, L.post_norm, vh_, N, m->eps);
            }
            q36k::k_add_rms_q<<<T, 256, 0, st>>>(x, y, L.post_norm, h, (q36k::QB*) xq, N, m->eps);
            xq_post = true;
            if (verify_k) {
                verify_cmp("add_rms x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                verify_cmp("add_rms h", h, vh_, (size_t) T * N, " T " + std::to_string(T));
                verify_q8("add_rms q8", h, T, " T " + std::to_string(T));
            }
            return;
        }
        k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.post_norm, h, N, m->eps);
    }
    /// The shared expert's gate + up + SwiGLU + q8_1 image (into q8) for T <= 4 rows in one launch (q36k::k_sh_gu), else false.
    bool shared_gu(const Layer& L, int T) {
        if (decode_shared(L, T)) return true;
        const int FS = (int) m->g.n_ff_shexp;
        const Mat &a = L.sh_gate, &b = L.sh_up;
        if (!fast_k || T < 1 || T > 4 || a.type != 8 || b.type != 8 || a.n_in != b.n_in || a.n_out != FS || b.n_out != FS ||
            a.n_in % 32 != 0 || a.n_in / 32 > 64 || a.n_in / 32 <= 32 || FS % 32 != 0 ||
            (K::native_q8_0_packed_eligible(a.n_in, a.n_out) && K::native_q8_0_packed_enabled()))
            return false;
        const int nb = a.n_in / 32;
        const dim3 grid((unsigned) (FS / 32));
        const bool pkd = false;
        const uint8_t* wa = a.d;
        const uint8_t* wb = b.d;
        const half* da = nullptr;
        const half* db = nullptr;
#define Q36_SH(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (pkd)                                                                                             \
            q36k::k_sh_gu<NCV, 2, true><<<grid, 1024, 0, st>>>(wa, da, wb, db, (const q36k::QB*) xq,        \
                                                               (q36k::QB*) q8, nb, FS);                      \
        else                                                                                                 \
            q36k::k_sh_gu<NCV, 2, false><<<grid, 1024, 0, st>>>(wa, nullptr, wb, nullptr, (const q36k::QB*) xq, \
                                                                (q36k::QB*) q8, nb, FS);                     \
        break;
        switch (T) { Q36_SH(1) Q36_SH(2) Q36_SH(3) Q36_SH(4) }
#undef Q36_SH
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            if (!vq) CK(cudaMalloc(&vq, K::native_q8_1_bytes(m->g.n_embd, 1) * 8));
            float* vg = vbuf;
            float* vu = vbuf + (size_t) 8 * FS;
            mmq_ref(a, xq, vg, T);
            mmq_ref(b, xq, vu, T);
            K::native_swiglu_quantize_q8_1(vg, vu, vq, FS, T, st);
            verify_cmp("shared_gu q8", (const float*) q8, (const float*) vq, K::native_q8_1_bytes(FS, 1) * (size_t) T / 4,
                       " T " + std::to_string(T));
        }
        return true;
    }
    /// The old products (native MMVQ), for the checks.
    void mmq_ref(const Mat& w, const void* q, float* out, int T) {
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in, w.n_out, nc, st);
        }
    }
    void group_old(const Layer& L, const int32_t* slot_of, int T, unsigned long long* o_ptr, int32_t* o_start, int32_t* o_ng,
                   int32_t* o_dst, int32_t* o_tok, const uint8_t* wb = nullptr) {
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        const uint8_t* bl = wb ? wb : L.blobs;
        if (slot_of)
            k_group_hy<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, slot_of, bl, L.stride, o_ptr, o_start,
                                               o_ng, o_dst, o_tok);
        else
            k_group<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, bl, L.stride, o_ptr, o_start, o_ng, o_dst,
                                            o_tok);
    }
    /// VERIFY: the old grouping of the current `ids` into scratch, compared with grp_ptr / grp_start / n_groups / ent_dst / ent_tok.
    void group_verify(const Layer& L, const int32_t* slot_of, int T) {
        if (!vgrp) CK(cudaMalloc((void**) &vgrp, 2048));
        unsigned long long* o_ptr = (unsigned long long*) vgrp;
        int32_t* o_start = (int32_t*) (o_ptr + 65);
        int32_t* o_ng = o_start + 66;
        int32_t* o_dst = o_ng + 2;
        int32_t* o_tok = o_dst + 64;
        group_old(L, slot_of, T, o_ptr, o_start, o_ng, o_dst, o_tok);
        CK(cudaStreamSynchronize(st));
        int nn = 0, no = 0;
        CK(cudaMemcpy(&nn, n_groups, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&no, o_ng, 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        bool bad = nn != no;
        if (!bad) {
            std::vector<unsigned long long> a((size_t) nn + 1), b((size_t) nn + 1);
            std::vector<int32_t> sa((size_t) nn + 1), sb((size_t) nn + 1), da(64), db(64), ta(64), tb(64);
            CK(cudaMemcpy(a.data(), grp_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), o_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sa.data(), grp_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sb.data(), o_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            const int tot = sa[(size_t) nn];
            CK(cudaMemcpy(da.data(), ent_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(db.data(), o_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ta.data(), ent_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tb.data(), o_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            bad = std::memcmp(a.data(), b.data(), (size_t) nn * 8) != 0 ||
                  std::memcmp(sa.data(), sb.data(), ((size_t) nn + 1) * 4) != 0 ||
                  std::memcmp(da.data(), db.data(), (size_t) tot * 4) != 0 ||
                  std::memcmp(ta.data(), tb.data(), (size_t) tot * 4) != 0;
        }
        if (bad) {
            ++v_bad;
            if (v_bad <= 20) std::fprintf(stderr, "strata-q36 VERIFY MISMATCH group (T %d, groups %d vs %d)\n", T, nn, no);
        }
    }
    bool grouped_by_route = false;   // route_group already filled the group arrays of this layer
    /// The router's top-k and the grouping of the picks in one launch (T <= 8, 256 experts, 8 picks); the logits are in logits_r.
    /// `slot_of`: the hybrid mode's slot table (null: every expert resident).  Returns false when the old kernels must run.
    bool route_group(const Layer& L, const int32_t* slot_of, int T, int ld) {
        const int Kp = (int) m->top_k;
        grouped_by_route = false;
        if (!fast_k || T > 8 || m->g.n_expert != 256 || Kp != 8) return false;
        auto launch = [&](auto hybrid, auto mask) {
            q36k::k_route_group<decltype(hybrid)::value, decltype(mask)::value><<<1, dim3(32, 8), 0, st>>>(
                logits_r, ids, ewts, T, ld, slot_of, L.blobs, L.stride, grp_ptr,
                grp_start, n_groups, ent_dst, ent_tok);
        };
        if (slot_of) {
            if (router_fast) launch(std::true_type{}, std::true_type{});
            else launch(std::true_type{}, std::false_type{});
        } else {
            if (router_fast) launch(std::false_type{}, std::true_type{});
            else launch(std::false_type{}, std::false_type{});
        }
        grouped_by_route = true;
        if (verify_k) {
            // the old top-k into scratch, the ids / weights compared, then the old grouping of the new ids
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            int32_t* vid = (int32_t*) (vbuf + 8 * 8192);
            float* vw = vbuf + 8 * 8192 + 64;
            K::native_router_topk(logits_r, vid, vw, 256, Kp, T, st);
            verify_cmp("route ids", (const float*) ids, (const float*) vid, (size_t) T * Kp, " T " + std::to_string(T));
            verify_cmp("route weights", ewts, vw, (size_t) T * Kp, " T " + std::to_string(T));
            group_verify(L, slot_of, T);
        }
        return true;
    }
    /// The routed entries of T rows grouped per expert (k_group; with slot_of the hybrid mode's k_group_hy).
    void group_entries(const Layer& L, const int32_t* slot_of, int T, const uint8_t* wb = nullptr) {
        if (grouped_by_route) {   // route_group did it
            grouped_by_route = false;
            return;
        }
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (fast_k && n_ent <= 64) {
            if (slot_of)
                q36k::k_group_small<true><<<1, 64, 0, st>>>(ids, n_ent, Kp, slot_of, wb ? wb : L.blobs, L.stride, grp_ptr, grp_start,
                                                            n_groups, ent_dst, ent_tok);
            else
                q36k::k_group_small<false><<<1, 64, 0, st>>>(ids, n_ent, Kp, nullptr, wb ? wb : L.blobs, L.stride, grp_ptr, grp_start,
                                                             n_groups, ent_dst, ent_tok);
            if (verify_k) group_verify(L, slot_of, T);
            return;
        }
        group_old(L, slot_of, T, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, wb);
    }
    void* vgrp = nullptr;
    float *vx_ = nullptr, *vh_ = nullptr;
    /// The MoE block's end (k_moe_out) for T rows.
    /// the router product carries the shared expert's gate as its last row (one token, or a decode batch of up to 8)
    bool moe_ext(int T) const {
        static const bool no_ext = std::getenv("STRATA_Q36_NO_EXT") != nullptr;
        return T == 1 || (fast_k && !no_ext && !verify_k && T <= kGemmT && m->g.n_expert == 256 && m->top_k == 8);
    }
    void moe_end(int T, const int32_t* prow, const float* shared, const float* sgate, const float* wn, float* hout, int sgs = 1) {
        if (tp) { tp_moe_end(T, prow, shared, sgate, wn, hout, sgs); return; }
        const int N = (int) m->g.n_embd, Kp = (int) m->top_k;
        const bool wide = decode_wide_ok(T, N, Kp);
        const bool small = wide || (fast_k && T <= 8 && N <= 2048 && N % 256 == 0 && Kp <= 15);
        if (small && verify_k) {
            if (!vx_) {
                CK(cudaMalloc((void**) &vx_, (size_t) kGemmT * m->g.n_embd * sizeof(float)));
                CK(cudaMalloc((void**) &vh_, (size_t) kGemmT * m->g.n_embd * sizeof(float)));
            }
            CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
            k_moe_out<<<T, kThreads, 0, st>>>(vx_, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, vh_, N, m->eps);
        }
        if (small) {
            const bool mkq = wn != nullptr && hout == h;   // the next layer's input, quantized here
            if (wide) q36decode::moe_wide<<<T, 1024, q36decode::moe_lds(N, Kp), st>>>(
                x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps, mkq ? (q36k::QB*) xq : nullptr);
            else q36k::k_moe_out_small<<<T, 1024, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps,
                                                      mkq ? (q36k::QB*) xq : nullptr);
            xq_ready = mkq;
            if (verify_k) {
                if (mkq) verify_q8("moe_out q8", hout, T, " T " + std::to_string(T));
                verify_cmp("moe_out x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                if (wn) verify_cmp("moe_out h", hout, vh_, (size_t) T * N, " T " + std::to_string(T));
            }
            return;
        }
        xq_ready = false;
        k_moe_out<<<T, kThreads, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps);
    }
    /// y [T][n_out] = W x from x's q8_1 image, 8 columns per launch.
    void mmq(const Mat& w, const void* q, float* out, int T) {
        if (decode_mmvq(w, q, out, T)) { q36tpx::dense_trace(w.name, w.type, w.n_in, w.n_out, "rdna2", T, w.d); return; }
        if (q4_dense(w, q, out, T)) { q36tpx::dense_trace(w.name, w.type, w.n_in, w.n_out, "q4_dense", T, w.d); return; }
        if (q8_small(w, q, out, T)) { q36tpx::dense_trace(w.name, w.type, w.n_in, w.n_out, "q8_small", T, w.d); return; }
        q36tpx::dense_trace(w.name, w.type, w.n_in, w.n_out, "native_mmvq", T, w.d);
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in,
                           w.n_out, nc, st);
        }
    }

    /// One layer for T rows: x (the residual) += mixer(h); then MoE; x += moe; `hout` = rms(x) * wn (the next norm).
    /// `li` indexes the layer's state; positions *dpos .. + T - 1 (device), p0 the same on the host (eager grids);
    /// `verify`: a verify window - the GDN state is read, not written (commit() writes it for the kept rows).
    void layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify,
               const float* wn, float* hout, int tp_phase = 0) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, D = (int) g.ssm_state_size;
        const int C = (int) g.ssm_conv_channels;
        const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        if (tp_phase == 3) {   // hybrid TP: this rank's CPU-pool experts and the combine, after both GPU halves
            if (!tp_hy_pending[cur_dev]) return;
            tp_hy_pending[cur_dev] = false;
            const bool ext = moe_ext(T);
            moe_hybrid_cpu(li, T);
            moe_end(T, nullptr, sy, ext ? logits_r + g.n_expert : sgate, wn, hout, ext ? (int) g.n_expert + 1 : 1);
            return;
        }
        if (tp_skew) tp_skew_layer = (int) li;
        if (tp && tp_phase != 2) tp_gdn_defer_hist[cur_dev] = nullptr;
        const bool fused_mixer_norm = tp && tp_fuse2_join_norm && fast_k && !verify_k &&
                                      T >= 1 && T <= 4 && N % 32 == 0;
        const bool router_q8 = fused_mixer_norm && tp_join_row && tp_join_q8_router &&
                               (tp_join_split || (tp_join_wide && ((size_t)N + 256) * 4 <= 48 * 1024)) &&
                               tp_fuse2_router && !rows_mode && !lhy(li) &&
                               g.n_expert == 256 && Kp == 8 && N % 4 == 0 &&
                               N / 32 <= (tp_router_4w && T == 1
                                           ? ((g.n_expert + 1 + 3) / 4) * 4
                                           : ((g.n_expert + 1 + 7) / 8) * 8);
        if (tp_phase != 2) {
        if (!L.attn) {
            float* qkv_b = verify ? v_qkv[li] : qkv;
            float* hc_b = verify ? v_hc[li] : hc;
            float* al_b = verify ? v_alpha[li] : alpha;
            float* be_b = verify ? v_beta[li] : beta;
            bool ab_pending = false;
            q36tp_branch::Node branch_before_proj = nullptr, branch_qkv_end = nullptr, branch_z_end = nullptr;
            const bool fused_gdn_all = tp && tp_fuse3_gdn_all && !tp_moe_join && !rows_mode &&
                                       T >= 1 && T <= 4 && g.ssm_d_conv == 4 && D == 128 &&
                                       C == (2 * HK + HV) * D && g.ssm_value_dim == (int64_t) HV * D &&
                                       L.ssm_out.n_in == g.ssm_value_dim && N % 4 == 0 &&
                                       g.ssm_v_heads >= g.ssm_k_heads;
            const bool fused_gdn_q8 = tp && tp_fuse2_gdn_q8 && !rows_mode && T >= 1 && T <= 4 &&
                                      g.ssm_state_size == 128 && g.ssm_value_dim == (int64_t) HV * 128 &&
                                      L.ssm_out.n_in == g.ssm_value_dim;
            prep_in(T);
            const bool fused_projection = decode_projections(L, T, qkv_b, al_b, be_b);
            if (!fused_projection) {
                branch_before_proj = tp_branch_mark();
                apply(L.qkv, xq, qkv_b, T);
                branch_qkv_end = tp_branch_mark();
                apply(L.zg, xq, z, T);
                branch_z_end = tp_branch_mark();
                if (T <= kGemmT) {
                    ab_pending = !fused_gdn_all && tp && tp_fuse2_conv_ab && !rows_mode && T <= 4 && C % 128 == 0 && N % 4 == 0;
                    if (!ab_pending && !fused_gdn_all) {
                        k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N,
                                                                              HV);
                        if (T <= 4) tp_branch_group({branch_before_proj, branch_qkv_end, branch_z_end, tp_branch_mark()});
                    } else if (T <= 4 && !ab_pending)
                        tp_branch_group({branch_before_proj, branch_qkv_end, branch_z_end});
                } else {
                    f32mm(L.alpha, h, al_b, N, HV, T);
                    f32mm(L.beta, h, be_b, N, HV, T);
                    k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al_b, L.dt, L.ssm_a, be_b, HV, T);
                }
            }
            if (fused_gdn_all) {
                if (tp_stats_capturing) tp_stats_gdn_all[cur_dev] += fused_projection ? 2 : 3;
                if (!verify) {
                    tp_gdn_defer_hist[cur_dev] = conv[li];
                    tp_gdn_defer_qkv[cur_dev] = qkv_b;
                    tp_gdn_defer_C[cur_dev] = C;
                    tp_gdn_defer_HK[cur_dev] = HK;
                }
                float *ref = nullptr, *ref_hist = nullptr, *ref_state = nullptr, *ref_hc = nullptr;
                float *ref_alpha = nullptr, *ref_beta = nullptr, *ref_y = nullptr;
                void* ref_q = nullptr;
                if (verify_k) {
                    const size_t nh = (size_t) 3 * C, ns = (size_t) HV * D * D;
                    const size_t nc = (size_t) T * C, na = (size_t) T * HV, ny = (size_t) T * HV * D;
                    CK(cudaMalloc((void**) &ref, (nh + ns + nc + 2 * na + ny) * sizeof(float)));
                    ref_hist = ref;
                    ref_state = ref_hist + nh;
                    ref_hc = ref_state + ns;
                    ref_alpha = ref_hc + nc;
                    ref_beta = ref_alpha + na;
                    ref_y = ref_beta + na;
                    CK(cudaMalloc(&ref_q, K::native_q8_1_bytes((int) g.ssm_value_dim, T)));
                    CK(cudaMemcpyAsync(ref_hist, conv[li], nh * sizeof(float), cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(ref_state, S[li], ns * sizeof(float), cudaMemcpyDeviceToDevice, st));
                }
                q36tp_fuse3::conv_ab_gdn_q<<<HV, dim3(128, 4), 0, st>>>(
                    conv[li], qkv_b, L.conv, hc_b, C, HK, L.alpha, L.beta, h, L.dt,
                    L.ssm_a, al_b, be_b, N, fused_projection, S[li], z, L.ssm_norm,
                    m->eps, gdn_y, (q36k::QB*) q8, HV, T, !verify);
                if (verify_k) {
                    if (fused_projection) {
                        CK(cudaMemcpyAsync(ref_alpha, al_b, (size_t) T * HV * sizeof(float), cudaMemcpyDeviceToDevice, st));
                        CK(cudaMemcpyAsync(ref_beta, be_b, (size_t) T * HV * sizeof(float), cudaMemcpyDeviceToDevice, st));
                    } else k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(
                        L.alpha, L.beta, h, L.dt, L.ssm_a, ref_alpha, ref_beta, N, HV);
                    k_conv_seq<<<C / 128, 128, 0, st>>>(ref_hist, qkv_b, L.conv, ref_hc, C, 2 * HK, m->eps, T, !verify);
                    k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(ref_state, ref_hc, C, ref_alpha, ref_beta, z,
                        L.ssm_norm, m->eps, ref_y, HK, HV, T, !verify);
                    K::native_quantize_q8_1(ref_y, ref_q, (int) g.ssm_value_dim * T, 1, st);
                    verify_cmp("fuse3 conv", hc_b, ref_hc, (size_t) T * C);
                    verify_cmp("fuse3 alpha", al_b, ref_alpha, (size_t) T * HV);
                    verify_cmp("fuse3 beta", be_b, ref_beta, (size_t) T * HV);
                    verify_cmp("fuse3 GDN", gdn_y, ref_y, (size_t) T * HV * D);
                    verify_cmp("fuse3 Q8", (const float*) q8, (const float*) ref_q,
                        K::native_q8_1_bytes((int) g.ssm_value_dim, T) / sizeof(float));
                    if (!verify) verify_cmp("fuse3 GDN state", S[li], ref_state, (size_t) HV * D * D);
                    CK(cudaFree(ref_q));
                    if (!verify) { tp_gdn_ref_alloc[cur_dev] = ref; tp_gdn_ref_hist[cur_dev] = ref_hist; }
                    else CK(cudaFree(ref));
                }
            } else if (rows_mode) {   // batch rows: a slot's rows (one, or a verify window's two) in sequence on its own state
                k_conv_seq<<<dim3(C / 128, rows_G), 128, 0, st>>>(nullptr, qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, 1,
                                                                  !verify, d_conv_tab + li * n_sess, d_gslot, d_grow0, d_gcnt);
                k_gdn_seq<<<dim3(HV, rows_G), dim3(128, 4), 0, st>>>(nullptr, hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps,
                                                                     gdn_y, HK, HV, 1, !verify, d_S_tab + li * n_sess,
                                                                     d_gslot, d_grow0, d_gcnt);
            } else {
                // one token, a window or a chunk: the same kernels (every token in one launch each), so a decode step and a
                // verify window compute bitwise the same rows and the MTP's greedy text is the plain greedy text.  (Strata's
                // fused single-token kernels are not used here: fused_gdn_conv_l2's 4-tap sum contracts into FMAs
                // differently from k_conv_seq's, a 1-ulp difference in h that the Q8_1 activation rounding can turn into a
                // flipped near-tie later; with them the KL is the same, 1.05x / 0.81x the floor, but MTP would not be exact.)
                // a prompt chunk: tiles of kConvTile tokens side by side (tile mode); else one block per head walks the tokens
                const int tiles = (fast_k && T > kGemmT && !verify) ? (T + kConvTile - 1) / kConvTile : 1;
                if (ab_pending) {
                    if (tp_stats_capturing) ++tp_stats_conv_ab[cur_dev];
                    float* ref = nullptr;
                    if (verify_k) {
                        CK(cudaMalloc((void**) &ref, ((size_t) 3 * C + (size_t) T * C + (size_t) 2 * T * HV) * 4));
                        CK(cudaMemcpyAsync(ref, conv[li], (size_t) 3 * C * 4, cudaMemcpyDeviceToDevice, st));
                    }
                    q36tp_fuse2::conv_ab<<<C / 128 + ((2 * HV + 3) / 4) * T, 128, 0, st>>>(
                        conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify,
                        L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N, HV);
                    tp_branch_staggered(branch_before_proj, branch_qkv_end, branch_z_end, tp_branch_mark());
                    if (verify_k) {
                        float* ref_hc = ref + (size_t) 3 * C;
                        float* ref_alpha = ref_hc + (size_t) T * C;
                        float* ref_beta = ref_alpha + (size_t) T * HV;
                        k_conv_seq<<<C / 128, 128, 0, st>>>(ref, qkv_b, L.conv, ref_hc, C, 2 * HK, m->eps, T, !verify);
                        k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(
                            L.alpha, L.beta, h, L.dt, L.ssm_a, ref_alpha, ref_beta, N, HV);
                        verify_cmp("fuse2 conv output", hc_b, ref_hc, (size_t) T * C);
                        verify_cmp("fuse2 alpha", al_b, ref_alpha, (size_t) T * HV);
                        verify_cmp("fuse2 beta", be_b, ref_beta, (size_t) T * HV);
                        if (!verify) verify_cmp("fuse2 conv history", conv[li], ref, (size_t) 3 * C);
                        CK(cudaFree(ref));
                    }
                } else
                    k_conv_seq<<<dim3(C / 128, tiles), 128, 0, st>>>(conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify);
                if (T > kGemmT && !verify) {   // a prompt chunk: the column-split delta rule, then the norm
                    k_gdn_seq_cols<<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 16), 0, st>>>(S[li], hc_b, C, al_b,
                                                                                                      be_b, gdn_y, HK, HV, T);
                    k_gdn_norm<<<dim3(HV, T), 128, 0, st>>>(gdn_y, z, L.ssm_norm, m->eps, gdn_y, HV);
                } else {   // decode, verify windows and commits: one kernel, so a window's rows are a decode step's rows
                    if (fused_gdn_q8) {
                        if (tp_stats_capturing) ++tp_stats_gdn_q8[cur_dev];
                        q36tp_fuse2::gdn_seq_q<<<HV, dim3(128, 4), 0, st>>>(
                            S[li], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV,
                            T, !verify, (q36k::QB*) q8);
                        if (verify_k) {
                            const size_t bytes = K::native_q8_1_bytes((int) g.ssm_value_dim, T);
                            void* refq = nullptr;
                            CK(cudaMalloc(&refq, bytes));
                            K::native_quantize_q8_1(gdn_y, refq, (int) g.ssm_value_dim * T, 1, st);
                            verify_cmp("fuse2 gdn q8", (const float*) q8, (const float*) refq, bytes / 4);
                            CK(cudaFree(refq));
                        }
                    } else
                        k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[li], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV,
                                                               T, !verify);
                }
            }
            if (fused_gdn_all || fused_gdn_q8) apply(L.ssm_out, q8, y, T);
            else mm(L.ssm_out, gdn_y, y, T);
        } else {
            prep_in(T);
            if (!decode_projections(L, T)) {
                const auto before_projections = tp_branch_mark();
                apply(L.wq, xq, qg, T);
                const auto after_q = tp_branch_mark();
                apply(L.wk, xq, kx, T);
                const auto after_k = tp_branch_mark();
                apply(L.wv, xq, vx, T);
                if (T <= 4) tp_branch_group({before_projections, after_q, after_k, tp_branch_mark()});
            }
            RowSel rs;
            rs.cache_type = cache_type;
            if (rows_mode) {
                rs.cell = d_rcell;
                rs.slot = d_rslot;
                rs.delta = d_rdelta;
                rs.kc = d_kc_tab + li * n_sess;
                rs.vc = d_vc_tab + li * n_sess;
                if (kv_resident) { rs.kc_hot = d_kc_hot_tab + li * n_sess; rs.vc_hot = d_vc_hot_tab + li * n_sess; }
            }
            KvStream stream;   // --kv-resident (stream.resident 0: the cache is every cell in VRAM)
            stream.khot = rows_mode ? nullptr : kc_hot[li];
            stream.vhot = rows_mode ? nullptr : vc_hot[li];
            stream.kpref = kv_prefetch && !rows_mode ? pref_kc : nullptr;
            stream.vpref = kv_prefetch && !rows_mode ? pref_vc : nullptr;
            stream.resident = kv_resident;
            stream.prefetch = kv_prefetch && !rows_mode ? kv_prefetch : 0;
            stream.append_tokens = T;
            if (rope_scaled) k_attn_prep<true><<<dim3(H + HKV, T), kThreads, 0, st>>>(
                qg, kx, vx, L.q_norm, L.k_norm, q, gate, rows_mode ? nullptr : kc[li], rows_mode ? nullptr : vc[li],
                H, HKV, HD, m->n_rot, dpos, ctx, m->rope_base, m->eps, d_delta, mtab_now, rs, rope_args, stream);
            else k_attn_prep<false><<<dim3(H + HKV, T), kThreads, 0, st>>>(
                qg, kx, vx, L.q_norm, L.k_norm, q, gate, rows_mode ? nullptr : kc[li], rows_mode ? nullptr : vc[li],
                H, HKV, HD, m->n_rot, dpos, ctx, m->rope_base, m->eps, d_delta, mtab_now, rs, rope_args, stream);
            if (stream.prefetch) {
                const int row_words = (int) (cache_row_bytes() / 4);
                q36kvstream::prefetch<<<grid1((int64_t) HKV * stream.prefetch * row_words), kThreads, 0, st>>>(
                    kc[li], vc[li], pref_kc, pref_vc, dpos, T, ctx, kv_resident, stream.prefetch, HKV, row_words);
            }
            if (T > kGemmT && (!kv_resident || p0 + T <= kv_resident)) {
                // a prompt chunk: scores = Q K^T and out = P V as FP16 GEMMs (FP32 accumulation, FP32 scores) per KV
                // head (its query heads one strided batch over the shared K / V), the causal softmax in between writing
                // FP16 probabilities; the queries in slices whose scores fit
                const int P = (int) p0 + T;
                const int ldp = (P + 7) / 8 * 8;
                const int tq = (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (kAttScoreFloats / ((size_t) H * ldp))));
                const int G = H / HKV;
                const float one = 1.0f, zero = 0.0f;
                if (kv_resident)
                    k_kv_f16<true><<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>(kc[li], vc[li], k16, v16, ctx, P, HD, HKV,
                                                                                         cache_type, stream);
                else if (cache_type == KvType::F16) {   // the fp16 cache's rows as they are (the stride differs): no conversion
                    CK(cudaMemcpy2DAsync(k16, (size_t) P * HD * 2, kc[li], (size_t) ctx * HD * 2, (size_t) P * HD * 2, HKV,
                                         cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpy2DAsync(v16, (size_t) P * HD * 2, vc[li], (size_t) ctx * HD * 2, (size_t) P * HD * 2, HKV,
                                         cudaMemcpyDeviceToDevice, st));
                } else
                    k_kv_f16<false><<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>(kc[li], vc[li], k16, v16, ctx, P, HD, HKV,
                                                                                          cache_type, stream);
                k_to_f16<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(q, q16, (int64_t) T * H * HD);
                for (int t0 = 0; t0 < T; t0 += tq) {
                    const int nt = std::min(tq, T - t0);
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        const __half* Kh = k16 + (size_t) kvh * P * HD;
                        const __half* Qh = q16 + ((size_t) t0 * H + kvh * G) * HD;
                        float* Sh = att_s + (size_t) kvh * G * nt * ldp;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, P, nt, HD, &one, Kh, CUDA_R_16F, HD,
                                                       0, Qh, CUDA_R_16F, H * HD, HD, &zero, Sh, CUDA_R_32F, ldp,
                                                       (long long) nt * ldp, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "strata-q36: attention scores GEMM failed\n");
                            std::exit(1);
                        }
                    }
                    k_attn_softmax16<<<dim3(nt, H), kThreads, 0, st>>>(att_s, att_p16, ldp, nt, P, (int) p0 + t0,
                                                                       1.0f / sqrtf((float) HD));
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        const __half* Vh = v16 + (size_t) kvh * P * HD;
                        const __half* Sh = att_p16 + (size_t) kvh * G * nt * ldp;
                        float* Oh = att + ((size_t) t0 * H + kvh * G) * HD;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, P, &one, Vh, CUDA_R_16F, HD,
                                                       0, Sh, CUDA_R_16F, ldp, (long long) nt * ldp, &zero, Oh, CUDA_R_32F,
                                                       H * HD, HD, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "strata-q36: attention values GEMM failed\n");
                            std::exit(1);
                        }
                    }
                }
                k_gate_mul<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(att, gate, (int64_t) T * H * HD);
            } else {
                // split-K over 256-cell chunks; the chunk grid covers every cell a row can see (graph mode: the whole
                // context, past-the-end chunks return at once)
                const int rows_per = att_rows / H;
                for (int t0 = 0; t0 < T; t0 += rows_per) {
                    const int nt = std::min(rows_per, T - t0);
                    const int nc = graph_mode ? n_chunk
                                              : (int) std::min<int64_t>(n_chunk, (p0 + t0 + nt + kChunkCells - 1) / kChunkCells);
                    // a KV head's query heads in one block (STRATA_Q36_GQA_ATTN=0: one block per query head, as before)
                    static const bool gqa_off = [] { const char* v = std::getenv("STRATA_Q36_GQA_ATTN"); return v && v[0] == '0'; }();
                    const float* kl = rows_mode ? nullptr : kc[li];
                    const float* vl = rows_mode ? nullptr : vc[li];
                    const float a_scale = 1.0f / sqrtf((float) HD);
                    const int slots = std::min(nc, 32);   // GQA blocks per row: each takes every 32nd chunk
                    // --kv-resident: the same kernels reading each cell from its staging window, ring or host row
                    auto part = [&](auto stream_on) {
                        constexpr bool S = decltype(stream_on)::value;
#if defined(__HIPCC__)
                        if constexpr (!S) {
                            if (attn_rows_device[(size_t) cur_dev] && !gqa_off &&
                                attn_rows_eligible(HD, H, HKV, rs, S, rows_mode)) {
                                k_attn_part_rows<<<dim3(std::min(nc, 64), nt * H / 4), kThreads, 0, st>>>(
                                    q, kl, vl, dpos, t0, H, HKV, ctx, a_scale, n_chunk, pacc, pm, pl, nt);
                                return;
                            }
                        }
#endif
                        if (tp && (tp_attn_rows || tp_attn_graph_rows) && p0 + t0 + nt <= kChunkCells * 4)
                            k_attn_part<S><<<dim3(graph_mode ? std::min(n_chunk, 4) : nc, nt * H), kChunkCells, 0, st>>>(
                                q, kl, vl, dpos, t0, H, HKV, ctx, a_scale, n_chunk, pacc, pm, pl, rs, stream);
#if defined(__HIPCC__)   // G = 16 holds 49 KB of static LDS: over CUDA's 48 KB, so CUDA takes k_attn_part (the same sums)
                        else if (!gqa_off && HD == 256 && H == 16 * HKV)
                            k_attn_part_gqa<16, S><<<dim3(slots, nt * HKV), kThreads, 0, st>>>(
                                q, kl, vl, dpos, t0, H, HKV, ctx, a_scale, n_chunk, pacc, pm, pl, rs, stream);
#endif
                        else if (!gqa_off && HD == 256 && H == 8 * HKV)
                            k_attn_part_gqa<8, S><<<dim3(slots, nt * HKV), kThreads, 0, st>>>(
                                q, kl, vl, dpos, t0, H, HKV, ctx, a_scale, n_chunk, pacc, pm, pl, rs, stream);
                        else
                            k_attn_part<S><<<dim3(nc, nt * H), kChunkCells, 0, st>>>(
                                q, kl, vl, dpos, t0, H, HKV, ctx, a_scale, n_chunk, pacc, pm, pl, rs, stream);
                    };
                    if (kv_resident) part(std::true_type{});
                    else part(std::false_type{});
                    k_attn_merge<<<nt * H, HD, 0, st>>>(pacc, pm, pl, gate, dpos, t0, H, n_chunk, att, rs);
                }
            }
            mm(L.wo, att, y, T);
        }
        if (tp && !fused_mixer_norm) tp_join(y, T);
        }
        if (tp_phase == 1) return;
        if (fused_mixer_norm) {
            if (tp_stats_capturing) ++tp_stats_join_norm[cur_dev];
            tp_join_norm(y, L.post_norm, h, T, true, false, !router_q8);
            xq_post = true;
        } else add_rms_post(L, T);
        if (!tp || cur_dev == home) layer_dump.mixer(x, st);
        // The shared expert needs h and xq, but neither the route selection nor
        // the routed expert output. With router-side Q8, xq becomes ready after
        // routing; otherwise it is already ready here.
        const auto before_router = T <= 4 && xq_post && !router_q8 && !lhy(li)
            ? tp_branch_mark() : nullptr;
        // routed experts (one token: the router and the shared expert's gate in one product, the gate its last row)
        // a decode batch of up to 8 rows takes the router and the shared expert's gate in one product too (rows of 257) when the fused
        // router follows; the prompt chunks and the checks keep the separate products
        const bool ext = moe_ext(T);
        // the hybrid rows path: a batch of up to hybrid_t rows; when only the MTP block is hybrid, its every batch
        // (its prompt pass too: no staging buffers then)
        const bool hy_rows = lhy(li) && (T <= hybrid_t || !main_hybrid);
        const bool mmq_rows = !hy_rows && T > kGemmT && use_mmq;
        const int router_rows = (int) g.n_expert + (ext ? 1 : 0);
        const bool fused_router = tp && tp_fuse2_router && !hy_rows && fast_k && T >= 1 && T <= 4 &&
                                  g.n_expert == 256 && Kp == 8 && N % 4 == 0;
        if (fused_router) {
            if (tp_stats_capturing) ++tp_stats_router[cur_dev];
            if (router_q8 && tp_router_4w && T == 1)
                q36tp_fuse2::launch_router_group<false, 4, true>(
                    ext ? L.router_ext : L.router, h, logits_r, N, router_rows, T, router_rows, ids, ewts,
                    L.blobs, L.stride, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, tp_route_done[cur_dev], (q36k::QB*)xq, st, router_fast);
            else if (router_q8)
                q36tp_fuse2::launch_router_group<false, 8, true>(
                    ext ? L.router_ext : L.router, h, logits_r, N, router_rows, T, router_rows, ids, ewts,
                    L.blobs, L.stride, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, tp_route_done[cur_dev], (q36k::QB*)xq, st, router_fast);
            else if (tp_router_pair && T >= 2)
                q36tp_router_pair::launch_router_group(
                    ext ? L.router_ext : L.router, h, logits_r, N, router_rows, T, router_rows, ids, ewts,
                    L.blobs, L.stride, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, tp_route_done[cur_dev], st, router_fast);
            else if (tp_router_4w && T == 1)
                q36tp_fuse2::launch_router_group<false, 4>(
                    ext ? L.router_ext : L.router, h, logits_r, N, router_rows, T, router_rows, ids, ewts,
                    L.blobs, L.stride, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, tp_route_done[cur_dev], nullptr, st, router_fast);
            else if (tp_router_fence)
                q36tp_fuse2::launch_router_group<true>(
                    ext ? L.router_ext : L.router, h, logits_r, N, router_rows, T, router_rows, ids, ewts,
                    L.blobs, L.stride, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, tp_route_done[cur_dev], nullptr, st, router_fast);
            else
                q36tp_fuse2::launch_router_group<false>(
                    ext ? L.router_ext : L.router, h, logits_r, N, router_rows, T, router_rows, ids, ewts,
                    L.blobs, L.stride, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, tp_route_done[cur_dev], nullptr, st, router_fast);
            grouped_by_route = true;
            if (router_q8 && tp_join_q8_check) {
                // verify_q8 caches scratch in vq; keep a separate allocation for each TP device.
                void* saved_vq = vq;
                vq = tp_join_q8_ref[cur_dev];
                verify_q8("TP join/router q8", h, T, " layer " + std::to_string(li));
                tp_join_q8_ref[cur_dev] = vq;
                vq = saved_vq;
            }
            if (verify_k) {
                if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
                k_gemv_f32<<<dim3(rows8(router_rows), T), kThreads, 0, st>>>(
                    ext ? L.router_ext : L.router, h, vbuf, N, router_rows);
                verify_cmp("fuse2 router logits", logits_r, vbuf, (size_t) T * router_rows);
                int32_t* vid = (int32_t*) (vbuf + 8 * 8192);
                float* vw = vbuf + 8 * 8192 + 64;
                K::native_router_topk(logits_r, vid, vw, 256, Kp, T, st);
                verify_cmp("fuse2 route ids", (const float*) ids, (const float*) vid, (size_t) T * Kp);
                verify_cmp("fuse2 route weights", ewts, vw, (size_t) T * Kp);
                group_verify(L, nullptr, T);
            }
        } else {
            if (ext) f32mm(L.router_ext, h, logits_r, N, router_rows, T);
            else f32mm(L.router, h, logits_r, N, router_rows, T);
        }
        if (!fused_router && !(!mmq_rows && route_group(L, hy_rows ? hy[li].slot_of_d : nullptr, T, router_rows)))
            K::native_router_topk(logits_r, ids, ewts, (int) g.n_expert, Kp, T, st);
        if (m->expert_trace.active() && !warming) {
            trace_experts(m->expert_trace, li, ids, size_t(T) * Kp, st);
            if (li + 1 == size_t(g.n_layers)) m->expert_trace.save();
        }
        const int64_t n_ent = (int64_t) T * Kp;
        const int32_t* prow = nullptr;
        q36tp_branch::Node before_routed = nullptr, after_routed = nullptr;
        if (hy_rows) {
            moe_hybrid_gpu(L, li, T);
        } else if (T > kGemmT && use_mmq) {   // (use_mmq: every device has the streamed prompt route)
            // a prompt chunk: each expert's weights read once for all its rows, on Strata's fused int8 kernels where they
            // cover the layer (fused_on), else on llama.cpp's MMQ.  In the hybrid mode the layer's experts come streamed
            // (stream_take); the routing counts feed the slots' scores there
            const int ne = (int) g.n_expert;
            // S4: the prompt path stays out of the peer tier's way.  A chunk has more rows than hybrid_t, so nothing of
            // it is routed (hy_rows is false above), peer_share() is never called for it, and every expert arrives in
            // card 0's staging buffer - from card 0's slots where it has one, from host RAM otherwise.  An expert the
            // peer holds has no card-0 slot, so it is staged from host RAM exactly once: no entry runs on two cards and
            // no peer row is read.  Say so once, with the price of it: this layer's peer-resident experts are the ones
            // whose card-1 copy sits idle while card 0 streams its own.
            ++prompt_chunks;
            if (peer.comp != nullptr && !prompt_tier_logged) {
                prompt_tier_logged = true;
                const size_t on_peer = li < peer.exp_in_slot.size() ? peer.exp_in_slot[li].size() : 0;
                std::fprintf(stderr, "strata-q36: prompt chunk (%d rows, layer %zu): the tier on CUDA%d serves decode only - "
                             "the whole layer streams to CUDA0, no peer row is read (%zu of %d experts sit on CUDA%d, "
                             "staged from host RAM as in solo)\n",
                             T, li, peer.device, on_peer, ne, peer.device);
            }
            const bool fz = fused_on[li] != 0;
            const bool i8l = i8_on[li] != 0;   // our int8 kernels (no sorted-row tables: they collect their own groups)
            const bool mql = !fz && !i8l;       // MMQ
            // split (MMQ only, see stream_split): the slotted experts are read in their slots, the staging buffer holds
            // the others; the counts and the sorted rows are in that order (vmap)
            const bool split = mql && lhy(li) && stream_split();
            const int S = L.n_slots;
            const int32_t* rmap = split ? hy[li].vmap_d : nullptr;
            if (mql || lhy(li)) {
                CK(cudaMemsetAsync(rcnt, 0, (size_t) ne * 4, st));
                k_route_count<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, rcnt, rmap);
            }
            if (mql) {
                // MMQ: the entries sorted by expert on the device, gate+up as one [2 FF] product per expert, SwiGLU, down
                // into rows the combine reads through entry -> sorted row
                k_route_scan<<<1, 32, 0, st>>>(rcnt, ne, rbounds, rcur, rmax);
                k_route_scatter<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, Kp, rcur, ent_dst, ent_tok, rinv, rmap);
            }
            if (!tp && (mql || lhy(li))) {
                if (mql) CK(cudaMemcpyAsync(hpin + 10, rmax, 4, cudaMemcpyDeviceToHost, st));
                if (lhy(li)) CK(cudaMemcpyAsync(h_cnt + li * g.n_expert, rcnt, (size_t) ne * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
            }
            if (lhy(li)) {
                Hy& H = hy[li];
                for (int v = 0; v < ne; ++v) {   // (split: the counts are in the MMQ order)
                    const int x = !split ? v : v < S ? H.exp_in_slot[(size_t) v] : H.host_exp[(size_t) (v - S)];
                    H.score[(size_t) x] += h_cnt[li * g.n_expert + v];
                }
            }
            // Top-k selects an expert at most once per token: T is a safe device-only MMQ launch bound.
            const int64_t maxr = !mql ? 0 : tp ? T : hpin[10];
            const uint8_t* wbase = lhy(li) ? stream_take((int) li) : L.blobs;
            if (fz) {
                // the layer's input to int8 once per token, the rows of each expert grouped on the device (no host wait),
                // then per batch of experts gate/up + SwiGLU + H to int8 + down into the entries' rows (f_slot)
                FQ::quantize_act_native(h, T, N, f_xq, st);
                PF::group(ids, n_ent, Kp, ne, f_scr, f_slot, f_src, st);
                const FQ::NativeGeom ng{L.L.gu_type, L.L.d_type, L.L.gu_row, L.L.d_row, L.L.up_off, L.L.down_off};
                for (int e = 0; e < ne; e += FQ::kQ36MaxBatch) {
                    FQ::Batch b;
                    b.e0 = e;
                    b.e1 = std::min(ne, e + FQ::kQ36MaxBatch);
                    for (int x = b.e0; x < b.e1; ++x) b.blob[x - b.e0] = wbase + (size_t) x * L.stride;
                    FQ::experts_native_ext(b, ng, ne, n_ent, f_scr, f_xq, f_src, f_ha, eparts, st);
                }
                prow = f_slot;
            } else if (i8l) {
                // our int8 expert kernels: the layer's rows quantized once, the groups per expert (blobs from wbase: the streamed ring in the hybrid mode), gate/up + SwiGLU + H to int8 and
                // the down rows into eparts by entry (prow stays null, as the grouped kernels).  A chunk whose experts average few rows takes the grouped kernels (the few-rows route).
                group_entries(L, nullptr, T, wbase);
                if (K::q36_i8_chunk_takes(n_ent, ne, i8_few)) {
                    K::native_expert_i8_quantize(h, T, N, i8x, st);
                    K::native_expert_i8(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, std::min<int64_t>(n_ent, g.n_expert), n_ent, i8x, escr, eparts, st);
                } else {
                    quant(h, N, T, xq);
                    K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
                }
            } else {
                MMQ::quantize(h, ent_tok, mq_x, L.L.gu_type, N, N, n_ent, st);
                MMQ::Product gu;
                // split: the slotted experts from their slots, the others from the staging buffer (bounds past the slots)
                auto run_mmq = [&](MMQ::Product p, size_t off) {
                    if (!split) {
                        p.w = wbase + off;
                        mctx->run(p, st);
                        return;
                    }
                    if (S > 0) {
                        MMQ::Product a = p;
                        a.w = L.blobs + off;
                        a.n = S;
                        mctx->run(a, st);
                    }
                    p.w = wbase + off;
                    p.n = ne - S;
                    p.bounds += S;
                    mctx->run(p, st);
                };
                gu.type = L.L.gu_type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = L.stride;
                gu.n = ne; gu.xq = mq_x; gu.bounds = rbounds; gu.ids = ident; gu.total_rows = n_ent; gu.max_rows = maxr;
                gu.dst = mq_gu; gu.ld_dst = 2 * FF;
                run_mmq(gu, 0);
                MMQ::swiglu(mq_gu, mq_h, n_ent, FF, false, st);
                MMQ::quantize(mq_h, nullptr, mq_hq, L.L.d_type, FF, FF, n_ent, st);
                MMQ::Product dn;
                dn.type = L.L.d_type; dn.w_rows = N; dn.w_cols = FF;
                dn.expert_bytes = L.stride; dn.n = ne; dn.xq = mq_hq; dn.bounds = rbounds; dn.ids = ident;
                dn.total_rows = n_ent; dn.max_rows = maxr; dn.dst = eparts; dn.ld_dst = N;
                run_mmq(dn, L.L.down_off);
                prow = rinv;
            }
            if (lhy(li)) stream_done();
        } else {
            group_entries(L, nullptr, T);
            if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
            if (T <= 4) before_routed = tp_branch_mark();
            if ((mtp_tpx && tp && li == m->layers.size() && T == 1) ||
                !decode_experts(L, T, std::min<int64_t>(n_ent, g.n_expert), n_ent))
                K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                         std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st, 0, tp && T == 1);
            verify_tpx_experts(L, std::min<int64_t>(n_ent, g.n_expert), n_ent);
            if (T <= 4) after_routed = tp_branch_mark();
        }
        // the shared expert, scaled by sigmoid(w . h)
        if (T > kGemmT) k_to_f16<<<grid1((int64_t) N * T), kThreads, 0, st>>>(h, x16, (int64_t) N * T);
        if (T <= kGemmT) {
            if (!shared_gu(L, T)) {
                apply(L.sh_gate, xq, sg, T);
                apply(L.sh_up, xq, su, T);
                K::native_swiglu_quantize_q8_1(sg, su, q8, FS, T, st);   // SwiGLU and its q8_1 image in one launch
            }
            mmq(L.sh_down, q8, sy, T);
        } else {
            apply(L.sh_gate, xq, sg, T);
            apply(L.sh_up, xq, su, T);
            k_swiglu<<<grid1((int64_t) T * FS), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * FS);
            mm(L.sh_down, shh, sy, T);
        }
        if (!ext) f32mm(L.sh_gate_inp, h, sgate, N, 1, T);
        if (hy_rows) {
            if (tp_hy_split) { tp_hy_pending[cur_dev] = true; return; }   // tp_layer_pair's phase 3 finishes it
            moe_hybrid_cpu(li, T);   // the CPU pool's experts (while the GPU runs the rest), merged
        }
        if (after_routed)
            tp_branch_group({before_router ? before_router : before_routed, after_routed, tp_branch_mark()});
        // the combine, the shared expert's gate, the residual add and the next norm in one launch
        moe_end(T, prow, sy, ext ? logits_r + g.n_expert : sgate, wn, hout, ext ? (int) g.n_expert + 1 : 1);
        if (!tp) layer_dump.finish(li, x, st);
    }

    /// The main model over T rows (device `tok`, positions p0 .. p0 + T - 1, also at *pos0): hmain gets every row's
    /// final normed hidden; `heads` rows from the end get logits (rows [T - heads, T): logits row r - (T - heads)) and
    /// their greedy picks (`pick`).  `verify`: a verify window (the GDN state left for commit()).
    void forward(int T, int64_t p0, int heads, bool graph_mode, bool verify) {
        if (tp) { tp_forward(T, p0, heads, verify); return; }
        dump_begin(T, p0, verify);
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        K::iq_embed_rows(m->embd_type, embd_d, m->embd_row, tok, T, N, x, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(x, d_img, d_map, N);   // a picture's cells take its rows
        if (n_dev > 1) split_enter(T);   // the inputs and the embedded rows to the other devices, the first layer's active
        if (main_hybrid && T > hybrid_t && use_mmq) stream_dev();
        input_norm(m->layers[0].attn_norm, T);   // later layers: from k_moe_out
        const size_t nl = m->layers.size();
        for (size_t l = 0; l < nl;) {
            if (dev_of[l] != cur_dev) {   // the next device's layers: the residual goes over, its norm is taken there
                split_cross(dev_of[l], T);
                input_norm(m->layers[l].attn_norm, T);
                if (main_hybrid && T > hybrid_t && use_mmq) stream_dev();
            }
            size_t e = l;   // this device's run of layers [l, e)
            while (e < nl && dev_of[e] == cur_dev) ++e;
            auto run = [&, l, e](bool gm) {
                for (size_t k = l; k < e; ++k) {
                    const bool last = k + 1 == nl;
                    const bool edge = !last && dev_of[k + 1] != dev_of[k];   // (the next layer's norm weights are on its device)
                    layer(m->layers[k], k, T, p0, pos0, gm, verify,
                          last ? m->out_norm : edge ? nullptr : m->layers[k + 1].attn_norm, last ? hmain : h);
                }
                if (e == nl && heads > 0) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
            };
            // a layer split: a device's run of layers (and the head) as one graph per window shape when no layer of it
            // takes the host's part (STRATA_Q36_SEG_GRAPHS=0: eager)
            static const bool seg_off = [] { const char* v = std::getenv("STRATA_Q36_SEG_GRAPHS"); return v && v[0] == '0'; }();
            bool can = n_dev > 1 && !seg_off && !layer_dump.enabled() && !verify_k && T <= kVerify && !rows_mode && !mtab_now && !map_on;
            for (size_t k = l; k < e && can; ++k) can = !lhy(k);
            if (can) {
                const long long key = (((long long) cur * 64 + (long long) l) * 16 + T) * 16 + heads * 2 + (verify ? 1 : 0);
                cudaGraphExec_t& gx = seg_graphs[key];
                if (!gx) {
                    cudaGraph_t graph = nullptr;
                    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                    run(true);
                    CK(cudaStreamEndCapture(st, &graph));
                    CK(cudaGraphInstantiate(&gx, graph, 0));
                    CK(cudaGraphDestroy(graph));
                }
                CK(cudaGraphLaunch(gx, st));
            } else {
                run(graph_mode);
            }
            l = e;
        }
    }
    /// logits [n][V] = W_out hn rows, and each row's greedy pick.
    void head_rows(const float* hn, int n, float* lg, int32_t* pk) {
        const auto& g = m->g;
        mm(m->head, hn, lg, n);
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, (int) g.n_vocab, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
    }

    /// The draft head: the MTP block's pick over the first `draft_n` rows of the output matrix only (the lowest token ids are
    /// the most frequent ones).  A draft only proposes: the verify window decides, so a token outside the subset is a
    /// rejected draft and nothing else - the answer is the plain greedy answer whatever draft_n is.  0 = the whole vocabulary.
    int draft_n = 0;
    // coupled drafts (set per request by the server): the noise's seed and 1 / temperature; draft_pos the cell of the
    // token being drafted
    bool gumbel_on = false;
    uint64_t g_seed = 0;
    float g_inv_t = 1.f;
    int g_top_k = 20;
    int64_t draft_pos = 0;
    // the sampler's penalties for the drafts (set per request): the window's tokens and counts, pinned + device
    bool pen_on = false;
    float pen_rep = 1.f, pen_freq = 0.f, pen_pres = 0.f;
    int pen_n = 0;
    int32_t *pen_ids_h = nullptr, *pen_ids_d = nullptr;
    float *pen_cnt_h = nullptr, *pen_cnt_d = nullptr;
    static constexpr int kPenMax = 256;
    void pen_upload() {
        CK(cudaMemcpyAsync(pen_ids_d, pen_ids_h, (size_t) pen_n * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pen_cnt_d, pen_cnt_h, (size_t) pen_n * 4, cudaMemcpyHostToDevice, st));
    }
    void pen_set(const std::vector<int32_t>& hist, int last_n, float rep, float freq, float pres) {
        pen_on = last_n != 0 && (rep != 1.f || freq != 0.f || pres != 0.f);
        if (!pen_on) return;
        if (!pen_ids_h) {
            CK(cudaHostAlloc((void**) &pen_ids_h, kPenMax * 4, cudaHostAllocPortable));
            CK(cudaHostAlloc((void**) &pen_cnt_h, kPenMax * 4, cudaHostAllocPortable));
            CK(cudaMalloc((void**) &pen_ids_d, kPenMax * 4));
            CK(cudaMalloc((void**) &pen_cnt_d, kPenMax * 4));
        }
        pen_rep = rep; pen_freq = freq; pen_pres = pres;
        const size_t from = last_n < 0 || (size_t) last_n >= hist.size() ? 0 : hist.size() - (size_t) last_n;
        std::map<int, int> c;
        for (size_t i = from; i < hist.size(); ++i) ++c[hist[i]];
        pen_n = 0;
        for (const auto& [id, k] : c) {
            if (pen_n >= kPenMax - 8) break;
            pen_ids_h[pen_n] = id;
            pen_cnt_h[pen_n] = (float) k;
            ++pen_n;
        }
        pen_upload();
    }
    void pen_push(int32_t t) {   // a draft joins the window
        if (!pen_on) return;
        for (int j = 0; j < pen_n; ++j)
            if (pen_ids_h[j] == t) { pen_cnt_h[j] += 1.f; pen_upload(); return; }
        if (pen_n >= kPenMax) return;
        pen_ids_h[pen_n] = t;
        pen_cnt_h[pen_n] = 1.f;
        ++pen_n;
        pen_upload();
    }
    void draft_hooks(int n) {
        if (pen_on && pen_n > 0) k_penalize<<<(pen_n + 255) / 256, 256, 0, st>>>(logits_m, n, pen_ids_d, pen_cnt_d, pen_n, pen_rep, pen_freq, pen_pres);
        if (spec_min_p > 0.f || mtp_conf_active || mtp_cum_active) {
            if (!d_prob) CK(cudaMalloc((void**) &d_prob, 4));
            if (!(mtp_conf_active || mtp_cum_active) || !gumbel_on)
                k_top_prob<<<1, 1024, 0, st>>>(logits_m, n, d_prob);
        }
        if (gumbel_on) k_gumbel<<<1, 1024, 0, st>>>(logits_m, n, g_inv_t, g_seed, draft_pos, g_top_k);
    }
    void draft_picked_prob(int n) {
        if ((mtp_conf_active || mtp_cum_active) && gumbel_on)
            q36_mtp_picked_prob<<<1, 1024, 0, st>>>(logits_m, n, pick_m, g_seed, draft_pos, d_prob);
    }
    void head_draft(const float* hn) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        const Mat& hd = m->mtp_head.d ? m->mtp_head : m->head;
        // (N / 32 blocks per row: 64 for Qwen3.6-35B-A3B, 96 for Qwen3.5-122B-A10B / Ornith 1.5)
        if (!fast_k || draft_n <= 0 || draft_n >= g.n_vocab || draft_n % 8 != 0 || hd.type != 8 || hd.n_in != N ||
            (N / 32 != 64 && N / 32 != 96)) {
            mm(hd, hn, logits_m, 1);
            draft_hooks((int) g.n_vocab);
            k_argmax<<<dim3(kArgBlocks, 1), kThreads, 0, st>>>(logits_m, (int) g.n_vocab, pick_m, amv, ami, false);
            k_argmax<<<dim3(1, 1), kThreads, 0, st>>>(logits_m, kArgBlocks, pick_m, amv, ami, true);
            draft_picked_prob((int) g.n_vocab);
            return;
        }
        quant(hn, N, 1, q8);
        const uint8_t* pk = nullptr;
        for (const auto& p : m->packed)
            if (std::get<0>(p) == hd.d) pk = std::get<1>(p);
        const int nb = N / 32;
        if (pk) {
            const half* dpl = reinterpret_cast<const half*>(pk + (size_t) hd.n_in * hd.n_out);
            if (nb == 96) q36k::launch_q8_rows<1, 3, true>(pk, dpl, q8, logits_m, nb, draft_n, st);
            else q36k::launch_q8_rows<1, 2, true>(pk, dpl, q8, logits_m, nb, draft_n, st);
        } else {
            if (nb == 96) q36k::launch_q8_rows<1, 3, false>(hd.d, nullptr, q8, logits_m, nb, draft_n, st);
            else q36k::launch_q8_rows<1, 2, false>(hd.d, nullptr, q8, logits_m, nb, draft_n, st);
        }
        draft_hooks(draft_n);
        k_argmax<<<dim3(kArgBlocks, 1), kThreads, 0, st>>>(logits_m, draft_n, pick_m, amv, ami, false);
        k_argmax<<<dim3(1, 1), kThreads, 0, st>>>(logits_m, kArgBlocks, pick_m, amv, ami, true);
        draft_picked_prob(draft_n);
    }

    /// The MTP block over T rows: row t reads token tok_m[t] at position p0 + t (also at *pos0_m) and the seed hidden
    /// seeds[t] (the main model's normed hidden of the position before, or the block's own for a chained draft);
    /// hmtp gets each row's normed output.  `draft`: logits of the last row and its pick (`pick_m`).
    void forward_mtp(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode) {
        if (tp) { tp_forward_mtp(T, p0, seeds, draft); return; }
        dump_begin(T, p0, false, true);
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && lhy(m->layers.size()) && T > hybrid_t && use_mmq) stream_begin({(int) m->layers.size()});
        K::iq_embed_rows(m->mtp_embd ? m->mtp_embd_type : m->embd_type,
                         m->mtp_embd ? m->mtp_embd : embd_d,
                         m->mtp_embd ? m->mtp_embd_row : m->embd_row, tok_m, T, N, y, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(y, d_img, d_map, N);
        k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);              // [e | ...]
        k_rms_ld<<<T, kThreads, 0, st>>>(seeds, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);      // [... | h]
        mm(m->eh_proj, mtp_cat, x, T);
        input_norm(m->mtp.attn_norm, T);
        layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, m->mtp_shnorm, hmtp);
        draft_pos = p0 + T;
        if (draft) head_draft(hmtp + (size_t) (T - 1) * N);
    }

    /// After a verify window of T rows: the GDN state takes the first n_keep rows (conv history and recurrence run
    /// again over the rows' kept inputs).
    void commit(int n_keep) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        for_devs([&](int d) {
            for (size_t l = 0; l < m->layers.size(); ++l) {
                const Layer& L = m->layers[l];
                if (L.attn || (!tp && dev_of[l] != d)) continue;
                k_conv_seq<<<C / 128, 128, 0, st>>>(conv[l], v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, n_keep, true);
                k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[l], v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm, m->eps,
                                                       nullptr, HK, HV, n_keep, true);
            }
            if (!tp && n_dev > 1 && d != home) CK(cudaStreamSynchronize(st));
        });
    }

    // ---- the hybrid mode
    const Layer& layer_at(int li) const { return li < (int) m->layers.size() ? m->layers[(size_t) li] : m->mtp; }

    /// A streamed forward over the state indices `seq`: the first two layers' experts start copying now.
    int n_stage = 2;   // staging buffers (STRATA_Q36_STAGE1=1 with a layer split: one, its VRAM for expert slots)
    void stream_begin(const std::vector<int>& seq) {
        stream_seq = seq;
        stream_pos = 0;
        for (int i = 0; i < n_stage && i < (int) seq.size(); ++i) stream_kick(i);
    }
    /// The prompt's MMQ reads the slotted experts where they are and only the host ones from the staging buffer (two
    /// products per matrix), so a buffer holds a layer's slotless experts, not the whole layer.  STRATA_Q36_STREAM_WHOLE=1:
    /// the whole layer through the buffer, as before.
    bool stream_split() const {
        static const bool on = std::getenv("STRATA_Q36_STREAM_WHOLE") == nullptr;
        return on && !pf_whole;
    }
    void stream_kick(int i) {   // the i-th layer of the sequence into staging buffer i % n_stage, after its last reader
        const int b = i % n_stage;
        const Layer& L = layer_at(stream_seq[(size_t) i]);
        CK(cudaStreamWaitEvent(cst, ev_used[b], 0));
        if (stream_split()) {   // the host slots are one run (and the zeroed tail after them)
            CK(cudaMemcpyAsync(stage[b], L.hblobs, (size_t) (m->g.n_expert - L.n_slots) * L.stride + kMmqTail,
                               cudaMemcpyHostToDevice, cst));
            CK(cudaEventRecord(ev_copy[b], cst));
            return;
        }
        // the experts with a VRAM slot come from it (device to device, at VRAM speed), only the others over PCIe; runs
        // of consecutive experts from the same source in one copy each.  STRATA_Q36_STREAM_ALL=1: the whole layer from
        // host memory (the first version: PCIe-bound)
        static const bool all = std::getenv("STRATA_Q36_STREAM_ALL") != nullptr;
        const int ne = (int) m->g.n_expert;
        const Hy& H = hy[(size_t) stream_seq[(size_t) i]];
        // fewer than half the experts resident (a 12 GB card): the one whole-layer copy is faster than many small ones
        // (RTX 3060, UD-Q4_K_XL at 37 of 256: pp2048 1970 whole vs 1540 in runs)
        // (host memory holds only the experts without a slot, so the copies are runs: in VRAM, consecutive slots holding
        // consecutive experts; in host memory, consecutive host slots)
        (void) all;
        for (int x = 0; x < ne;) {
            const bool dev = H.slot_of[(size_t) x] >= 0;
            int y = x + 1;
            if (dev)
                while (y < ne && H.slot_of[(size_t) y] == H.slot_of[(size_t) y - 1] + 1) ++y;
            else
                while (y < ne && H.slot_of[(size_t) y] < 0 && H.hpos[(size_t) y] == H.hpos[(size_t) y - 1] + 1) ++y;
            const size_t n = (size_t) (y - x) * L.stride;
            if (dev)
                CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.blobs + (size_t) H.slot_of[(size_t) x] * L.stride,
                                   n, cudaMemcpyDeviceToDevice, cst));
            else
                CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.hblobs + (size_t) H.hpos[(size_t) x] * L.stride, n,
                                   cudaMemcpyHostToDevice, cst));
            x = y;
        }
        CK(cudaEventRecord(ev_copy[b], cst));
    }
    const uint8_t* stream_take(int li) {
        if (stream_pos >= (int) stream_seq.size() || stream_seq[(size_t) stream_pos] != li) {
            std::fprintf(stderr, "strata-q36: the expert stream is out of step (layer %d)\n", li);
            std::exit(1);
        }
        const int b = stream_pos % n_stage;
        CK(cudaStreamWaitEvent(st, ev_copy[b], 0));
        return stage[b];
    }
    void stream_done() {
        const int b = stream_pos % n_stage;
        CK(cudaEventRecord(ev_used[b], st));
        if (stream_pos + n_stage < (int) stream_seq.size()) stream_kick(stream_pos + n_stage);
        ++stream_pos;
    }

    /// STRATA_Q36_HOST_COPIES=1: the hybrid layers' host traffic as copy commands, as before k_to_host
    static bool host_copies() {
        static const bool on = [] { const char* v = std::getenv("STRATA_Q36_HOST_COPIES"); return v && v[0] == '1'; }();
        return on;
    }
    /// The GPU half of a hybrid MoE: the routing to the host, the resident experts' entries grouped and run.
    void moe_hybrid_gpu(const Layer& L, size_t li, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int64_t n_ent = (int64_t) T * Kp;
        if (host_copies()) {
            CK(cudaMemcpyAsync(h_ids, ids, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
        } else {
            k_to_host<<<grid1(std::max<int64_t>(n_ent, (int64_t) T * N)), kThreads, 0, st>>>(ids, (int) n_ent, h, T * N, h_ids, h_h);
        }
        CK(cudaEventRecord(ev_route, st));
        group_entries(L, hy[li].slot_of_d, T);
        if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
        if (verify_k) CK(cudaMemsetAsync(eparts, 0, (size_t)n_ent * N * sizeof(float), st));
        if (!decode_experts(L, T, std::min<int64_t>(n_ent, g.n_expert), n_ent))
            K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                     std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
        verify_tpx_experts(L, std::min<int64_t>(n_ent, g.n_expert), n_ent);
    }
    /// --peer-device, the batch path (S3): the entries whose expert lives on the second card are computed there.
    /// kind[] says who takes each entry of the batch - 0 card 0's slot, 1 the CPU pool, 2 the second card.  A card-0
    /// slot always wins, so no entry is computed twice and a peer-resident expert is never re-staged from host RAM;
    /// a peer miss is kind 1 and falls through to the pool unchanged.  The peer's entries are grouped per expert, the
    /// tables go up, and the same kernels card 0 runs (card 0's q8_1 activation image + native_expert_grouped) write
    /// their rows into the pinned rows the pool fills.  Returns the entries it took (0: the pool keeps all of them).
    int peer_share(size_t li, int T) {
        PeerTier& P = peer;
        if (P.comp == nullptr || li >= m->layers.size() || li >= P.slot_of.size()) return 0;
        // S4: a prompt chunk never comes here.  Its rows exceed hybrid_t, so `hy_rows` in layer() keeps it on the prompt
        // path (card 0, every expert staged once); the tier's tables are sized for a batch of hybrid_t rows and its work
        // would be a second copy of the same rows.  The check is here so a future caller cannot hand it one.
        if (T > hybrid_t) {
            if (peer_prompt_refusals++ == 0)
                std::fprintf(stderr, "strata-q36: a prompt chunk (%d rows, layer %zu) was offered to the tier on CUDA%d: "
                             "kept on card 0 (the tier serves decode only)\n", T, li, P.device);
            return 0;
        }
        const auto& g = m->g;
        const int Kp = (int) m->top_k;
        const int64_t ne = (int64_t) g.n_expert;
        const int n_ent = T * Kp;
        if ((int64_t) n_ent > P.cap_ent) return 0;
        const Layer& L = m->layers[li];
        // the rotation's sign vectors and the 4-bit slot form are card 0's: those layers keep the pool for every entry
        if (L.L.had_block != 0 || L.L.gu_nib) return 0;
        const std::vector<int>& slot0 = hy[li].slot_of;
        static const bool vs_c0 = std::getenv("STRATA_Q36_PEER_VS_C0") != nullptr;   // the check: card 0's own experts
        const auto t_launch = Clock::now();   // S7: the host's own share of a launch (grouping, copies, kernels)
        h_kind.resize((size_t) n_ent);
        std::vector<int>& ent = peer_ent;
        ent.clear();
        long long miss = 0;
        for (int e = 0; e < n_ent; ++e) {
            const int x = h_ids[e];
            const int8_t k = slot0[(size_t) x] >= 0 ? (vs_c0 && P.has((int) li, x) ? 2 : 0) : (P.has((int) li, x) ? 2 : 1);
            h_kind[(size_t) e] = k;
            if (k == 2) ent.push_back(e);
            else if (k == 1) ++miss;   // no slot on either card: the CPU pool's row
        }
        tier_misses += miss;
        const int n_peer = (int) ent.size();
        if (n_peer == 0) {
            tier_launch_ms += ms_since(t_launch);
            return 0;
        }
        // the kernel reads a group's entries as a run of [grp_start[g], grp_start[g + 1]): sort by expert, keep the
        // batch's entry order inside each expert (a stable sort, so the rows land where the entries were)
        std::stable_sort(ent.begin(), ent.end(), [&](int a, int b) { return h_ids[a] < h_ids[b]; });
        uint8_t* const tabH = (uint8_t*) P.tab_h;
        int32_t* const gsH = (int32_t*) (tabH + P.off_gs);
        int32_t* const edH = (int32_t*) (tabH + P.off_ed);
        int32_t* const etH = (int32_t*) (tabH + P.off_et);
        unsigned long long* const gpH = (unsigned long long*) (tabH + P.off_gp);
        int ng = 0;
        for (int i = 0; i < n_peer;) {
            const int x = h_ids[ent[(size_t) i]];
            gsH[ng] = i;
            gpH[ng] = (unsigned long long) (uintptr_t) P.slot_ptr((int) li, x);   // the expert's blob on that card
            ++ng;
            while (i < n_peer && h_ids[ent[(size_t) i]] == x) {
                edH[i] = ent[(size_t) i];        // the entry's own row of cpu_out: the graph's row for that entry
                etH[i] = ent[(size_t) i] / Kp;   // and the token whose activation it reads
                ++i;
            }
        }
        gsH[ng] = n_peer;
        ((int32_t*) tabH)[0] = ng;
        // The two cards may have no peer access, so the ordering is the host's: wait until card 0 has finished this
        // layer's activation image (and, in stream order, its last reader of cpu_out), then issue the peer's work.
        while (cudaEventQuery(P.ev_xq) == cudaErrorNotReady) {
        }
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
        CK(cudaSetDevice(P.device));
        CK(cudaMemcpyAsync(P.tab, P.tab_h, P.off_et + 4 * (size_t) n_peer, cudaMemcpyHostToDevice, P.comp));
        CK(cudaMemcpyAsync((uint8_t*) P.tab + P.off_gp, tabH + P.off_gp, 8 * (size_t) ng, cudaMemcpyHostToDevice, P.comp));
        {
            const size_t xb = P.xq_bytes * (size_t) T;
            if (P.xq_peer_copy) {
                if (cudaMemcpyPeerAsync(P.xq, P.device, xq, prev, xb, P.comp) != cudaSuccess) {
                    (void) cudaGetLastError();
                    P.xq_peer_copy = false;
                }
            }
            if (!P.xq_peer_copy) {   // these cards cannot copy to each other: the image goes through the host
                CK(cudaSetDevice(prev));
                CK(cudaMemcpyAsync(P.xq_stage, xq, xb, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaSetDevice(P.device));
                CK(cudaMemcpyAsync(P.xq, P.xq_stage, xb, cudaMemcpyHostToDevice, P.comp));
            }
        }
        K::native_expert_grouped(L.L, (const unsigned long long*) ((uint8_t*) P.tab + P.off_gp),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_gs),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_ng),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_ed),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_et), std::min<int64_t>(n_peer, ne),
                                 n_peer, P.xq, P.escr, cpu_out, P.comp);
        CK(cudaEventRecord(P.ev_done, P.comp));
        CK(cudaSetDevice(prev));
        P.entries += n_peer;
        ++P.launches;
        // S7: the launch's bill - the activation image and the tables across PCIe, the rows back, and the expert-blob
        // bytes card 1 read for them out of its own VRAM
        tier_hits += n_peer;
        tier_in += (unsigned long long) P.xq_bytes * (unsigned long long) T + (unsigned long long) P.off_et +
                   4 * (unsigned long long) n_peer + 8 * (unsigned long long) ng;
        tier_out += (unsigned long long) n_peer * (unsigned long long) g.n_embd * 4;
        tier_blob += (unsigned long long) ng * (unsigned long long) L.L.bytes;
        tier_launch_ms += ms_since(t_launch);
        return n_peer;
    }
    /// The CPU half: the entries without a slot on either card (ggml-cpu's arithmetic for the layer's formats), their
    /// rows uploaded and merged into the entries' rows.  The second card's entries are launched first and land in the
    /// same pinned rows, so this side is unchanged: it skips them and the upload waits on the peer's event.
    void moe_hybrid_cpu(size_t li, int T) {
#if defined(STRATA_Q36_CPU_POOL)
        namespace C = strata::kernels::cpu;
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        Hy& H = hy[li];
        const Layer& L = layer_at((int) li);
        while (cudaEventQuery(ev_route) == cudaErrorNotReady) {
        }
        const auto t0 = Clock::now();
        // --peer-device (S3): the second card's share of this layer, launched before the pool so the two run side by
        // side; ev_xq is card 0's promise that xq holds this layer's image.
        const bool peer_on = peer.comp != nullptr && li < m->layers.size();
        if (peer_on) CK(cudaEventRecord(peer.ev_xq, st));
        const int n_peer = peer_on ? peer_share(li, T) : 0;
        // the missed entries per expert (up to MAXT tokens per job)
        jobs.clear();
        std::vector<char> quantized((size_t) T, 0);
        int n_cpu = 0;
        std::map<int, size_t> open;   // expert -> its job with room
        const bool defer = rows_deferred && li < m->layers.size();
        if (defer) {
            if (row_ids.size() < m->layers.size()) row_ids.resize(m->layers.size());
            row_ids[li].assign(h_ids, h_ids + n_ent);
        }
        for (int e = 0; e < n_ent; ++e) {
            const int x = h_ids[e];
            if (!defer) H.score[(size_t) x] += 1.0;
            // Only read h_kind when peer_share populated it (n_peer > 0); otherwise fall back cleanly to card-0/CPU split.
            const int8_t k = n_peer > 0 ? h_kind[(size_t) e] : (int8_t) (H.slot_of[(size_t) x] < 0 ? 1 : 0);
            h_miss[e] = k != 0;
            if (k == 0) continue;
            if (k == 2 && cpu_chk == nullptr) continue;   // the second card computes this entry's row
            if (k != 2) ++n_cpu;
            const int t = e / Kp;
            if (!quantized[(size_t) t]) {
                C::native_quant_act(H.fmt, h_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                quantized[(size_t) t] = 1;
            }
            auto it = open.find(x);
            if (it == open.end() || jobs[it->second].nt == C::MAXT) {
                C::ExpertJobMulti j;
                j.blob = L.hblobs + (size_t) H.hpos[(size_t) x] * L.stride;
                jobs.push_back(j);
                it = open.insert_or_assign(x, jobs.size() - 1).first;
            }
            C::ExpertJobMulti& j = jobs[it->second];
            j.nact[j.nt] = acts + (size_t) t * C::kNativeActBytes;
            j.out[j.nt] = (k == 2 ? cpu_chk : cpu_out) + (size_t) e * N;
            ++j.nt;
        }
        hy_cpu += n_cpu;
        hy_gpu += n_ent - n_cpu - n_peer;
        if (!jobs.empty()) pool->run_split_multi_native(H.fmt, jobs.data(), (int) jobs.size());
        hy_cpu_ms += ms_since(t0);
        if (n_peer > 0) {   // S7: this is the host blocked on card 1 (the rows it writes into cpu_out)
            const auto w0 = Clock::now();
            CK(cudaEventSynchronize(peer.ev_done));   // the upload below reads the peer's rows
            tier_wait_ms += ms_since(w0);
        }
        if (n_cpu == 0 && n_peer == 0) return;
        if (host_copies()) {
            CK(cudaMemcpyAsync(ecpu, cpu_out, (size_t) n_ent * N * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_miss, h_miss, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
            k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, ecpu, d_miss, N);
        } else {
            k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, cpu_out, h_miss, N);   // read over the bus, missed rows only
        }
        if (n_peer > 0 && cpu_chk != nullptr) {
            static const bool vs_c0 = std::getenv("STRATA_Q36_PEER_VS_C0") != nullptr;
            CK(cudaEventSynchronize(peer.ev_done));
            int bad = 0, n_cmp = n_peer;
            if (vs_c0) {
                // STRATA_Q36_PEER_VS_C0: the rows both cards computed, the peer's against card 0's, bit for bit
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(cpu_chk, eparts, (size_t) n_ent * N * 4, cudaMemcpyDeviceToHost));
                n_cmp = 0;
                for (int e = 0; e < n_ent; ++e) {
                    if (h_kind[(size_t) e] != 2 || H.slot_of[(size_t) h_ids[e]] < 0) continue;   // not on both cards
                    ++n_cmp;
                    const float* pa = cpu_out + (size_t) e * N;   // the second card's row
                    const float* pb = cpu_chk + (size_t) e * N;   // card 0's row
                    bool diff = false;
                    for (int i = 0; i < N; ++i)
                        if (pa[i] != pb[i]) { diff = true; chk_max = std::max(chk_max, (double) std::fabs(pa[i] - pb[i])); }
                    if (diff) ++bad;
                }
            } else {
                for (int e = 0; e < n_ent; ++e) {
                    if (h_kind[(size_t) e] != 2) continue;
                    const float* a = cpu_chk + (size_t) e * N;
                    const float* b = cpu_out + (size_t) e * N;
                    bool diff = false;
                    for (int i = 0; i < N; ++i)
                        if (a[i] != b[i]) { diff = true; chk_max = std::max(chk_max, (double) std::fabs(a[i] - b[i])); }
                    if (diff) ++bad;
                }
            }
            chk_rows += n_cmp;
            chk_bad += bad;
            static int shown = 0;
            if (bad != 0 || shown < 8) {
                std::fprintf(stderr, "strata-q36: peer rows L%zu: %d entries%s, %d differ (max %.3g); total %lld of %lld "
                             "rows\n", li, n_cmp, vs_c0 ? " on both cards" : "", bad, chk_max, chk_bad, chk_rows);
                ++shown;
            }
        }
        // TP reuses the pinned CPU buffers for its second rank. Finish the first rank's read before overwriting them.
        if (tp) CK(cudaStreamSynchronize(st));
#else
        (void) li;
        (void) T;
#endif
    }

    /// The slots to the experts the routing used most (the counts halved each time): at most max_swaps replacements
    /// over all layers, between forwards (the copies are on the engine's stream).
    /// The routing counts as an STRP v1 profile (what tools/make_profile.py writes and --expert-profile reads):
    /// every (layer, expert) pair, most counted first, the untouched ones last. Written atomically at each rebalance.
    void dump_expert_profile() {
        if (dump_profile.empty() || !m) return;
        const int64_t ne = (int64_t) m->g.n_expert;
        const size_t nl = m->layers.size();
        std::vector<std::pair<double, std::pair<uint16_t, uint16_t>>> pairs;
        pairs.reserve(nl * (size_t) ne);
        for (size_t li = 0; li < nl; ++li)
            for (int64_t x = 0; x < ne; ++x) {
                const double sc = li < hy.size() && (size_t) x < hy[li].score.size() ? hy[li].score[(size_t) x] : 0.0;
                pairs.push_back({sc, {(uint16_t) li, (uint16_t) x}});
            }
        std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        uint32_t slot_total = 0;
        for (const auto& H : hy) slot_total += (uint32_t) H.exp_in_slot.size();
        const std::string tmp = dump_profile + ".partial";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "strata-q36: cannot write %s\n", tmp.c_str()); return; }
        const char magic[4] = {'S', 'T', 'R', 'P'};
        const uint32_t hdr[5] = {1u, (uint32_t) nl, (uint32_t) ne, slot_total, (uint32_t) pairs.size()};
        std::fwrite(magic, 1, 4, f);
        std::fwrite(hdr, sizeof(uint32_t), 5, f);
        for (const auto& pr : pairs) {
            const uint16_t e[2] = {pr.second.first, pr.second.second};
            std::fwrite(e, sizeof(uint16_t), 2, f);
        }
        std::fclose(f);
        if (std::rename(tmp.c_str(), dump_profile.c_str()) != 0)
            std::fprintf(stderr, "strata-q36: cannot rename %s\n", tmp.c_str());
    }

    void rebalance(int max_swaps, bool after_prompt = false) {
        static const bool off = std::getenv("STRATA_Q36_FIXED_SLOTS") != nullptr;   // the slots as placed (tests)
        if (!m->hybrid || off || warming) return;
        if (tp && !tp_rebalancing) {
            tp_rebalancing = true;
            for (int d = 0; d < 2; ++d) { use_dev(d); rebalance(max_swaps, after_prompt); }
            use_dev(home);
            tp_rebalancing = false;
            return;
        }
        // STRATA_Q36_SWAP_MARGIN=c: a newcomer takes a slot only when its routing count beats the resident's by more
        // than c (0, the default: any lead), so near-ties stop trading places after every prompt
        static const double swap_margin = [] { const char* v = std::getenv("STRATA_Q36_SWAP_MARGIN"); return v ? std::atof(v) : 0.0; }();
        const auto t_reb = Clock::now();
        const long long sw0 = hy_swaps;
        const int64_t ne = m->g.n_expert;
        int left = max_swaps;
        dump_expert_profile();
        // an evicted expert goes to the host slot of the one that takes its VRAM slot: its blob comes down first (a
        // batch of them through the pinned bounce buffer), then the new ones go up
        struct Swap { int s, x, y; };
        std::vector<Swap> todo;
        auto flush = [&](size_t li) {
            if (todo.empty()) return;
            Hy& H = hy[li];
            const Layer& L = layer_at((int) li);
            for (size_t i = 0; i < todo.size(); ++i)
                CK(cudaMemcpyAsync(bounce + i * L.stride, L.blobs + (size_t) todo[i].s * L.stride, L.L.bytes,
                                   cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            for (size_t i = 0; i < todo.size(); ++i) {
                const Swap& w = todo[i];
                const int hx = H.hpos[(size_t) w.x];
                CK(cudaMemcpyAsync(L.blobs + (size_t) w.s * L.stride, L.hblobs + (size_t) hx * L.stride, L.L.bytes,
                                   cudaMemcpyHostToDevice, st));
            }
            CK(cudaStreamSynchronize(st));
            for (size_t i = 0; i < todo.size(); ++i) {
                const Swap& w = todo[i];
                const int hx = H.hpos[(size_t) w.x];
                std::memcpy(L.hblobs + (size_t) hx * L.stride, bounce + i * L.stride, L.L.bytes);
                H.hpos[(size_t) w.y] = hx;
                H.host_exp[(size_t) hx] = w.y;
                H.hpos[(size_t) w.x] = -1;
            }
            todo.clear();
        };
        for (size_t li = 0; li < hy.size() && left > 0; ++li) {
            Hy& H = hy[li];
            const Layer& L = layer_at((int) li);
            const int S = L.n_slots;
            if (S <= 0 || S >= ne) continue;
            if (!tp) use_dev(dev_of[li]);
            std::vector<int> order((size_t) ne);
            for (int x = 0; x < ne; ++x) order[(size_t) x] = x;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return H.score[(size_t) a] > H.score[(size_t) b]; });
            // residents outside the top S, lowest score first: the slots to give away
            std::vector<int> victims;
            for (int s = 0; s < S; ++s) victims.push_back(s);
            std::sort(victims.begin(), victims.end(), [&](int a, int b) {
                return H.score[(size_t) H.exp_in_slot[(size_t) a]] < H.score[(size_t) H.exp_in_slot[(size_t) b]];
            });
            size_t vi = 0;
            bool changed = false;
            for (int i = 0; i < S && left > 0; ++i) {
                const int x = order[(size_t) i];
                if (H.slot_of[(size_t) x] >= 0) continue;
                // S6: an expert the tier already holds is on a GPU anyway, and a second copy would keep a tier slot the
                // pool then never asks for (a card-0 slot wins the entry), so the tier keeps its claim
                if (peer.comp != nullptr && peer.has((int) li, x)) continue;
                while (vi < victims.size()) {
                    const int s = victims[vi];
                    const int y = H.exp_in_slot[(size_t) s];
                    if (H.score[(size_t) y] + swap_margin >= H.score[(size_t) x]) { vi = victims.size(); break; }
                    // y must not be in the top S itself
                    ++vi;
                    H.slot_of[(size_t) y] = -1;
                    H.slot_of[(size_t) x] = s;
                    H.exp_in_slot[(size_t) s] = x;
                    // (x evicted earlier in this batch has no host slot yet: the batch lands first)
                    if (H.hpos[(size_t) x] < 0 || (todo.size() + 1) * L.stride > bounce_bytes) flush(li);
                    todo.push_back({s, x, y});
                    --left;
                    ++hy_swaps;
                    changed = true;
                    break;
                }
                if (vi >= victims.size()) break;
            }
            flush(li);
            if (changed) {
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
                H.fill_vmap(S);
                CK(cudaMemcpyAsync(H.vmap_d, H.vmap.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
            }
            for (double& v : H.score) v *= 0.5;
            CK(cudaStreamSynchronize(st));   // slot_of's host copy is pageable: the upload is done before it changes
        }
        if (!tp) use_dev(home);
        CK(cudaStreamSynchronize(st));
        const int kind = after_prompt ? 1 : 0;
        hy_reb_ms[kind] += ms_since(t_reb);
        ++hy_reb_n[kind];
        hy_reb_sw[kind] += hy_swaps - sw0;
    }

    /// S6 --peer-device: the tier follows the conversation the way card 0's slots do.  Same ledger, no new accounting:
    /// `hy[li].score` (routing counts, halved by rebalance()).  At each boundary the most-routed experts that NEITHER
    /// card holds take the slots of the tier's least-counted residents of that layer, up to --peer-swaps per layer; a
    /// swap is one blob copy from the pinned host arena into that slot of the peer's arena, at that layer's own stride,
    /// so a layer only ever trades with itself and its slots keep their blob size.  The copy is issued on the peer's
    /// stream, behind its own launches, and only from after_rows(): between forwards, never inside a verify window or a
    /// decode step.  Nothing on card 0 moves; `slot_of` is host state that the next peer_share() reads, and the peer has
    /// no device slot table, so there is nothing else to publish.  STRATA_Q36_PEER_FIXED: the tier as the profile left it.
    void peer_rebalance(int max_swaps) {
        PeerTier& P = peer;
        if (m == nullptr || !m->hybrid) return;
        if (P.comp == nullptr || P.arena == nullptr || P.slots <= 0 || P.slot_of.size() < m->layers.size()) return;
        static const bool fixed = std::getenv("STRATA_Q36_PEER_FIXED") != nullptr;
        if (fixed || warming || rows_deferred) return;
        static const int per_layer = [] {
            const char* s = std::getenv("STRATA_Q36_PEER_SWAPS");   // swaps per layer, per rebalance
            const int v = s ? std::atoi(s) : 4;
            return v < 0 ? 0 : v;
        }();
        static const long long mib_cap = [] {
            const char* s = std::getenv("STRATA_Q36_PEER_SWAP_MIB");   // the copies one rebalance may cost
            return (long long) (s ? std::atoi(s) : 512) << 20;
        }();
        const int per = std::min(max_swaps, per_layer);
        if (per <= 0) return;
        long long budget = mib_cap;
        static const bool show = std::getenv("STRATA_Q36_PEER_SWAP_QUIET") == nullptr;   // one line per swap
        const int64_t ne = m->g.n_expert;
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
        if (cudaSetDevice(P.device) != cudaSuccess) { (void) cudaGetLastError(); return; }
        int swaps = 0;
        int layers_touched = 0;
        for (size_t li = 0; li < m->layers.size(); ++li) {
            const Layer& L = m->layers[li];
            if (li >= hy.size()) break;
            const Hy& H = hy[li];
            std::vector<int>& so = P.slot_of[li];
            std::vector<int>& es = P.exp_in_slot[li];
            const int S = (int) es.size();
            if (S <= 0 || so.size() != (size_t) ne) continue;
            if (H.slot_of.size() != (size_t) ne || H.hpos.size() != (size_t) ne) continue;   // a layer whole on card 0 (MTP-only hybrid)
            // the most-routed experts neither card holds, most counted first (the ones the conversation keeps wanting
            // and that no GPU has a blob of)
            std::vector<int> cand;
            for (int64_t x = 0; x < ne; ++x)
                if (so[(size_t) x] < 0 && H.slot_of[(size_t) x] < 0 && H.hpos[(size_t) x] >= 0 && H.score[(size_t) x] > 0.0)
                    cand.push_back((int) x);
            if (cand.empty()) continue;
            std::sort(cand.begin(), cand.end(), [&](int a, int b) {
                return H.score[(size_t) a] != H.score[(size_t) b] ? H.score[(size_t) a] > H.score[(size_t) b] : a < b;
            });
            // this layer's least-counted residents, lowest first: the slots to give away
            std::vector<int> vic((size_t) S);
            for (int s = 0; s < S; ++s) vic[(size_t) s] = s;
            std::sort(vic.begin(), vic.end(), [&](int a, int b) {
                const double sa = H.score[(size_t) es[(size_t) a]], sb = H.score[(size_t) es[(size_t) b]];
                return sa != sb ? sa < sb : a < b;
            });
            size_t vi = 0;
            int mine = 0;
            for (size_t ci = 0; ci < cand.size() && mine < per && vi < vic.size(); ++ci) {
                const int x = cand[ci];
                const int s = vic[vi];
                const int y = es[(size_t) s];
                if (H.score[(size_t) y] >= H.score[(size_t) x]) break;   // nothing left in this layer worth moving
                ++vi;
                so[(size_t) y] = -1;
                so[(size_t) x] = s;
                es[(size_t) s] = x;
                // (the host arena holds only card 0's slotless experts, at hpos: an expert without a card-0 slot has one)
                CK(cudaMemcpyAsync(P.arena + P.off[li] + (size_t) s * P.stride[li],
                                   L.hblobs + (size_t) H.hpos[(size_t) x] * L.stride, L.L.bytes, cudaMemcpyHostToDevice, P.comp));
                budget -= (long long) L.L.bytes;
                ++mine;
                ++swaps;
                ++P.swaps;
                P.swap_bytes += (long long) L.L.bytes;
                if (show)
                    std::fprintf(stderr, "strata-q36: peer swap L%zu: expert %d into slot %d, expert %d out "
                                 "(counts %.1f vs %.1f)\n", li, x, s, y, H.score[(size_t) x], H.score[(size_t) y]);
            }
            if (mine > 0) ++layers_touched;
            if (budget <= 0) break;
        }
        // the copies read card 0's host arena, whose places the next rebalance() moves (hpos): done before it can
        if (swaps > 0) CK(cudaStreamSynchronize(P.comp));
        CK(cudaSetDevice(prev));
        if (swaps > 0) {
            const long long n = tier_hits + tier_misses;
            std::fprintf(stderr, "strata-q36: peer tier: %d swap(s) over %d layer(s) at position %lld, %.1f MiB copied, "
                         "%lld in all; hits so far %lld of %lld entries (%.1f%%)\n", swaps, layers_touched, (long long) pos,
                         (double) P.swap_bytes / (double) (1 << 20), P.swaps, tier_hits, n,
                         n ? 100.0 * (double) tier_hits / (double) n : 0.0);
        }
    }

    void shrink_att(size_t floats) {
        CK(cudaDeviceSynchronize());
        CK(cudaFree(att_s));
        CK(cudaFree(att_p16));
        kAttScoreFloats = floats;
        att_s = dalloc(kAttScoreFloats);
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
        CK(cudaDeviceSynchronize());
    }
    void reset_graphs() {
        for (GSet& gset : gsets) {
            for (cudaGraphExec_t* g : {&gset.g1, &gset.gm1})
                if (*g) { CK(cudaGraphExecDestroy(*g)); *g = nullptr; }
            for (auto& g : gset.gv)
                if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        }
        for (auto& kv : row_graphs)
            if (kv.second) CK(cudaGraphExecDestroy(kv.second));
        row_graphs.clear();
    }

    template <class F> void graph_run(cudaGraphExec_t& gx, F body) {
        if (!use_graph || layer_dump.enabled() || verify_k) { body(); return; }
        if (!gx) {
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            body();
            const cudaError_t ec = cudaStreamEndCapture(st, &graph);
            const cudaError_t ei = (ec == cudaSuccess && graph != nullptr) ? cudaGraphInstantiate(&gx, graph, 0) : ec;
            if (graph != nullptr) (void) cudaGraphDestroy(graph);
            if (ei != cudaSuccess) {
                if (strata::core::volta_forever_active()) {
                    (void) cudaGetLastError();
                    std::fprintf(stderr, "strata-q36: CUDA Graph instantiate returned %s under volta-forever "
                                         "(sm_70 512-thread graph limit); running stream launches\n",
                                 cudaGetErrorString(ei));
                    use_graph = false;
                    body();
                    return;
                }
                CK(ei);
            }
        }
        CK(cudaGraphLaunch(gx, st));
    }

    // ---- pictures (--vision).  A request with pictures hands the engine its rows (the encoder's, in prompt order), the
    // cell -> row map of its <|image_pad|> cells and the M-RoPE table of its prompt cells; the cells below the prompt
    // length take their rotary positions from the table, the text after it continues at cell + delta (what the pictures
    // did not use of their cells: llama.cpp's mtmd advances the text position by max(nx, ny) per picture).
    bool img_active = false;
    void set_images(const std::vector<float>& rows, const std::vector<int32_t>& cell_row, const std::vector<int32_t>& mrope,
                    int64_t n_prompt, int32_t delta) {
        const size_t need = rows.size();
        for_devs([&](int) {
            if (need > img_cap) {
                CK(cudaDeviceSynchronize());
                if (d_img) CK(cudaFree(d_img));
                CK(cudaMalloc((void**) &d_img, need * 4));
                img_cap = need;
            }
            CK(cudaMemcpy(d_img, rows.data(), need * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_mtab, mrope.data(), mrope.size() * 4, cudaMemcpyHostToDevice));
        });
        img_map = cell_row;
        img_prompt_cells = n_prompt;
        img_active = true;
        set_delta(delta);
    }
    void clear_images() {
        img_map.clear();
        img_active = false;
        img_prompt_cells = 0;
        mtab_now = nullptr;
        map_on = false;
        set_delta(0);
    }
    /// A forward over the cells [c0, c0 + T): the picture rows of its cells, and the table when it is a prompt's.
    void chunk_pictures(int64_t c0, int T) {
        mtab_now = nullptr;
        map_on = false;
        if (!img_active) return;
        if (c0 < img_prompt_cells) mtab_now = d_mtab;
        bool any = false;
        for (int j = 0; j < T; ++j) {
            const int64_t c = c0 + j;
            const int32_t v = c < (int64_t) img_map.size() ? img_map[(size_t) c] : -1;
            h_map[j] = v;
            any = any || v >= 0;
        }
        if (any) {
            CK(cudaMemcpyAsync(d_map, h_map, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            map_on = true;
        }
    }

    /// The tokens at the current position: a prompt in chunks (eager), one token from the decode graph.  The last
    /// token's logits stay in `logits` (its greedy pick in `pick`), hlast its normed hidden.  With the MTP block the
    /// prompt also runs through it (its K / V for every position: row q reads h_{q-1} and token q).  on_chunk(done) runs
    /// after every chunk; false ends the read there (a cancelled request): the tokens processed are returned.
    template <class F> int64_t process(const int32_t* toks, int64_t n, F on_chunk_) {
        const int N = (int) m->g.n_embd;
        auto on_chunk = [&](int64_t done) -> bool {   // a callback returning void never cancels
            if constexpr (std::is_void_v<decltype(on_chunk_(done))>) {
                on_chunk_(done);
                return true;
            } else {
                return on_chunk_(done);
            }
        };
        if (n == 1) {
            CK(cudaStreamSynchronize(st));   // the pinned staging is free again
            hpin[0] = toks[0];
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            chunk_pictures(pos, 1);
            rows_deferred = true;
            // a prompt cell of a picture request (its rotary position is in the table, its row a picture's) runs eagerly
            if (mtab_now || map_on) forward(1, pos, 1, false, false);
            else graph_run(gs().g1, [&] { forward(1, pos, 1, use_graph, false); });
            rows_deferred = false;
            // The main forward above does not fill the MTP block's KV cache. A one-token
            // prompt extension must catch up that row before the next draft attends to it.
            if (m->has_mtp && mtp_d > 0) {
                CK(cudaMemcpyAsync(mtp_seed(), hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(tok_m, hpin, 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
                forward_mtp(1, pos, mtp_seed(), false, false);
            }
            mtab_now = nullptr;
            map_on = false;
            CK(cudaMemcpyAsync(hlast, hmain, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            pos += 1;
            after_rows(1);
            ckpt_maybe();   // (a decode step crossed a multiple of the checkpoint interval)
            on_chunk(1);
            return 1;
        }
        for (int64_t i = 0; i < n; i += tmax) {
            const int T = (int) std::min<int64_t>(tmax, n - i);
            CK(cudaStreamSynchronize(st));
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            chunk_pictures(pos, T);
            forward(T, pos, i + T == n ? 1 : 0, false, false);
            if (m->has_mtp && mtp_d > 0) {
                // seeds: h_{q-1} for each row q: hlast, then this chunk's rows 0 .. T - 2 (in `y`, free here)
                CK(cudaMemcpyAsync(mtp_seed(), hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                if (T > 1)
                    CK(cudaMemcpyAsync(mtp_seed() + N, hmain, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(tok_m, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
                forward_mtp(T, pos, mtp_seed(), false, false);
            }
            CK(cudaMemcpyAsync(hlast, hmain + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            pos += T;
            CK(cudaStreamSynchronize(st));
            ckpt_maybe();   // (a prompt chunk crossed a multiple of the checkpoint interval)
            mtab_now = nullptr;
            map_on = false;
            if (!on_chunk(i + T)) {
                if (m->hybrid) rebalance(hybrid_swaps_after_prompt, true);
                return i + T;
            }
        }
        if (m->hybrid) rebalance(hybrid_swaps_after_prompt, true);
        return n;
    }

    // ---- batch rows: one decode window for the next token of several sessions
    struct Row { int slot; int32_t tok; };
    long long win_count = 0;
    std::map<int, cudaGraphExec_t> row_graphs;   // by (rows, groups, kind): graphs of the batch windows
    /// A slot's rows of one window: `n` consecutive cells from the session's position (1: the next token; 2: also an MTP
    /// proposal the window verifies).
    struct Group { int slot; int n; int32_t tok[2]; };
    int32_t rows_pick[kVerify] = {};
    int rows_G_last = 0;   // groups of the window run last (commit_rows takes their keep counts)

    void run_graph_key(int key, const std::function<void()>& body) {
        if (!use_graph) { body(); return; }
        graph_run(row_graphs[key], body);
    }

    /// One window over the groups' rows.  `verify`: a verify window - the GDN state is read, not written (commit_rows writes
    /// it for the kept rows) and the sessions' positions stay.  The greedy picks end up in rows_pick (one per row), every
    /// row's logits in `logits`.  Without verify the sessions' positions advance by their rows.
    void run_rows(const Group* gr, int G, bool verify) {
        sess[(size_t) cur].pos = pos;
        CK(cudaStreamSynchronize(st));   // the pinned staging is free again
        int64_t pmax = 0;
        int T = 0;
        for (int g = 0; g < G; ++g) {
            const Sess& ss = sess[(size_t) gr[g].slot];
            hrow[40 + g] = gr[g].slot;
            hrow[48 + g] = T;
            hrow[56 + g] = gr[g].n;
            for (int j = 0; j < gr[g].n; ++j) {
                hrow[T] = gr[g].tok[j];
                hrow[8 + T] = (int32_t) (ss.pos + j);
                hrow[16 + T] = gr[g].slot;
                hrow[24 + T] = ss.rdelta;
                ++T;
            }
            pmax = std::max<int64_t>(pmax, ss.pos + gr[g].n - 1);
        }
        CK(cudaMemcpyAsync(tok, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gslot, hrow + 40, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_grow0, hrow + 48, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = G;
        rows_deferred = true;
        run_graph_key((verify ? 1000 : 0) + G * 10 + (T - G), [&] { forward(T, pmax, T, use_graph, verify); });
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow + 32, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < T; ++r) rows_pick[r] = hrow[32 + r];
        if (!verify)
            for (int g = 0; g < G; ++g) sess[(size_t) gr[g].slot].pos += gr[g].n;
        pos = sess[(size_t) cur].pos;
        rows_G_last = G;
        if (m->hybrid) {
            count_rows(T);
            if (++win_count % kRebalanceEvery == 0) rebalance(8);
        }
    }
    /// One window for the next token of each of the rows' sessions (no proposals): the greedy picks in rows_pick.
    void step_rows(const Row* rows, int nb) {
        Group gr[kVerify];
        for (int r = 0; r < nb; ++r) gr[r] = {rows[r].slot, 1, {rows[r].tok, 0}};
        run_rows(gr, nb, false);
    }
    /// After run_rows(.., verify = true): the GDN state of group g takes its first keep[g] rows (the conv history and the
    /// recurrence run again over the rows' kept inputs, as commit() does) and the session advances by keep[g].
    void commit_rows(const Group* gr, const int* keep, int G) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        sess[(size_t) cur].pos = pos;
        for (int i = 0; i < G; ++i) hrow[56 + i] = keep[i];   // (hrow's slot / first-row words are the window's, unchanged)
        rows_mode = true;
        rows_G = G;
        for_devs([&](int d) {
            CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
            run_graph_key(2000 + G, [&] {
                for (size_t l = 0; l < m->layers.size(); ++l) {
                    const Layer& L = m->layers[l];
                    if (L.attn || (!tp && dev_of[l] != d)) continue;
                    k_conv_seq<<<dim3(C / 128, G), 128, 0, st>>>(nullptr, v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, 1, true,
                                                                 d_conv_tab + l * n_sess, d_gslot, d_grow0, d_gcnt);
                    k_gdn_seq<<<dim3(HV, G), dim3(128, 4), 0, st>>>(nullptr, v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm,
                                                                    m->eps, nullptr, HK, HV, 1, true, d_S_tab + l * n_sess,
                                                                    d_gslot, d_grow0, d_gcnt);
                }
            });
            CK(cudaStreamSynchronize(st));
        });
        rows_mode = false;
        CK(cudaStreamSynchronize(st));
        for (int i = 0; i < G; ++i) sess[(size_t) gr[i].slot].pos += keep[i];
        pos = sess[(size_t) cur].pos;
    }

    /// The MTP block over rows of several sessions: row r reads token tok at cell `cell` of session `slot` and the seed
    /// hidden at `seed` (device, n_embd floats); its draft - the block's greedy pick after that row - ends up in
    /// mtp_pick[r], and the block's K / V cells are written.
    struct MtpRow { int slot; int32_t tok; int64_t cell; const float* seed; };
    int32_t mtp_pick[kVerify] = {};
    float* logits_mr = nullptr;
    int32_t* pick_mr = nullptr;
    void mtp_rows(const MtpRow* rows, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (!logits_mr) {
            logits_mr = dalloc((size_t) kVerify * g.n_vocab);
            pick_mr = dalloc_t<int32_t>(kVerify);
        }
        sess[(size_t) cur].pos = pos;
        CK(cudaStreamSynchronize(st));
        int64_t pmax = 0;
        for (int r = 0; r < T; ++r) {
            hrow[r] = rows[r].tok;
            hrow[8 + r] = (int32_t) rows[r].cell;
            hrow[16 + r] = rows[r].slot;
            hrow[24 + r] = sess[(size_t) rows[r].slot].rdelta;
            pmax = std::max<int64_t>(pmax, rows[r].cell);
            CK(cudaMemcpyAsync(mtp_seed() + (size_t) r * N, rows[r].seed, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaMemcpyAsync(tok_m, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = T;
        rows_deferred = true;
        run_graph_key(3000 + T, [&] {
            if (tp) {
                tp_forward_mtp(T, pmax, mtp_seed(), false);
                tp_head(T, T, true, false, logits_mr, pick_mr);
                return;
            }
            dump_begin(T, pmax, false, true);
            K::iq_embed_rows(m->mtp_embd ? m->mtp_embd_type : m->embd_type,
                             m->mtp_embd ? m->mtp_embd : embd_d,
                             m->mtp_embd ? m->mtp_embd_row : m->embd_row, tok_m, T, N, y, st);
            k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);                 // [e | ...]
            k_rms_ld<<<T, kThreads, 0, st>>>(mtp_seed(), N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);   // [... | h]
            mm(m->eh_proj, mtp_cat, x, T);
            k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
            layer(m->mtp, m->layers.size(), T, pmax, pos0_m, use_graph, false, m->mtp_shnorm, hmtp);
            mm(m->mtp_head.d ? m->mtp_head : m->head, hmtp, logits_mr, T);
            k_argmax<<<dim3(kArgBlocks, T), kThreads, 0, st>>>(logits_mr, (int) g.n_vocab, pick_mr, amv, ami, false);
            k_argmax<<<dim3(1, T), kThreads, 0, st>>>(logits_mr, kArgBlocks, pick_mr, amv, ami, true);
        });
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow + 32, pick_mr, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < T; ++r) mtp_pick[r] = hrow[32 + r];
    }
    /// Row r's logits of the last step_rows, on the host.
    void host_logits_row(int r, std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        CK(cudaMemcpyAsync(out.data(), logits + (size_t) r * m->g.n_vocab, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }

    /// Session dst takes session src's state: the recurrent state, the cache's first src.pos cells, the position, the
    /// pictures' offset (for a conversation read in one session that continues in another).
    void copy_session(int src, int dst) {
        if (src == dst) return;
        sess[(size_t) cur].pos = pos;
        const auto& g = m->g;
        const Sess& a = sess[(size_t) src];
        Sess& b = sess[(size_t) dst];
        const size_t C = (size_t) g.ssm_conv_channels;
        const size_t row = (size_t) ctx * cache_row_bytes();
        for_devs([&](int d) {
        for (size_t l = 0; l < a.conv.size(); ++l) {
            if (!tp && dev_of[l] != d) continue;
            if (a.conv[l]) {
                CK(cudaMemcpyAsync(b.conv[l], a.conv[l], C * (g.ssm_d_conv - 1) * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(b.S[l], a.S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4,
                                   cudaMemcpyDeviceToDevice, st));
            }
            if (a.kc[l] && a.pos > 0) {
                if (kv_resident) {   // the host copies by the CPU (the device writes of the last step done), the rings whole
                    CK(cudaStreamSynchronize(st));
                    for (int64_t h_ = 0; h_ < g.n_head_kv; ++h_) {
                        std::memcpy((char*) b.kc_host[l] + (size_t) h_ * row, (const char*) a.kc_host[l] + (size_t) h_ * row,
                                    (size_t) a.pos * cache_row_bytes());
                        std::memcpy((char*) b.vc_host[l] + (size_t) h_ * row, (const char*) a.vc_host[l] + (size_t) h_ * row,
                                    (size_t) a.pos * cache_row_bytes());
                    }
                    CK(cudaMemcpyAsync(b.kc_hot[l], a.kc_hot[l], kv_ring_bytes(), cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(b.vc_hot[l], a.vc_hot[l], kv_ring_bytes(), cudaMemcpyDeviceToDevice, st));
                    continue;
                }
                CK(cudaMemcpy2DAsync(b.kc[l], row, a.kc[l], row, (size_t) a.pos * cache_row_bytes(), (size_t) g.n_head_kv,
                                     cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpy2DAsync(b.vc[l], row, a.vc[l], row, (size_t) a.pos * cache_row_bytes(), (size_t) g.n_head_kv,
                                     cudaMemcpyDeviceToDevice, st));
            }
        }
        CK(cudaStreamSynchronize(st));
        });
        CK(cudaMemcpyAsync(b.hlast, a.hlast, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaStreamSynchronize(st));
        b.pos = a.pos;
        b.rdelta = a.rdelta;
        b.live = a.live;
        b.imgs = a.imgs;
        b.snap_pos = 0;   // its snapshot was of the state just overwritten
        b.ckpts = a.ckpts;   // the GDN checkpoints travel with the state (a conversation read alone, continued in a slot)
        b.ckpt_next = a.ckpt_next;
        b.ckpt_last_k = a.ckpt_last_k;
        if (dst == cur) load_cur();
    }
    static inline const bool snap_on = [] { const char* v = std::getenv("STRATA_Q36_SNAPSHOT"); return !(v && v[0] == '0'); }();
    /// The current session's recurrent state as it is now (pos == live.size(): a prompt just read) into its snapshot.
    void snap_save() {
        Sess& ss = sess[(size_t) cur];
        if (!snap_on || ss.snap_hlast == nullptr) return;
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels;
        for_devs([&](int d) {
            for (size_t l = 0; l < ss.conv.size(); ++l) {
                if (!tp && dev_of[l] != d) continue;
                if (!ss.conv[l]) continue;
                CK(cudaMemcpyAsync(ss.snap_conv[l], ss.conv[l], C * (g.ssm_d_conv - 1) * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(ss.snap_S[l], ss.S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4,
                                   cudaMemcpyDeviceToDevice, st));
            }
            if (tp || d == home) CK(cudaMemcpyAsync(ss.snap_hlast, ss.hlast, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaStreamSynchronize(st));
        });
        ss.snap_pos = pos;
        ss.snap_rdelta = ss.rdelta;
        ss.snap_imgs = ss.imgs;
    }
    /// The current session back to its snapshot: the recurrent state, pos, rotary offset, and live cut to the prompt.
    void snap_restore() {
        Sess& ss = sess[(size_t) cur];
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels;
        // --kv-resident: the cells below the snapshot are right in the host copy, but the reply's cells (and its
        // rejected drafts, up to kVerify past pos) took the ring rows of the cells a ring below them: those rows back
        const int64_t R = kv_resident, lo = std::max<int64_t>(0, ss.snap_pos - R),
                      hi = std::min<int64_t>(ss.snap_pos, pos + kVerify - R);
        for_devs([&](int d) {
            for (size_t l = 0; l < ss.conv.size(); ++l) {
                if (!tp && dev_of[l] != d) continue;
                if (!ss.conv[l]) continue;
                CK(cudaMemcpyAsync(ss.conv[l], ss.snap_conv[l], C * (g.ssm_d_conv - 1) * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(ss.S[l], ss.snap_S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4,
                                   cudaMemcpyDeviceToDevice, st));
            }
            if (tp || d == home) CK(cudaMemcpyAsync(ss.hlast, ss.snap_hlast, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice, st));
            if (R > 0 && hi > lo) {
                const size_t rb = cache_row_bytes();
                for (size_t l = 0; l < ss.kc.size(); ++l) {
                    if (!ss.kc[l] || (!tp && dev_of[l] != d)) continue;
                    for (int64_t c0 = lo; c0 < hi;) {   // [lo, hi) in ring order: at most one wrap
                        const int64_t n = std::min(hi - c0, R - c0 % R);
                        for (int v = 0; v < 2; ++v)
                            CK(cudaMemcpy2DAsync((char*) (v ? ss.vc_hot : ss.kc_hot)[l] + (size_t) (c0 % R) * rb, (size_t) R * rb,
                                                 (const char*) (v ? ss.vc_host : ss.kc_host)[l] + (size_t) c0 * rb, (size_t) ctx * rb,
                                                 (size_t) n * rb, (size_t) g.n_head_kv, cudaMemcpyHostToDevice, st));
                        c0 += n;
                    }
                }
            }
            CK(cudaStreamSynchronize(st));
        });
        pos = ss.snap_pos;
        ss.pos = pos;
        ss.live.resize((size_t) ss.snap_pos);
        ss.imgs = ss.snap_imgs;
        set_delta(ss.snap_rdelta);
    }
    // STRATA_Q36_PROMPT_SWAPS=n: at most n slot replacements after a prompt (each moves two expert blobs over PCIe,
    // ~0.8 ms on a V620: the full 2048 can hold the first token back by most of a second)
    int hybrid_swaps_after_prompt = std::getenv("STRATA_Q36_PROMPT_SWAPS") ? std::max(0, std::atoi(std::getenv("STRATA_Q36_PROMPT_SWAPS"))) : 2048;
    /// the MTP seed rows of a prompt chunk: a buffer the block's own forward does not use (`moe_out`, [tmax][N])
    float* mtp_seed() { return moe_out; }

    /// One speculative step with D MTP drafts (greedy): `x` is the next token (decided, not processed); `fix` the
    /// tokens of the rows the block must redo first (the drafts the last window accepted, seeded by hmain rows
    /// 0 .. fix.size() - 1 of that window).  Drafts d1 .. dD, then the window [x, d1 .. dD] through the main model;
    /// returns the accepted count a and writes the picks of rows 0 .. a (row a's pick is the token after them).
    /// `cancel`: a stop asked for before the state moves keeps only x (the caller then emits no draft), so that a request
    /// stopped mid-answer leaves the state at the tokens it has shown: a conversation that continues from them (the server's
    /// hand-over of a stopped request to a batch slot) reuses it instead of reading them again.
    int spec_step(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts, int32_t* picks,
                  const std::atomic<bool>* cancel = nullptr, const std::vector<int32_t>* lookup = nullptr) {
        const long long before_lookup = lookup_steps;
        D = spec_verify(x_tok, fix, D, drafts, lookup);
        int a = 0;
        while (a < D && hpin[2 + a] == drafts[(size_t) a]) ++a;
        if (cancel != nullptr && cancel->load()) a = 0;
        if (!warming) mtp_stats.record(D, a, lookup_steps != before_lookup);
        for (int i = 0; i <= a; ++i) picks[i] = hpin[2 + i];
        spec_commit(a);
        return a;
    }
    int device_draft_chain(int D, int64_t p, float* seeds, int last_row, float floor,
                           float& cumulative_prob, std::vector<int32_t>& drafts);
    /// A speculative step's first half: the MTP drafts and the verify window [x, d1 .. dD] (D may come back smaller:
    /// a hybrid rebalance boundary); every row's logits in `logits`, the greedy picks in hpin[2 ..].  spec_commit(a)
    /// then keeps x and the first a drafts.
    // STRATA_Q36_PROF=1: the speculative steps' time by phase on stderr every 64 steps
    bool prof = std::getenv("STRATA_Q36_PROF") != nullptr;
    double pf_mtp = 0, pf_ver = 0, pf_commit = 0, pf_host = 0, pf_cpu0 = 0;
    long long pf_steps = 0, pf_rows = 0;
    int spec_verify(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts,
                    const std::vector<int32_t>* lookup = nullptr, bool sampled_logits = false) {
        const int N = (int) m->g.n_embd;
        lg_prefetched = 0;
        const auto pt0 = Clock::now();
        // (one device: a window never steps over a rebalance position, so plain and speculative decoding see the same slot
        // tables everywhere; a layer split lets it - the rebalance then follows the window - for whole drafts every step)
        if (main_hybrid && n_dev == 1) D = std::min<int>(D, (int) (kRebalanceEvery - pos % kRebalanceEvery) - 1);
        const int T0 = (int) fix.size() + 1;   // the redo rows and the row of x
        CK(cudaStreamSynchronize(st));
        // rows of the first MTP call: (hmain row i, fix[i]) at positions pos - fix.size() + i, then (hlast, x) at pos
        for (int i = 0; i < (int) fix.size(); ++i) hpin[16 + i] = fix[(size_t) i];
        hpin[16 + fix.size()] = x_tok;
        hpin[1] = (int32_t) (pos - (int64_t) fix.size());
        CK(cudaMemcpyAsync(tok_m, hpin + 16, (size_t) T0 * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        // seeds: hmain rows 0 .. fix - 1 are the h of the positions before the fixed rows; hlast is that before x
        float* seeds = mtp_seed();
        if (!fix.empty())
            CK(cudaMemcpyAsync(seeds, hmain, fix.size() * (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(seeds + fix.size() * (size_t) N, hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        forward_mtp(T0, pos - (int64_t) fix.size(), seeds, D > 0, false);
        drafts.assign((size_t) D, 0);
        // --spec-min-p: a draft whose probability under the block is below it ends the chain (it and the ones after)
        const int n_dl = draft_n > 0 && draft_n < m->g.n_vocab ? draft_n : (int) m->g.n_vocab;
        (void) n_dl;
        const float confidence_floor = mtp_conf_active ? mtp_conf_p : spec_min_p;
        float cumulative_prob = 1.f;
        auto draft_prob = [&]() {
            if (confidence_floor <= 0.f && !mtp_cum_active) return;
            CK(cudaMemcpyAsync(hpin + 3, d_prob, 4, cudaMemcpyDeviceToHost, st));
        };
        auto prob_ok = [&]() {
            if (confidence_floor <= 0.f && !mtp_cum_active) return true;
            float pr;
            std::memcpy(&pr, hpin + 3, 4);
            cumulative_prob *= pr;
            return pr >= confidence_floor && (!mtp_cum_active || cumulative_prob >= mtp_cum_p);
        };
        const bool device_chain_step = mtp_device_chain_active && tp && !pen_on && !mtp_cost && D > 0 &&
                                       (!lookup || lookup->empty());
        if (device_chain_step) {
            ++mtp_chain_steps;
            mtp_chain_calls += D;
            D = device_draft_chain(D, pos, seeds, T0 - 1, confidence_floor, cumulative_prob, drafts);
        } else {
        if (D > 0) {
            draft_prob();
            CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            drafts[0] = hpin[2];
        }
        bool low = D > 0 && !prob_ok();
        int last_row = T0 - 1;   // the row of the previous MTP call whose output seeds the next draft
        // the lookup drafts (the text's own continuation of its last tokens, earlier in the conversation) instead of the
        // chain when they agree with the block's first draft: a longer window for repeated text (code, markup)
        if (D > 0 && lookup && !lookup->empty() && (*lookup)[0] == drafts[0] && (!mtp_lookup_active || !low)) {
            const int L = (int) std::min<size_t>(lookup->size(), (size_t) (kVerify - 1));
            const int room = (int) std::min<int64_t>(L, ctx - pos - 1);
            if (mtp_lookup_active ? (room >= 2 && room >= D) : room > D || (low && room > 0)) {
                drafts.assign(lookup->begin(), lookup->begin() + room);
                D = room;
                low = false;
                ++lookup_steps;
            }
        }
        if (low) {   // the first draft is a guess: a plain step
            D = 0;
            drafts.clear();
        }
        for (int d = 1; d < D && !(lookup_steps_mark != lookup_steps); ++d) {   // chained: (the block's own output, the last draft) at the next position
            hpin[0] = drafts[(size_t) d - 1];
            hpin[1] = (int32_t) (pos + d);
            CK(cudaMemcpyAsync(tok_m, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(seeds, hmtp + (size_t) last_row * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            last_row = 0;
            pen_push(drafts[(size_t) d - 1]);
            if (mtp_graph) graph_run(gs().gm1, [&] { forward_mtp(1, pos + d, seeds, true, use_graph); });
            else forward_mtp(1, pos + d, seeds, true, false);
            draft_prob();
            CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            drafts[(size_t) d] = hpin[2];
            if (!prob_ok()) {   // this draft and the rest dropped
                D = d;
                drafts.resize((size_t) D);
                break;
            }
        }
        }
        lookup_steps_mark = lookup_steps;
        // the verify window
        const auto pt1 = Clock::now();
        const int T = D + 1;
        hpin[16] = x_tok;
        for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
        hpin[1] = (int32_t) pos;
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        rows_deferred = true;
        tp_sampled_verify = tp && tp_logits_prefetch && sampled_logits;
        graph_run(gs().gv[T], [&] { forward(T, pos, T, use_graph, true); });
        tp_sampled_verify = false;
        rows_deferred = false;
        if (tp && tp_logits_prefetch && sampled_logits) {
            const size_t V = (size_t) m->g.n_vocab;
            if (!lg_pin) CK(cudaHostAlloc((void**) &lg_pin, (size_t) kVerify * V * 4, cudaHostAllocPortable));
            CK(cudaMemcpyAsync(lg_pin, logits, (size_t) T * V * 4, cudaMemcpyDeviceToHost, st));
            lg_prefetched = T;
        } else CK(cudaMemcpyAsync(hpin + 2, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (prof) {
            pf_mtp += std::chrono::duration<double, std::milli>(pt1 - pt0).count();
            pf_ver += ms_since(pt1);
            pf_rows += T;
            pf_host_t = Clock::now();
        }
        return D;
    }
    Clock::time_point pf_host_t;
    long long lookup_steps = 0, lookup_steps_mark = 0;   // speculative steps that took the lookup drafts
    float spec_min_p = 0.f;   // --spec-min-p (STRATA_Q36_SPEC_MIN_P): the drafts' confidence floor (0: every draft)
    float* d_prob = nullptr;
    void spec_commit(int a) {
        const int N = (int) m->g.n_embd;
        const auto pt0 = Clock::now();
        if (prof) pf_host += std::chrono::duration<double, std::milli>(pt0 - pf_host_t).count();
        commit(a + 1);
        CK(cudaMemcpyAsync(hlast, hmain + (size_t) a * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        pos += a + 1;
        after_rows(a + 1);
        ckpt_maybe();   // (a speculative step crossed a multiple of the checkpoint interval)
        if (prof) {
            CK(cudaStreamSynchronize(st));
            pf_commit += ms_since(pt0);
            if (++pf_steps % 64 == 0) {
                std::fprintf(stderr, "strata-q36 PROF %lld steps, ms/step: mtp %.2f verify %.2f (%.1f rows) host %.2f commit %.2f; "
                             "CPU pool %.2f ms/step\n", pf_steps, pf_mtp / pf_steps, pf_ver / pf_steps, (double) pf_rows / pf_steps,
                             pf_host / pf_steps, pf_commit / pf_steps, (hy_cpu_ms - pf_cpu0) / 64.0);
                pf_cpu0 = hy_cpu_ms;
            }
        }
    }
    /// The first n rows of `logits` (a verify window's) in pinned host memory (valid until the next call).
    float* lg_pin = nullptr;
    int lg_prefetched = 0;
    float* host_logits_rows(int n) {
        const size_t V = (size_t) m->g.n_vocab;
        if (!lg_pin) CK(cudaHostAlloc((void**) &lg_pin, (size_t) kVerify * V * 4, cudaHostAllocPortable));
        if (tp && tp_logits_prefetch && lg_prefetched == n) { lg_prefetched = 0; return lg_pin; }
        lg_prefetched = 0;
        CK(cudaMemcpyAsync(lg_pin, logits, (size_t) n * V * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return lg_pin;
    }

    /// The first prompt after load ran at about half speed (pp4096 rep 0: ~1770 tok/s against ~3290): the GPU's code
    /// objects, the BLAS handles' kernels and the decode graph are made on first use.  A throw-away prompt of one
    /// chunk, a decode step and (with drafts) a speculative step at load do that before the first request; then the
    /// state, the cache position and the hybrid counters are as after load.
    bool warming = false;
    void warmup() {
        const auto t0 = Clock::now();
        warming = true;
        const int32_t filler = 198;   // a newline: any token works
        // #4708: the prompt chunk may equal or exceed the context (--context 2048 with a 2048-token chunk): warm only cells that
        // exist, and start the small-prompt, decode and speculative probes in a fresh sequence instead of appending past the cache.
        std::vector<int32_t> toks((size_t) std::max(1, std::min(tmax, ctx)), filler);
        process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
        reset();
        if (tmax > kGemmT + 1 && ctx > kGemmT + 1) process(toks.data(), kGemmT + 1, [](int64_t) {});   // the smallest GEMM chunk too
        process(&filler, 1, [](int64_t) {});
        if (mtp_d > 0) {
            std::vector<int32_t> fix, drafts;
            int32_t picks[16];
            spec_step(filler, fix, mtp_d, drafts, picks);
        }
        CK(cudaStreamSynchronize(st));
        warming = false;
        for (Hy& H : hy) std::fill(H.score.begin(), H.score.end(), 0.0);
        hy_cpu = hy_gpu = hy_swaps = 0;
        hy_cpu_ms = 0;
        tier_hits = tier_misses = 0;   // S7: the warmup's own rows are not the request's
        tier_blob = tier_in = tier_out = 0;
        tier_wait_ms = tier_launch_ms = 0;
        reset();
        std::fprintf(stderr, "strata-q36: warmed up in %.1f s (one prompt chunk, a decode step%s)\n",
                     ms_since(t0) / 1000.0, mtp_d > 0 ? ", a speculative step" : "");
    }

    int greedy() {
        CK(cudaMemcpyAsync(hpin + 2, pick, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return hpin[2];
    }
    void host_logits(std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        CK(cudaMemcpyAsync(out.data(), logits, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }

    // ---- the layer split (--layer-split, as Flash-Next's engine does it): device d runs a contiguous block of layers
    // with its own buffers, its own expert slots for its layers and its own share of the hybrid mode; the last device
    // ("home") also runs the MTP block and the head, and every caller's inputs and outputs are its buffers.  A forward
    // copies the inputs to the other devices first, then the residual and the next layer's input cross once per device
    // boundary (2 x T x n_embd floats, a peer copy: through host memory when the cards have no peer access).  The
    // decode graphs are off (a graph cannot span devices).  One device: no copies, the members are its buffers.
    int n_dev = 1, cur_dev = 0, home = 0;
    std::vector<int> dev_of;                  // per state index (the layers, then the MTP block): its device
    const uint8_t* embd_d = nullptr;          // the token table on the active device
    std::map<long long, cudaGraphExec_t> seg_graphs;   // the device's runs of layers as graphs (see forward)
    std::vector<bool> dev_mmq;                // MMQ built for each device's layers
    uint8_t* bounce = nullptr;                // rebalance: the evicted experts' blobs on their way to host memory
    size_t bounce_bytes = 0;
#define Q36_DEV(X) X(st) X(x) X(h) X(y) X(qkv) X(hc) X(z) X(alpha) X(beta) X(gdn_y) X(qg) X(kx) X(vx) X(q) X(gate) \
    X(att) X(logits_r) X(eparts) X(moe_out) X(sg) X(su) X(shh) X(sy) X(sgate) X(ewts) X(logits) X(hmain) X(q8) X(xq) \
    X(escr) X(ids) X(grp_start) X(n_groups) X(ent_dst) X(ent_tok) X(tok) X(pos0) X(pick) X(grp_ptr) X(pacc) X(pm) X(pl) \
    X(amv) X(ami) X(mtp_cat) X(hmtp) X(logits_m) X(tok_m) X(pos0_m) X(pick_m) X(gsets) X(gemm) X(blas) X(att_s) \
    X(sk_part) X(att_p16) X(k16) X(v16) X(q16) X(kAttScoreFloats) X(mctx) X(rcnt) X(rcur) X(rbounds) X(rmax) X(ident) \
    X(fused_on) X(i8_on) X(n_i8) X(i8_few) X(i8x) X(use_pf) X(f_scr) X(f_xq) X(f_ha) X(f_slot) X(f_src) \
    X(rinv) X(mq_x) X(mq_hq) X(mq_gu) X(mq_h) X(x16) X(d_conv_tab) X(d_S_tab) X(d_kc_tab) X(d_vc_tab) \
    X(d_kc_hot_tab) X(d_vc_hot_tab) X(pref_kc) X(pref_vc) X(d_rcell) \
    X(d_rslot) X(d_rdelta) X(d_gslot) X(d_grow0) X(d_gcnt) X(d_mtab) X(d_delta) X(d_img) X(img_cap) X(d_map) X(ecpu) \
    X(d_miss) X(ev_route) X(stage) X(cst) X(ev_copy) X(ev_used) X(vbuf) X(vgrp) X(vx_) X(vh_) X(vq) X(logits_mr) \
    X(pick_mr) X(row_graphs) X(embd_d) X(seg_graphs)
#define Q36_DECL(n) decltype(Engine::n) n{};
    struct DevSet {
        Q36_DEV(Q36_DECL)
    };
#undef Q36_DECL
    std::vector<DevSet> devs;   // devs[d]: device d's buffers while another device is active (the active one's: empty)
    /// Device d's buffers become the members (one device: nothing to do).
    void use_dev(int d) {
#if defined(STRATA_Q36_HIP_LAUNCH_WRAP)
        if (tp_launch_stats) q36tp_stats::device = d;
#endif
        if (d == cur_dev || devs.empty()) return;
        const bool had_mtab = mtab_now != nullptr;
        if (tp) tp_swap(cur_dev, d);
#define Q36_SWAP_OUT(n) std::swap(n, devs[(size_t) cur_dev].n);
#define Q36_SWAP_IN(n) std::swap(n, devs[(size_t) d].n);
        Q36_DEV(Q36_SWAP_OUT)
        Q36_DEV(Q36_SWAP_IN)
#undef Q36_SWAP_OUT
#undef Q36_SWAP_IN
        cur_dev = d;
        CK(cudaSetDevice(d));
        if (had_mtab) mtab_now = d_mtab;
        xq_ready = false;
    }
    /// fn(d) with each device active in turn, home last (and active after).
    template <class F> void for_devs(F fn) {
        for (int d = 0; d < n_dev; ++d) {
            if (d == home) continue;
            use_dev(d);
            fn(d);
        }
        use_dev(home);
        fn(home);
    }
    /// A forward's inputs (written to home's buffers by the callers) to the other devices, then the first layer's device.
    void split_enter(int T) {
        CK(cudaStreamSynchronize(st));
        for (int d = 0; d < n_dev; ++d) {
            if (d == home) continue;
            DevSet& o = devs[(size_t) d];
            auto cp = [&](void* dst, const void* src, size_t bytes) {
                if (dst && src && bytes) CK(cudaMemcpyPeerAsync(dst, d, src, home, bytes, o.st));
            };
            cp(o.tok, tok, (size_t) T * 4);
            cp(o.pos0, pos0, 4);
            if (d == dev_of[0]) cp(o.x, x, (size_t) T * m->g.n_embd * 4);   // the embedded rows (the token table is home's)
            if (rows_mode) {
                for (auto pr : {std::make_pair(o.d_rcell, d_rcell), std::make_pair(o.d_rslot, d_rslot),
                                std::make_pair(o.d_rdelta, d_rdelta), std::make_pair(o.d_gslot, d_gslot),
                                std::make_pair(o.d_grow0, d_grow0), std::make_pair(o.d_gcnt, d_gcnt)})
                    cp(pr.first, pr.second, (size_t) kVerify * 4);
            }
            if (map_on) cp(o.d_map, d_map, (size_t) T * 4);
        }
        use_dev(dev_of[0]);
    }
    /// The residual x (T rows) from the active device to device `to`, which becomes active.
    void split_cross(int to, int T) {
        const auto& g = m->g;
        const size_t bytes = (size_t) T * g.n_embd * 4;
        CK(cudaStreamSynchronize(st));
        DevSet& o = devs[(size_t) to];
        CK(cudaMemcpyPeerAsync(o.x, to, x, cur_dev, bytes, o.st));
        use_dev(to);
    }
    /// A streamed prompt chunk on the active device: its hybrid main layers' experts through its staging pair.
    void stream_dev() {
        std::vector<int> seq;
        for (size_t l = 0; l < m->layers.size(); ++l)
            if (dev_of[l] == cur_dev && lhy(l)) seq.push_back((int) l);
        if (!seq.empty()) stream_begin(seq);
    }
#include "q36_tp_members.inc"
};

#include "q36_tp_runtime.cuh"
#include "q36_tp_mtp.cuh"
#include "q36_tp_prompt.cuh"
#include "q36_tp_vision.cuh"
#include "q36_tp_graph.cuh"
#include "q36_mtp_chain.cuh"
#include "q36_mtp_split_head.cuh"
#include "q36_mtp_split_eh.cuh"

// ------------------------------------------------------------------------------------------------ expert placement
/// The routed experts after the engine's buffers: all in VRAM when they fit in `vram_gib` (< 0: the free VRAM less a
/// reserve), else the hybrid mode - every expert in host memory, the same number of VRAM slots per layer, a decode
/// batch's other experts on the CPU pool and a prompt chunk's streamed through two staging buffers.
/// --peer-device: fill the second card from the model's own expert blobs, before the host expert arena registers its
/// pages.  The ranked pairs come from --expert-profile (STRP v1, what --dump-expert-profile writes); without one they
/// are taken in layer order.  q36 keeps its own blob layout (every geometry is refused against the layout the CPU
/// pool registers), so this is a direct loader: one arena on the peer device, expert_blob() bytes by cudaMemcpy, and
/// a slot table per layer for the tier.  Card 0 is untouched, and with the flag off nothing here runs at all.
static bool open_peer_tier(Model& m, Engine& E, int64_t keep0, std::string& err) {
    if (E.peer_device < 1) return true;   // off: no second-device allocation, the logs unchanged
    const int64_t ne = (int64_t) m.g.n_expert, nl = (int64_t) m.layers.size();
    if (ne <= 0 || nl <= 0) { err = "--peer-device: this model has no routed experts to place"; return false; }
    // The split rule: slots on card 0 first (the lower-latency ones), then this card, then host memory.  `keep0` is
    // what card 0 keeps per layer - its hybrid slots hold experts 0..keep0-1 by index - so the ranked order here
    // starts after them: no expert is held on both cards, and the host pool gets what is left.
    const int64_t first = std::max<int64_t>(0, std::min<int64_t>(keep0, ne));
    if (first >= ne) {
        std::fprintf(stderr, "strata-q36: CUDA%d: card 0 holds every expert, nothing to place on the second card\n",
                     E.peer_device);
        return true;
    }
    strata::core::set_peer_portable(true);   // the tier's rows come back through the engine's pinned buffers
    // the pairs per layer: the profile's order first, then whatever it never counted, in index order
    std::vector<std::vector<int32_t>> want((size_t) nl);
    if (!E.expert_profile.empty()) {
        FILE* f = std::fopen(E.expert_profile.c_str(), "rb");
        if (!f) { err = "--expert-profile " + E.expert_profile + ": cannot open"; return false; }
        char magic[4] = {};
        uint32_t hdr[5] = {};
        const bool ok = std::fread(magic, 1, 4, f) == 4 && std::fread(hdr, sizeof(uint32_t), 5, f) == 5 &&
                        std::memcmp(magic, "STRP", 4) == 0 && hdr[0] == 1;
        if (!ok) { std::fclose(f); err = "--expert-profile " + E.expert_profile + ": not an STRP v1 profile"; return false; }
        size_t kept = 0;
        for (uint32_t i = 0; i < hdr[4]; ++i) {
            uint16_t e[2] = {};
            if (std::fread(e, sizeof(uint16_t), 2, f) != 2) break;
            if ((int64_t) e[0] < nl && (int64_t) e[1] < ne) { want[(size_t) e[0]].push_back((int32_t) e[1]); ++kept; }
        }
        std::fclose(f);
        std::fprintf(stderr, "strata-q36: --expert-profile %s: %zu of %u ranked pairs kept (%lld layers x %lld experts)\n",
                     E.expert_profile.c_str(), kept, hdr[4], (long long) nl, (long long) ne);
    }
    // one arena: slots * stride per layer, the same stride and the same kMmqTail the card-0 blobs carry, so a tier
    // slot has the layout the decode kernels expect
    size_t per_slot = 0, tails = 0;
    for (const Layer& L : m.layers) {
        per_slot += L.stride;
        tails += kMmqTail;
    }
    if (per_slot == 0) { err = "--peer-device: the layers' expert strides are zero"; return false; }
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
    if (cudaSetDevice(E.peer_device) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "--peer-device " + std::to_string(E.peer_device) + ": no such CUDA device";
        return false;
    }
    size_t fr = 0, tot = 0;
    const bool info_ok = cudaMemGetInfo(&fr, &tot) == cudaSuccess;
    if (!info_ok) (void) cudaGetLastError();
    const size_t reserve = (size_t) std::max(0, E.peer_reserve_mib) << 20;
    const size_t budget = fr > reserve ? fr - reserve : 0;
    int64_t S = budget > tails ? (int64_t) ((budget - tails) / per_slot) : 0;   // as many slots per layer as fit
    if (E.peer_slots > 0) S = std::min<int64_t>(S, E.peer_slots);
    S = std::min<int64_t>(S, ne - first);   // card 0's slots come first: never the same expert twice
    if (!info_ok) {
        (void) cudaGetLastError();
        CK(cudaSetDevice(prev));
        err = "--peer-device " + std::to_string(E.peer_device) + ": cudaMemGetInfo failed";
        return false;
    }
    if (S <= 0) {
        CK(cudaSetDevice(prev));
        err = "--peer-device " + std::to_string(E.peer_device) + ": no room for an expert slot (" +
              std::to_string(fr >> 20) + " MiB free, " + std::to_string(E.peer_reserve_mib) + " MiB kept)";
        return false;
    }
    size_t total = tails;
    for (const Layer& L : m.layers) total += L.stride * (size_t) S;
    uint8_t* arena = nullptr;
    if (cudaMalloc(&arena, total) != cudaSuccess) {
        const cudaError_t e2 = cudaGetLastError();
        CK(cudaSetDevice(prev));
        err = "--peer-device " + std::to_string(E.peer_device) + ": cudaMalloc of " + std::to_string(total >> 20) +
              " MiB failed: " + cudaGetErrorString(e2);
        return false;
    }
    CK(cudaMemset(arena, 0, total));
    E.peer.device = E.peer_device;
    E.peer.slots = (int) S;
    E.peer.arena = arena;
    E.peer.bytes = total;
    E.peer.off.assign((size_t) nl, 0);
    E.peer.stride.assign((size_t) nl, 0);
    E.peer.slot_of.assign((size_t) nl, {});
    E.peer.exp_in_slot.assign((size_t) nl, {});
    std::vector<uint8_t> blob;
    std::vector<char> seen;
    size_t off = 0;
    int64_t resident = 0;
    for (int64_t li = 0; li < nl; ++li) {
        const Layer& L = m.layers[(size_t) li];
        E.peer.off[(size_t) li] = off;
        E.peer.stride[(size_t) li] = L.stride;
        uint8_t* dst = arena + off;
        off += L.stride * (size_t) S + kMmqTail;
        std::vector<int>& so = E.peer.slot_of[(size_t) li];
        std::vector<int>& es = E.peer.exp_in_slot[(size_t) li];
        so.assign((size_t) ne, -1);
        es.assign((size_t) S, 0);
        std::vector<int32_t> order;   // this layer's experts, most counted first; card 0's own slots left out
        order.reserve((size_t) (ne - first));
        seen.assign((size_t) ne, 0);
        // card 0's own experts are left out: the ones in its slots (select_initial_order picks them, by the profile or the
        // pack, so not experts 0..first-1), or every one when the layer is whole on card 0
        const std::vector<int>* c0_slot = (size_t) li < E.hy.size() ? &E.hy[(size_t) li].slot_of : nullptr;
        if (L.n_slots >= ne) std::fill(seen.begin(), seen.end(), 1);
        else if (first > 0 && c0_slot && c0_slot->size() == (size_t) ne) {
            for (int64_t e = 0; e < ne; ++e) seen[(size_t) e] = (*c0_slot)[(size_t) e] >= 0 ? 1 : 0;
        } else {
            for (int64_t e = 0; e < first; ++e) seen[(size_t) e] = 1;   // experts 0..first-1 live on card 0
        }
        for (int32_t e : want[(size_t) li])
            if (e >= 0 && e < ne && !seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                order.push_back(e);
            }
        for (int64_t e = 0; e < ne; ++e)
            if (!seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                order.push_back((int32_t) e);
            }
        blob.assign(L.stride, 0);
        // expert_blob / cached_experts take a place in the layer's initial order (select_initial_order: the profile's
        // ranking), not an expert id: the inverse of that order, and the host arena's copy where card 0 has one (hpos)
        std::vector<int64_t> at((size_t) ne, -1);
        for (int64_t i = 0; i < ne; ++i) at[(size_t) initial_expert(L, (size_t) i)] = i;
        const Engine::Hy* H0 = (size_t) li < E.hy.size() && E.hy[(size_t) li].hpos.size() == (size_t) ne ? &E.hy[(size_t) li] : nullptr;
        for (int64_t s = 0; s < S && (size_t) s < order.size(); ++s) {
            const int32_t e = order[(size_t) s];
            const uint8_t* src = blob.data();
            if (H0 && H0->hpos[(size_t) e] >= 0 && L.hblobs) src = L.hblobs + (size_t) H0->hpos[(size_t) e] * L.stride;
            else if (L.cache) cached_experts(L, (size_t) at[(size_t) e], 1, blob.data());
            else expert_blob(L, at[(size_t) e], blob.data());
            CK(cudaMemcpy(dst + (size_t) s * L.stride, src, L.L.bytes, cudaMemcpyHostToDevice));
            so[(size_t) e] = (int) s;
            es[(size_t) s] = e;
            ++resident;
        }
    }
    // ---- the compute side (S3): what one layer's peer share needs - the batch's q8_1 image in card 0's own bytes,
    // native_expert_grouped's scratch, the per-layer tables (host and device) and the stream the rows come back on.
    // Still on the peer device here.  A failure disables the share: the CPU pool then keeps every entry, exactly as
    // with the flag off.
    {
        const int64_t Kp = (int64_t) m.top_k, Nh = (int64_t) m.g.n_embd, FFh = (int64_t) m.g.n_ff;
        E.peer.cap_ent = std::max<int64_t>(1, (int64_t) E.hybrid_t * Kp);   // a batch is at most hybrid_t rows
        E.peer.cap_groups = std::min<int64_t>(E.peer.cap_ent, ne);
        E.peer.xq_bytes = K::native_q8_1_bytes((int) Nh, 1);
        const size_t ent = (size_t) E.peer.cap_ent, grp = (size_t) E.peer.cap_groups;
        E.peer.off_ng = 0;                                          // int32 n_groups
        E.peer.off_gs = 16;                                         // int32 grp_start[cap_groups + 1]
        E.peer.off_ed = E.peer.off_gs + 4 * (grp + 1);              // int32 ent_dst[cap_ent]
        E.peer.off_et = E.peer.off_ed + 4 * ent;                    // int32 ent_tok[cap_ent]
        E.peer.off_gp = ((E.peer.off_et + 4 * ent + 15) / 8) * 8;   // uint64 grp_ptr[cap_groups]
        E.peer.tab_bytes = E.peer.off_gp + 8 * grp;
        E.peer.escr_bytes = K::native_expert_scratch_bytes(E.peer.cap_ent, FFh);
        bool ok = cudaMalloc(&E.peer.xq, E.peer.xq_bytes * (size_t) std::max(1, E.tmax)) == cudaSuccess;
        ok = ok && cudaMalloc(&E.peer.escr, E.peer.escr_bytes) == cudaSuccess;
        ok = ok && cudaMalloc(&E.peer.tab, E.peer.tab_bytes) == cudaSuccess;
        ok = ok && cudaHostAlloc(&E.peer.tab_h, E.peer.tab_bytes, cudaHostAllocDefault) == cudaSuccess;
        ok = ok && cudaHostAlloc(&E.peer.xq_stage, E.peer.xq_bytes * (size_t) std::max(1, E.tmax),
                                 cudaHostAllocPortable) == cudaSuccess;
        ok = ok && cudaStreamCreateWithFlags(&E.peer.comp, cudaStreamNonBlocking) == cudaSuccess;
        ok = ok && cudaEventCreateWithFlags(&E.peer.ev_done, cudaEventDisableTiming) == cudaSuccess;
        if (ok) ok = cudaMemset(E.peer.tab, 0, E.peer.tab_bytes) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            E.peer.comp = nullptr;
            std::fprintf(stderr, "strata-q36: CUDA%d: no room for the peer's expert buffers (%.2f MiB): the CPU pool "
                         "keeps every entry of a batch\n", E.peer_device,
                         (double) (E.peer.tab_bytes + E.peer.escr_bytes) / (1 << 20));
        }
    }
    CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(prev));
    E.peer.resident = resident;
    std::fprintf(stderr, "strata-q36: CUDA%d: %lld experts, %.2f GiB on the second card (%lld of %lld per layer, "
                 "%d MiB kept free there, after card 0's first %lld)\n",
                 E.peer_device, (long long) resident, (double) total / (double) (1ull << 30), (long long) S,
                 (long long) ne, E.peer_reserve_mib, (long long) first);
    return true;
}

bool place_experts(Model& m, Engine& E, double vram_gib, int threads, int hybrid_t, int slots, std::string& err) {
    // --peer-device: the second card's tier opens further down, once card 0's slots are known (the split rule puts
    // card 0 first), and before the host arena registers its pages.
    const auto t0 = Clock::now();
    const auto& g = m.g;
    const int64_t ne = g.n_expert;
    std::vector<Layer*> all;
    for (Layer& L : m.layers) all.push_back(&L);
    if (m.has_mtp) all.push_back(&m.mtp);
    size_t total = 0, per_slot = 0, max_layer = 0;
    for (Layer* L : all) {
        total += L->stride * (size_t) ne + kMmqTail;
        per_slot += L->stride;
        max_layer = std::max(max_layer, L->stride * (size_t) ne);
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t reserve = (size_t) 768 << 20;
    const size_t budget = vram_gib >= 0 ? (size_t) (vram_gib * (double) (1ull << 30))
                                        : (fr > reserve ? fr - reserve : 0);
    // every expert fits once the packed Q8_0 decode copies are given back (a file a few GiB larger than the card's
    // room, UD-Q6_K_XL on 32 GB): drop them - the decode reads the GGUF layout then, bitwise the same outputs, a little
    // slower - rather than run the hybrid mode with its CPU share and streamed prompt layers.  STRATA_Q36_KEEP_PACKED=1
    // keeps them (and the hybrid mode).
    size_t packed_bytes = 0;
    for (const auto& pk : m.packed) packed_bytes += std::get<2>(pk);
    size_t main_need = 0;   // the main layers' experts (the MTP block's can go to the CPU, see below)
    for (Layer& L : m.layers) main_need += L.stride * (size_t) ne + kMmqTail;
    const size_t slack = ((size_t) 512 << 20) + (E.kAttScoreFloats - ((size_t) 16 << 20)) * 6;   // reserve + scores
    const bool mtp_cpu_ok = m.has_mtp && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr;
    if (slots <= 0 && vram_gib < 0 && total > budget && packed_bytes > 0 &&
        (total <= budget + packed_bytes || (mtp_cpu_ok && main_need <= budget + packed_bytes + slack)) &&
        std::getenv("STRATA_Q36_KEEP_PACKED") == nullptr) {
        CK(cudaDeviceSynchronize());
        for (const auto& pk : m.packed) {
            K::native_q8_0_packed_unregister(std::get<0>(pk));
            CK(cudaFree(std::get<1>(pk)));
        }
        m.packed.clear();
        E.reset_graphs();
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "strata-q36: the packed Q8_0 decode copies (%.2f GiB) given back so that every routed "
                     "expert fits in VRAM (STRATA_Q36_KEEP_PACKED=1 keeps them and runs the hybrid mode)\n",
                     (double) packed_bytes / (1 << 30));
    }
    size_t budget2 = vram_gib >= 0 ? budget : (fr > reserve ? fr - reserve : 0);
    // the MAIN layers' experts fit, the MTP block's not all (UD-Q6_K_XL on 32 GB): the main layers all in VRAM - the
    // text is the all-in-VRAM text, the decode graph stays - and the MTP block's experts on slots + the CPU pool (its
    // drafts only).  When that needs it: the attention scores buffer at 64 MB instead of 256 MB (more, smaller
    // slices in a long prompt) and the reserve at 256 MiB instead of 768 (said in the log; --expert-vram sets the
    // budget instead).  STRATA_Q36_NO_MTP_CPU=1: the plain hybrid mode for every layer.
    size_t total_main = 0;
    for (Layer& L : m.layers) total_main += L.stride * (size_t) ne + kMmqTail;
    bool mtp_only = false;
    if (slots <= 0 && vram_gib < 0 && m.has_mtp && total > budget2 && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr) {
        const size_t att_save = (E.kAttScoreFloats - ((size_t) 16 << 20)) * 6;   // att_s (4 B) + att_p16 (2 B)
        const size_t small_reserve = (size_t) 256 << 20;
        const size_t room = fr + att_save > small_reserve ? fr + att_save - small_reserve : 0;
        if (total_main + ((size_t) 64 << 20) <= budget2) {
            mtp_only = true;
        } else if (total_main + ((size_t) 64 << 20) <= room) {
            E.shrink_att((size_t) 16 << 20);
            CK(cudaMemGetInfo(&fr, &tot));
            budget2 = fr > small_reserve ? fr - small_reserve : 0;
            mtp_only = total_main + ((size_t) 64 << 20) <= budget2;
            std::fprintf(stderr, "strata-q36: the experts nearly fit: the attention scores buffer at 64 MB and the VRAM "
                         "reserve at 256 MiB (instead of 768) so that every main layer's experts fit; a driver or "
                         "another program needing more VRAM later can make it fail - --expert-vram GiB sets the experts' "
                         "budget instead\n");
        }
    }
    if (slots <= 0 && total <= budget2 && total + ((size_t) 256 << 20) <= fr) {
        for (Layer* L : all) {
            CK(cudaMalloc(&L->blobs, L->stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L->blobs, 0, L->stride * (size_t) ne + kMmqTail));
            upload_initial_experts(*L, (size_t) ne);
            L->n_slots = (int) ne;
        }
        std::fprintf(stderr, "strata-q36: every routed expert in VRAM (%.2f GiB) in %.1f s\n", (double) total / (1 << 30),
                     ms_since(t0) / 1000.0);
        if (E.peer_device >= 1)   // card 0 first: every expert is here, so nothing is left for the second card
            std::fprintf(stderr, "strata-q36: CUDA%d: card 0 holds every expert, nothing to place on the second card\n",
                         E.peer_device);
        return true;
    }
#if !defined(STRATA_Q36_CPU_POOL)
    (void) threads;
    (void) hybrid_t;
    err = "the routed experts (" + std::to_string(total >> 20) + " MiB) do not fit in VRAM, and this build has no CPU "
          "expert pool (STRATA_NATIVE_EXPERTS=OFF)";
    return false;
#else
    namespace C = strata::kernels::cpu;
    m.hybrid = true;
    E.main_hybrid = !mtp_only;
    if (E.main_hybrid) E.use_graph = false;   // the host takes part in every layer
    E.mtp_graph = false;                      // the MTP block's layer is hybrid either way
    E.hybrid_t = std::max(1, std::min(hybrid_t, E.tmax));
    if (!E.use_mmq) E.hybrid_t = E.tmax;   // no streamed prompt path: every batch on slots + the pool
    const size_t ms = max_layer / (size_t) ne;   // the widest expert blob
    // the headroom of #6425: the slot tables, streams / events, allocator granularity and pinned-host page tables on card 0
    // (more with --peer-device's portable mappings)
    const size_t headroom = E.peer_device >= 1 ? ((size_t) 192 << 20) : ((size_t) 96 << 20);
    struct Plan {
        int S = 0;
        size_t staging = 0, need = 0;
        bool fits = false;
    };
    // the slot count and the VRAM need, with or without the staging pair of the streamed prompt path.  The split stream
    // (stream_split) stages only the slotless experts, so each slot also shrinks the pair
    auto plan_with = [&](bool stg_on) {
        Plan p;
        const bool split = stg_on && E.stream_split();
        size_t staging = stg_on ? 2 * (max_layer + kMmqTail) : 0;
        size_t slot_bytes = budget2 > staging ? budget2 - staging : 0;
        if (slot_bytes + staging + ((size_t) 256 << 20) > fr) slot_bytes = fr > staging + ((size_t) 512 << 20) ? fr - staging - ((size_t) 512 << 20) : 0;
        // --expert-slots: that many per layer (tests: the same split with and without the MTP block)
        int S = slots > 0 ? (int) std::min<int64_t>(ne, slots) : (int) std::min<size_t>((size_t) ne, slot_bytes / per_slot);
        if (split && slots <= 0 && per_slot > 2 * ms) {   // a buffer of the slotless experts: each slot also shrinks the pair
            const size_t fixed = 2 * ((size_t) ne * ms + kMmqTail);
            size_t room = budget2 > fixed ? budget2 - fixed : 0;
            if (room + fixed + ((size_t) 256 << 20) > fr) room = fr > fixed + ((size_t) 512 << 20) ? fr - fixed - ((size_t) 512 << 20) : 0;
            S = (int) std::min<size_t>((size_t) ne, room / (per_slot - 2 * ms));
        }
        if (split) staging = 2 * ((size_t) (ne - S) * ms + kMmqTail);
        if (mtp_only) {   // the main layers all, the MTP block what is left
            const size_t left = budget2 > total_main ? budget2 - total_main : 0;
            S = (int) std::min<size_t>((size_t) ne, left / m.mtp.stride);
        }
        // what the hybrid mode allocates next (the staging pair, the CPU part's outputs, the slots) against the VRAM the
        // sessions and the context left: said with the numbers instead of a cudaMalloc failure (8 slots on a 12 GB card)
        const size_t Tn = (size_t) E.tmax, Nn = (size_t) g.n_embd, Kn = (size_t) m.top_k;
        size_t need = staging + Tn * Kn * Nn * 4 + Tn * Kn * 4;
        for (Layer* L : all) {
            if (mtp_only && L != &m.mtp) need += L->stride * (size_t) ne + kMmqTail;
            else need += (S > 0 ? (size_t) S * L->stride + kMmqTail : 0);
        }
        p.S = S;
        p.staging = staging;
        p.need = need;
        p.fits = need + headroom <= fr;
        return p;
    };
    const bool stg_want = E.use_mmq && E.main_hybrid;
    const bool allow_drop = std::getenv("STRATA_Q36_KEEP_STAGING") == nullptr;   // =1: the old plan, no fallback
    Plan plan = plan_with(stg_want);
    if (!plan.fits && stg_want && allow_drop) {
        // #5533 / #5285: the staging pair does not fit the card: the plan without it - the streamed prompt path off (as for a
        // layer set with no fast prompt route), every batch of up to a chunk's rows on the resident experts and the CPU pool
        const Plan q = plan_with(false);
        if (q.fits) {
            std::fprintf(stderr, "strata-q36: the streamed prompt path's two staging buffers (%.2f GiB) do not fit the free VRAM (%.2f GiB): "
                         "prompts are read on the experts in VRAM and the CPU pool instead (slower prompts; a smaller --prefill chunk may keep staging)\n",
                         (double) plan.staging / (1 << 30), (double) fr / (1 << 30));
            plan = q;
            E.use_mmq = false;
            E.hybrid_t = E.tmax;
        }
    }
    size_t staging = plan.staging;
    const int S = plan.S;
    if (!plan.fits) {
        err = "not enough VRAM left for the hybrid experts' buffers and slots (" + std::to_string((plan.need >> 20)) +
              " MiB needed, " + std::to_string(fr >> 20) + " MiB free after the weights, the context and the sessions): use "
              "a smaller --prefill chunk, fewer slots (\"parallel\" / --batch), a shorter --max-context" +
              (slots > 0 ? ", or fewer --expert-slots" : "");
        return false;
    }
    // host memory: the experts without a VRAM slot, pinned where the driver allows it (the CPU pool, the prompt's
    // stream, the slot copies); a rebalance swaps an expert's two places
    size_t host = 0;
    for (Layer* L : all)
        if (!mtp_only || L == &m.mtp) host += L->stride * (size_t) (ne - S) + kMmqTail;
    uint8_t* arena = nullptr;
    bool pinned = cudaHostAlloc((void**) &arena, host, cudaHostAllocPortable) == cudaSuccess;
    if (!pinned) {
        (void) cudaGetLastError();
        arena = (uint8_t*) std::malloc(host);
        if (!arena) {
            err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
            return false;
        }
    }
    size_t off = 0;
    const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
    auto alloc_vram = [&](void** p, size_t bytes, const char* what) -> bool {
        const cudaError_t e = cudaMalloc(p, bytes);
        if (e == cudaSuccess) return true;
        size_t free_b = 0, total_b = 0;
        (void) cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "strata-q36: %s allocation failed: need %.1f MiB, free %.1f MiB "
                     "(ctx %d, chunk %zu, top_k %lld, n_embd %lld): %s; try a smaller --prefill chunk, "
                     "a smaller --max-context, --mtp 0, fewer --parallel slots or more free VRAM\n",
                     what, (double) bytes / 1048576.0, (double) free_b / 1048576.0, E.ctx, T,
                     (long long) m.top_k, (long long) g.n_embd, cudaGetErrorString(e));
        err = std::string("out of memory: ") + what + " needs " + std::to_string(bytes / 1048576) +
              " MiB, " + std::to_string(free_b / 1048576) + " MiB free";
        return false;
    };
    E.hy.resize(all.size());
    for (size_t li = 0; li < all.size(); ++li) {
        Layer& L = *all[li];
        if (mtp_only && &L != &m.mtp) {   // a main layer: every expert in VRAM, as in the all-in-VRAM placement
            if (!alloc_vram((void**) &L.blobs, L.stride * (size_t) ne + kMmqTail,
                            "expert slots, all in VRAM (L.blobs)")) return false;
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) ne + kMmqTail));
            upload_initial_experts(L, (size_t) ne);
            L.n_slots = (int) ne;
            continue;
        }
        select_initial_order(L, S, ne);
        L.hblobs = arena + off;
        off += L.stride * (size_t) (ne - S) + kMmqTail;
        std::memset(L.hblobs, 0, L.stride * (size_t) (ne - S) + kMmqTail);
        if (L.cache) cached_experts(L, S, ne - S, L.hblobs);
        else for (int64_t e = S; e < ne; ++e) expert_blob(L, e, L.hblobs + (size_t) (e - S) * L.stride);
        L.n_slots = S;
        if (S > 0) {
            const std::string what = "expert slots (L.blobs), layer " + std::to_string(li) + ", slots " +
                                     std::to_string(S);
            if (!alloc_vram((void**) &L.blobs, L.stride * (size_t) S + kMmqTail, what.c_str())) return false;
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) S + kMmqTail));
            upload_initial_experts(L, (size_t) S);
        }
        Engine::Hy& H = E.hy[li];
        initial_tables(L, H, (size_t) ne, S);
        if (!alloc_vram((void**) &H.slot_of_d, (size_t) ne * 4, "expert slot table (H.slot_of_d)")) return false;
        CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        H.fill_vmap(S);
        if (!alloc_vram((void**) &H.vmap_d, (size_t) ne * 4, "expert stream map (H.vmap_d)")) return false;
        CK(cudaMemcpy(H.vmap_d, H.vmap.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
        if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
            err = "the CPU and GPU expert layouts differ";
            return false;
        }
    }
    // --peer-device: card 0's slots are known now, so the second card takes the ranked experts card 0 does not hold.
    // The tier is a device-1 allocation; card 0's headroom above reserves room for portable pinned mappings.
    // STRATA_Q36_PEER_VS_C0 (a check): the tier is given card 0's OWN experts instead, so both cards compute the same
    // (layer, expert) and the rows can be compared bit for bit (see peer_share and moe_hybrid_cpu).
    const bool c0_check = std::getenv("STRATA_Q36_PEER_VS_C0") != nullptr;
    if (!open_peer_tier(m, E, mtp_only || c0_check ? 0 : (int64_t) S, err)) return false;
    // the peer's rows start when card 0 has this layer's activation image: that event lives in card 0's context
    // (an event belongs to the device that created it, and these two cards may have no peer access to wait across)
    if (E.peer.comp != nullptr)
        CK(cudaEventCreateWithFlags(&E.peer.ev_xq, cudaEventDisableTiming));
    CK(cudaHostAlloc((void**) &E.h_h, T * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.cpu_out, T * Kp * N * 4,
                     E.peer.comp != nullptr ? cudaHostAllocPortable : cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_miss, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_cnt, all.size() * (size_t) ne * 4, cudaHostAllocDefault));
    if (std::getenv("STRATA_Q36_PEER_VERIFY") != nullptr || std::getenv("STRATA_Q36_PEER_VS_C0") != nullptr)
        CK(cudaHostAlloc((void**) &E.cpu_chk, T * Kp * N * 4, cudaHostAllocDefault));   // rows to compare bit for bit
    {   // the rebalance's bounce buffer: up to 64 blobs of the widest layer
        size_t wide = 0;
        for (Layer* L : all) wide = std::max(wide, L->stride);
        E.bounce_bytes = wide * 64;
        CK(cudaHostAlloc((void**) &E.bounce, E.bounce_bytes, cudaHostAllocPortable));
    }
    if (!alloc_vram((void**) &E.ecpu, T * Kp * N * 4, "expert scratch (E.ecpu)")) return false;
    if (!alloc_vram((void**) &E.d_miss, T * Kp * 4, "expert misses (E.d_miss)")) return false;
    E.acts = (uint8_t*) std::malloc(T * C::kNativeActBytes + 64);
    CK(cudaEventCreateWithFlags(&E.ev_route, cudaEventDisableTiming));
    if (staging) {
        bool stage_ok = true;
        for (int b = 0; b < 2; ++b) {
            const cudaError_t se = cudaMalloc((void**) &E.stage[b], staging / 2);
            if (se != cudaSuccess) {
                (void) cudaGetLastError();
                size_t free_b = 0, total_b = 0;
                (void) cudaMemGetInfo(&free_b, &total_b);
                if (allow_drop) {   // the plan said it fits, the allocator did not: the non-streamed hybrid prompt path
                    for (int j = 0; j < b; ++j) {
                        if (E.stage[j]) { (void) cudaFree(E.stage[j]); E.stage[j] = nullptr; }
                    }
                    std::fprintf(stderr, "strata-q36: prompt staging (E.stage[%d]) did not fit remaining VRAM "
                                 "(need %.1f MiB, free %.1f MiB): falling back to non-streamed hybrid prompt path "
                                 "(try a smaller --prefill chunk to keep streamed prompts)\n",
                                 b, (double) (staging / 2) / 1048576.0, (double) free_b / 1048576.0);
                    E.use_mmq = false;
                    E.hybrid_t = E.tmax;
                    staging = 0;
                    stage_ok = false;
                    break;
                }
                const char* what = b == 0 ? "prompt staging (E.stage[0])" : "prompt staging (E.stage[1])";
                std::fprintf(stderr, "strata-q36: %s allocation failed: need %.1f MiB, free %.1f MiB "
                             "(ctx %d, chunk %zu, top_k %lld, n_embd %lld): %s; try a smaller --prefill chunk, "
                             "a smaller --max-context, --mtp 0, fewer --parallel slots or more free VRAM\n",
                             what, (double) (staging / 2) / 1048576.0, (double) free_b / 1048576.0, E.ctx, T,
                             (long long) m.top_k, (long long) g.n_embd, cudaGetErrorString(se));
                err = std::string("out of memory: ") + what + " needs " + std::to_string((staging / 2) / 1048576) +
                      " MiB, " + std::to_string(free_b / 1048576) + " MiB free";
                return false;
            }
        }
        if (stage_ok) {
            CK(cudaStreamCreateWithFlags(&E.cst, cudaStreamNonBlocking));
            for (int b = 0; b < 2; ++b) {
                CK(cudaMemset(E.stage[b], 0, staging / 2));
                CK(cudaEventCreateWithFlags(&E.ev_copy[b], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&E.ev_used[b], cudaEventDisableTiming));
                CK(cudaEventRecord(E.ev_used[b], E.st));
            }
        }
    }
    E.pool = std::make_unique<C::ExpertPool>(threads);
    CK(cudaDeviceSynchronize());
    if (mtp_only)
        std::fprintf(stderr, "strata-q36: every main layer's routed experts in VRAM (%.2f GiB); the MTP block's: %d of "
                     "%lld in VRAM, the rest on the CPU pool (its drafts only)\n", (double) total_main / (1 << 30), S,
                     (long long) ne);
    else
    std::fprintf(stderr, "strata-q36: hybrid experts: %d of %lld per layer in VRAM (%.2f GiB), the other %.2f GiB in %s host "
                 "memory, the rest of a batch of <= %d rows on %d CPU threads, bigger prompt chunks streamed (%.2f GiB "
                 "staging); %.1f s\n", S, (long long) ne, (double) S * per_slot / (1 << 30), (double) host / (1 << 30),
                 pinned ? "pinned" : "pageable", E.hybrid_t, E.pool->workers() + (E.pool->host_works() ? 1 : 0),
                 (double) staging / (1 << 30), ms_since(t0) / 1000.0);
    if (E.peer_device >= 1 && E.peer.device >= 0) {   // the split the flags chose: card 0, then the second card, then host
        const int64_t c0 = mtp_only ? ne : (int64_t) S;
        std::fprintf(stderr, "strata-q36: expert split: %lld of %lld slots per layer on card 0%s, %d on card %d "
                     "(%lld pairs, %.2f GiB, %d MiB kept free there), %lld on the CPU pool\n",
                     (long long) c0, (long long) ne, mtp_only ? " (the main layers whole)" : "", E.peer.slots,
                     E.peer.device, (long long) E.peer.resident, (double) E.peer.bytes / (double) (1ull << 30),
                     E.peer_reserve_mib, (long long) std::max<int64_t>(0, ne - c0 - (int64_t) E.peer.slots));
        // S7: the split in GiB per card, and whether the two cards can reach each other.  Without P2P the activation
        // image and the rows cross PCIe through the host, which is what the counters measure.
        {
            int p2p_01 = 0, p2p_10 = 0;
            (void) cudaDeviceCanAccessPeer(&p2p_01, 0, E.peer.device);
            (void) cudaDeviceCanAccessPeer(&p2p_10, E.peer.device, 0);
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata-q36: tier: card 0 %lld experts per layer resident (%.2f GiB), card %d %d per "
                         "layer (%.2f GiB, %lld pairs); P2P %s (0->%d %d, %d->0 %d)%s\n",
                         (long long) c0, (double) c0 * per_slot / (double) (1ull << 30), E.peer.device, E.peer.slots,
                         (double) E.peer.bytes / (double) (1ull << 30), (long long) E.peer.resident,
                         (p2p_01 && p2p_10) ? "yes" : "no", E.peer.device, p2p_01, E.peer.device, p2p_10,
                         (p2p_01 && p2p_10) ? "" : ", the image and the rows go through the host");
        }
        if (E.peer.comp != nullptr)
            std::fprintf(stderr, "strata-q36: CUDA%d: the batch's peer share is live (%lld entries per layer at most, "
                         "%.2f MiB of tables, scratch and activations)\n", E.peer.device, (long long) E.peer.cap_ent,
                         (double) (E.peer.tab_bytes + E.peer.escr_bytes + E.peer.xq_bytes * (size_t) E.tmax) /
                             (1 << 20));
    }
    return true;
#endif
}

/// The layer split's placement: each device takes every expert of its layers when they fit beside its buffers (with
/// the reserve), else the hybrid mode on that device - as many slots per layer of it as fit, its own staging pair for
/// streamed prompt chunks - with the CPU pool and the host memory (the slotless experts only) shared by all.
bool place_experts_split(Model& m, Engine& E, int threads, int hybrid_t, std::string& err) {
    const auto t0 = Clock::now();
    const auto& g = m.g;
    const int64_t ne = g.n_expert;
    std::vector<Layer*> all;
    for (Layer& L : m.layers) all.push_back(&L);
    if (m.has_mtp) all.push_back(&m.mtp);
    const int nd = E.n_dev;
    if (const char* v = std::getenv("STRATA_Q36_STAGE1"); v && v[0] == '1') E.n_stage = 1;
    // STRATA_Q36_DROP_PACKED=1: the packed Q8_0 decode copies given back before the slots are counted (more experts in
    // VRAM, the dense decode on the GGUF layout: bitwise the same outputs)
    if (const char* v = std::getenv("STRATA_Q36_DROP_PACKED"); v && v[0] == '1' && !m.packed.empty()) {
        size_t freed = 0;
        for (int d = 0; d < nd; ++d) {
            E.use_dev(d);
            CK(cudaDeviceSynchronize());
        }
        for (size_t i = 0; i < m.packed.size(); ++i) {
            const auto& pk = m.packed[i];
            E.use_dev(m.packed_dev[i]);
            K::native_q8_0_packed_unregister(std::get<0>(pk));
            CK(cudaFree(std::get<1>(pk)));
            freed += std::get<2>(pk);
        }
        m.packed.clear();
        E.use_dev(E.home);
        std::fprintf(stderr, "strata-q36: the packed Q8_0 decode copies given back (%.2f GiB) for expert slots\n",
                     (double) freed / (1 << 30));
    }
    std::vector<int> S_dev((size_t) nd, (int) ne);
    std::vector<size_t> staging((size_t) nd, 0), per_slot((size_t) nd, 0), need((size_t) nd, 0), max_layer((size_t) nd, 0);
    // the MTP block runs once per draft (3 single-row passes a speculative step): when its device is hybrid it keeps
    // every expert in VRAM, taken from that device's budget before the main layers' slots (STRATA_Q36_MTP_HYBRID=1: as a
    // main layer)
    const bool mtp_whole = m.has_mtp && std::getenv("STRATA_Q36_MTP_HYBRID") == nullptr;
    const size_t mtp_bytes = m.has_mtp ? m.mtp.stride * (size_t) ne + kMmqTail : 0;
    for (size_t li = 0; li < all.size(); ++li) {
        const int d = E.dev_of[li];
        need[(size_t) d] += all[li]->stride * (size_t) ne + kMmqTail;
        max_layer[(size_t) d] = std::max(max_layer[(size_t) d], all[li]->stride * (size_t) ne);
        if (!(mtp_whole && all[li] == &m.mtp)) per_slot[(size_t) d] += all[li]->stride;
    }
    auto slots_of = [&](size_t li) {   // a layer's VRAM slots
        return mtp_whole && all[li] == &m.mtp ? (int) ne : S_dev[(size_t) E.dev_of[li]];
    };
    const size_t reserve = (size_t) 768 << 20;
    bool any_hy = false, main_hy = false;
    for (int d = 0; d < nd; ++d) {
        E.use_dev(d);
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        const size_t budget = fr > reserve ? fr - reserve : 0;
        if (need[(size_t) d] <= budget) continue;
        any_hy = true;
        staging[(size_t) d] = E.dev_mmq[(size_t) d] ? (size_t) E.n_stage * (max_layer[(size_t) d] + kMmqTail) : 0;
        const size_t Tn = (size_t) E.tmax, Nn = (size_t) g.n_embd, Kn = (size_t) m.top_k;
        const size_t bufs = staging[(size_t) d] + Tn * Kn * Nn * 4 + Tn * Kn * 4 + (mtp_whole && d == E.home ? mtp_bytes : 0);
        const size_t slot_bytes = budget > bufs ? budget - bufs : 0;
        S_dev[(size_t) d] = (int) std::min<size_t>((size_t) ne, slot_bytes / std::max<size_t>(1, per_slot[(size_t) d]));
        const size_t ms = max_layer[(size_t) d] / (size_t) ne, ns = (size_t) E.n_stage;
        if (staging[(size_t) d] && E.stream_split() && per_slot[(size_t) d] > ns * ms) {
            // the buffers hold only the slotless experts: each slot also shrinks them
            const size_t fixed = bufs - staging[(size_t) d] + ns * ((size_t) ne * ms + kMmqTail);
            const size_t room = budget > fixed ? budget - fixed : 0;
            S_dev[(size_t) d] = (int) std::min<size_t>((size_t) ne, room / (per_slot[(size_t) d] - ns * ms));
            staging[(size_t) d] = ns * ((size_t) (ne - S_dev[(size_t) d]) * ms + kMmqTail);
        }
        // STRATA_Q36_SLOTS_DEV=a,b,...: at most that many slots on device d (tests: the same slots on two builds)
        if (const char* v = std::getenv("STRATA_Q36_SLOTS_DEV")) {
            const char* q = v;
            for (int k = 0; k < d && q; ++k) q = std::strchr(q, ',') ? std::strchr(q, ',') + 1 : nullptr;
            const int cap = q ? std::atoi(q) : 0;
            if (cap > 0 && cap < S_dev[(size_t) d]) {
                S_dev[(size_t) d] = cap;
                if (staging[(size_t) d] && E.stream_split() && per_slot[(size_t) d] > ns * ms)
                    staging[(size_t) d] = ns * ((size_t) (ne - cap) * ms + kMmqTail);
            }
        }
        for (size_t li = 0; li < m.layers.size(); ++li)
            if (E.dev_of[li] == d) main_hy = true;
    }
#if !defined(STRATA_Q36_CPU_POOL)
    (void) threads;
    (void) hybrid_t;
    if (any_hy) {
        err = "the routed experts do not fit in the cards' VRAM, and this build has no CPU expert pool "
              "(STRATA_NATIVE_EXPERTS=OFF)";
        return false;
    }
#else
    namespace C = strata::kernels::cpu;
    m.hybrid = any_hy;
    E.main_hybrid = main_hy;
    E.use_graph = false;   // a graph cannot span the devices
    E.mtp_graph = false;
    E.hybrid_t = std::max(1, std::min(hybrid_t, E.tmax));
    if (!E.use_mmq) E.hybrid_t = E.tmax;
    if (!E.main_hybrid)
        for (int d = 0; d < nd; ++d) staging[(size_t) d] = 0;   // only the MTP block is hybrid: no streamed prompt
    size_t host = 0;
    for (size_t li = 0; li < all.size(); ++li) {
        const int S = slots_of(li);
        if (S < ne) host += all[li]->stride * (size_t) (ne - S) + kMmqTail;
    }
    uint8_t* arena = nullptr;
    bool pinned = true;
    if (host > 0) {
        pinned = cudaHostAlloc((void**) &arena, host, cudaHostAllocPortable) == cudaSuccess;
        if (!pinned) {
            (void) cudaGetLastError();
            arena = (uint8_t*) std::malloc(host);
            if (!arena) {
                err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
                return false;
            }
        }
    }
    size_t off = 0;
    E.hy.resize(all.size());
    // the blobs assembled from the mapped file by several threads (the page faults of a cold file in parallel); a
    // layer's slots through one pinned staging copy
    const int nthr = std::max(1, std::min(16, (int) std::thread::hardware_concurrency()));
    auto assemble = [&](const Layer& L, int64_t e0, int64_t e1, uint8_t* dst) {
        if (L.cache) { cached_experts(L, e0, e1 - e0, dst); return; }
        std::vector<std::thread> th;
        for (int t = 0; t < nthr; ++t)
            th.emplace_back([&, t] {
                for (int64_t e = e0 + t; e < e1; e += nthr) expert_blob(L, e, dst + (size_t) (e - e0) * L.stride);
            });
        for (auto& x : th) x.join();
    };
    size_t stg_bytes = 0;
    for (size_t li = 0; li < all.size(); ++li) stg_bytes = std::max(stg_bytes, all[li]->stride * (size_t) slots_of(li));
    uint8_t* stg = nullptr;
    if (stg_bytes) CK(cudaHostAlloc((void**) &stg, stg_bytes, cudaHostAllocPortable));
    for (int d = 0; d < nd; ++d) {
        E.use_dev(d);
        for (size_t li = 0; li < all.size(); ++li) {
            if (E.dev_of[li] != d) continue;
            const int S = slots_of(li);
            Layer& L = *all[li];
            Engine::Hy& H = E.hy[li];
            L.n_slots = S;
            select_initial_order(L, S, ne);
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) S + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) S + kMmqTail));
            if (S > 0) {
                std::memset(stg, 0, L.stride * (size_t) S);
                assemble(L, 0, S, stg);
                CK(cudaMemcpy(L.blobs, stg, L.stride * (size_t) S, cudaMemcpyHostToDevice));
            }
            initial_tables(L, H, (size_t) ne, S);
            if (S < ne) {
                L.hblobs = arena + off;
                off += L.stride * (size_t) (ne - S) + kMmqTail;
                std::memset(L.hblobs, 0, L.stride * (size_t) (ne - S) + kMmqTail);
                assemble(L, S, ne, L.hblobs);
                if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
                if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
                    err = "the CPU and GPU expert layouts differ";
                    return false;
                }
            }
            CK(cudaMalloc(&H.slot_of_d, (size_t) ne * 4));
            CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
            H.fill_vmap(S);
            CK(cudaMalloc(&H.vmap_d, (size_t) ne * 4));
            CK(cudaMemcpy(H.vmap_d, H.vmap.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        }
        if (S_dev[(size_t) d] < ne) {   // this device's hybrid buffers
            const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
            CK(cudaMalloc(&E.ecpu, T * Kp * N * 4));
            CK(cudaMalloc(&E.d_miss, T * Kp * 4));
            CK(cudaEventCreateWithFlags(&E.ev_route, cudaEventDisableTiming));
        }
        if (staging[(size_t) d]) {
            CK(cudaStreamCreateWithFlags(&E.cst, cudaStreamNonBlocking));
            for (int b = 0; b < E.n_stage; ++b) {
                CK(cudaMalloc(&E.stage[b], staging[(size_t) d] / (size_t) E.n_stage));
                CK(cudaMemset(E.stage[b], 0, staging[(size_t) d] / (size_t) E.n_stage));
                CK(cudaEventCreateWithFlags(&E.ev_copy[b], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&E.ev_used[b], cudaEventDisableTiming));
                CK(cudaEventRecord(E.ev_used[b], E.st));
            }
        }
        CK(cudaDeviceSynchronize());
    }
    E.use_dev(E.home);
    if (stg) CK(cudaFreeHost(stg));
    if (any_hy) {
        const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
        CK(cudaHostAlloc((void**) &E.h_h, T * N * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &E.cpu_out, T * Kp * N * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &E.h_miss, T * Kp * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &E.h_cnt, all.size() * (size_t) ne * 4, cudaHostAllocPortable));
        E.acts = (uint8_t*) std::malloc(T * C::kNativeActBytes + 64);
        size_t wide = 0;
        for (Layer* L : all) wide = std::max(wide, L->stride);
        E.bounce_bytes = wide * 64;
        CK(cudaHostAlloc((void**) &E.bounce, E.bounce_bytes, cudaHostAllocPortable));
        E.pool = std::make_unique<C::ExpertPool>(threads);
    }
    for (int d = 0; d < nd; ++d) {
        size_t n_l = 0;
        for (size_t li = 0; li < all.size(); ++li) n_l += E.dev_of[li] == d;
        std::fprintf(stderr, "strata-q36: device %d: %zu layers, %s %d of %lld experts per layer in VRAM (%.2f GiB)\n", d, n_l,
                     S_dev[(size_t) d] >= ne ? "all" : "hybrid:", S_dev[(size_t) d], (long long) ne,
                     (double) S_dev[(size_t) d] * per_slot[(size_t) d] / (1 << 30));
    }
    if (any_hy)
        std::fprintf(stderr, "strata-q36: the slotless experts: %.2f GiB in %s host memory, the rest of a batch of <= %d rows "
                     "on %d CPU threads; %.1f s\n", (double) host / (1 << 30), pinned ? "pinned" : "pageable", E.hybrid_t,
                     E.pool->workers() + (E.pool->host_works() ? 1 : 0), ms_since(t0) / 1000.0);
    else
        std::fprintf(stderr, "strata-q36: every routed expert in VRAM on %d devices; %.1f s\n", nd, ms_since(t0) / 1000.0);
#endif
    return true;
}

/// The layer split's plan: the device of each layer (the MTP block's last), or empty for one device.  `spec`: "0" one
/// device; "auto" one device when the whole model fits the first one's free VRAM, else every visible device, each a
/// share of the layers in proportion to its free VRAM after its fixed part (its buffers, the token table, on the last
/// one the head and the MTP block); "K" or "K1,K2,..": the first layer of each later device.
std::vector<int> plan_split(const std::string& path, const std::string& spec, int ctx, int batch, KvType cache_type,
                            int kv_resident, std::string& err) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess) { (void) cudaGetLastError(); nd = 1; }
    if (spec == "0" || nd < 2) return {};
    const strata::GgufModel gm = strata::GgufModel::open(path);
    strata::core::ModelGeometry g;
    int64_t top_k = 0;
    if (!strata::core::geometry_from_gguf(gm.meta(), g, top_k, err)) return {};
    const int64_t nl = g.n_layers;
    std::vector<double> lb((size_t) nl + 1, 0.0);   // bytes per layer (the MTP block at nl)
    double embd = 0, head = 0;
    for (size_t i = 0; i < gm.size(); ++i)
        for (const auto& t : gm.shard(i).tensors()) {
            double b = (double) strata::tensor_payload_bytes(t);
            if (t.name.rfind("blk.", 0) == 0) {
                const int64_t l = std::atoll(t.name.c_str() + 4);
                if (t.type == 8 && t.name.find("_exps") == std::string::npos) b *= 2;   // the packed Q8_0 decode copy
                if (l >= 0 && l <= nl) lb[(size_t) l] += b;
            } else if (t.name == "token_embd.weight") embd = b;
            else head += b;
        }
    double total = embd + head;
    for (double b : lb) total += b;
    std::vector<double> fr((size_t) nd, 0.0);
    for (int d = 0; d < nd; ++d) {
        size_t f = 0, t_ = 0;
        CK(cudaSetDevice(d));
        CK(cudaMemGetInfo(&f, &t_));
        fr[(size_t) d] = (double) f;
    }
    CK(cudaSetDevice(0));
    const double GiB = (double) (1ull << 30);
    int n_attn = 0;
    for (int64_t l = 0; l < nl; ++l) n_attn += strata::core::is_qsa_layer(g, l) ? 1 : 0;
    const double kv_cells = kv_resident > 0 && kv_resident < ctx ? kv_resident : ctx;   // --kv-resident: VRAM holds a ring
    const double kv_layer = (double) g.n_head_kv * kv_row_bytes(cache_type, (int) g.head_dim) * 2 * kv_cells * std::max(1, batch);
    std::vector<int> first;   // the first layer of each device
    first.push_back(0);
    if (spec == "auto") {
        if (total + 3.0 * GiB + kv_layer * (n_attn + 1) <= fr[0]) return {};   // it fits one card
        std::vector<double> avail((size_t) nd);
        double sum = 0;
        for (int d = 0; d < nd; ++d) {
            double fixed = 2.5 * GiB + embd + kv_layer * (double) n_attn / nd;
            if (d == nd - 1) fixed += head + lb[(size_t) nl] + kv_layer;
            avail[(size_t) d] = std::max(1.0 * GiB, fr[(size_t) d] - fixed);
            sum += avail[(size_t) d];
        }
        double W = 0;
        for (int64_t l = 0; l < nl; ++l) W += lb[(size_t) l];
        double acc = 0, bound = 0;
        int d = 0;
        bound = W * avail[0] / sum;
        for (int64_t l = 0; l < nl; ++l) {
            if (d < nd - 1 && acc + lb[(size_t) l] / 2 > bound && l > first.back() && nl - l >= nd - 1 - d) {
                first.push_back((int) l);
                ++d;
                bound += W * avail[(size_t) d] / sum;
            }
            acc += lb[(size_t) l];
        }
    } else {
        for (size_t a = 0; a < spec.size();) {
            size_t b = spec.find(',', a);
            if (b == std::string::npos) b = spec.size();
            const int k = std::atoi(spec.substr(a, b - a).c_str());
            if (k <= first.back() || k >= nl) {
                err = "--layer-split " + spec + ": each first layer must be above the one before and below " + std::to_string(nl);
                return {};
            }
            first.push_back(k);
            a = b + 1;
        }
        if ((int) first.size() > nd) {
            err = "--layer-split " + spec + " needs " + std::to_string(first.size()) + " devices, " + std::to_string(nd) +
                  " are visible";
            return {};
        }
    }
    if (first.size() < 2) return {};
    std::vector<int> dev_of((size_t) nl + 1, 0);
    for (int64_t l = 0; l < nl; ++l)
        for (size_t d = 0; d < first.size(); ++d)
            if (l >= first[d]) dev_of[(size_t) l] = (int) d;
    dev_of[(size_t) nl] = (int) first.size() - 1;
    std::string say;
    for (size_t d = 0; d < first.size(); ++d) {
        const int a = first[d], b = d + 1 < first.size() ? first[d + 1] - 1 : (int) nl - 1;
        say += (d ? "; " : "") + std::string("layers ") + std::to_string(a) + "-" + std::to_string(b) + " on device " +
               std::to_string(d) + (d + 1 == first.size() ? " with the MTP block and the head" : "");
    }
    std::fprintf(stderr, "strata-q36: layer split (%s): %s\n", spec.c_str(), say.c_str());
    return dev_of;
}

// ------------------------------------------------------------------------------------------------ sampling
using strata::qwen35::Sampling;

int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    strata::qwen35::apply_penalties(lg, s, hist);
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

/// The sampler's final distribution (sample()'s steps: the penalties over hist, top-k, temperature, min-p, top-p) as
/// token ids and probabilities summing to 1; a greedy sampler's is its argmax alone.
void sample_dist(float* lg, size_t n_lg, const Sampling& s, const std::vector<int32_t>& hist, std::vector<int>& ids,
                 std::vector<double>& pr) {
    if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size() ? 0 : hist.size() - (size_t) s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& [id, c] : cnt) {
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
    ids.clear();
    pr.clear();
    if (s.temperature <= 0.f) {
        ids.push_back((int) (std::max_element(lg, lg + n_lg) - lg));
        pr.push_back(1.0);
        return;
    }
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) n_lg));
    // the top kk (the same order as sample()'s partial_sort: value, then the lower id first on a tie)
    auto better = [&](int a, int b) { return lg[(size_t) a] > lg[(size_t) b] || (lg[(size_t) a] == lg[(size_t) b] && a < b); };
    std::vector<int> idx;
    idx.reserve((size_t) kk + 1);
    for (int i = 0; i < (int) n_lg; ++i) {
        if ((int) idx.size() == kk && !better(i, idx.front())) continue;
        idx.push_back(i);
        std::push_heap(idx.begin(), idx.end(), better);
        if ((int) idx.size() > kk) {
            std::pop_heap(idx.begin(), idx.end(), better);
            idx.pop_back();
        }
    }
    std::sort(idx.begin(), idx.end(), better);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    for (size_t i = 0; i < keep; ++i) {
        ids.push_back(idx[i]);
        pr.push_back(p[i] / tot);
    }
}

/// The coupled target sample: argmax over the sampler's kept tokens of log p + G (exact: Gumbel-max).
int gumbel_pick(const std::vector<int>& ids, const std::vector<double>& pr, uint64_t seed, int64_t pos) {
    int best = ids.empty() ? 0 : ids[0];
    double bv = -1e300;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (pr[i] <= 0) continue;
        const double v = std::log(pr[i]) - std::log(-std::log((double) q36_unif(seed, pos, ids[i])));
        if (v > bv) { bv = v; best = ids[i]; }
    }
    return best;
}

/// Speculative sampling against a deterministic draft (the MTP block's greedy pick d): d is kept with probability
/// p(d); else the token is drawn from p without d (renormalized).  The kept text is a draw from p exactly.
/// Returns -1 when d is kept, else the token drawn instead.
int spec_accept(const std::vector<int>& ids, const std::vector<double>& pr, int d, std::mt19937_64& rng) {
    double pd = 0;
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == d) pd = pr[i];
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (pd > 0 && u01(rng) < pd) return -1;
    const double rest = 1.0 - pd;
    std::uniform_real_distribution<double> ur(0.0, rest > 0 ? rest : 1.0);
    double r = ur(rng);
    int last = ids.empty() ? d : ids.back();
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == d) continue;
        last = ids[i];
        if ((r -= pr[i]) <= 0) return ids[i];
    }
    return last;
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

bool is_eos(int t) { return t == 248044 || t == 248046; }

// ------------------------------------------------------------------------------------------------ pictures
constexpr int32_t kImagePad = 248056;   // <|image_pad|>

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

/// A request's pictures: the encoder's rows in prompt order, each picture's cell run, and the positions.
struct ImgReq {
    std::vector<float> rows;
    std::vector<ImgKey> imgs;
    std::vector<int32_t> cell_row;   // per prompt cell: its row in `rows`, or -1 (text)
    std::vector<int32_t> mrope;      // [cell][3] t, h, w of every prompt cell (llama.cpp's mtmd positions)
    int32_t delta = 0;               // the text after the prompt: rotary position = cell + delta
};

/// Reads a strata-vision file (one or more records: int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats, in prompt
/// order) and lays the pictures over the prompt's <|image_pad|> runs.  Positions as mtmd's: text counts up by one; a
/// picture's cells take (t, h, w) = (p, p + row, p + column) and the text after it continues at p + max(nx, ny).  "" or
/// the error.  `keys`: the server's key for each picture (img_keys=), else the embeddings' hash.
std::string build_images(const std::string& path, const std::vector<int32_t>& ids, int64_t n_embd,
                         const std::vector<uint64_t>& keys, ImgReq& r) {
    struct Img { int64_t n, nx, ny; size_t off; };
    std::vector<Img> imgs;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    std::string ve;
    while (ve.empty()) {
        int32_t hdr[5];
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 || (int64_t) hdr[2] * hdr[3] != hdr[1] ||
            hdr[4] != (int32_t) n_embd) {
            ve = "bad embeddings file (expected strata-vision records of width " + std::to_string((long long) n_embd) + ")";
            break;
        }
        const size_t off = r.rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
        r.rows.resize(off + cnt);
        if (std::fread(r.rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
        imgs.push_back({hdr[1], hdr[2], hdr[3], off});
    }
    std::fclose(f);
    if (!ve.empty()) return ve;
    const int64_t n = (int64_t) ids.size();
    r.cell_row.assign((size_t) n, -1);
    r.mrope.assign((size_t) n * 3, 0);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        r.mrope[(size_t) c * 3] = (int32_t) t;
        r.mrope[(size_t) c * 3 + 1] = (int32_t) h;
        r.mrope[(size_t) c * 3 + 2] = (int32_t) w;
    };
    int64_t p = 0, i = 0;
    size_t k = 0;
    while (i < n) {
        if (ids[(size_t) i] != kImagePad) { put(i, p, p, p); ++p; ++i; continue; }
        if (k >= imgs.size()) return "the prompt has more images than the embeddings file";
        const Img& im = imgs[k++];
        uint64_t h;
        {   // what the conversation cache compares: a picture is its grid and its key (or its embeddings)
            const int64_t grid[3] = {im.n, im.nx, im.ny};
            h = fnv1a(grid, sizeof grid);
            if (keys.size() == imgs.size()) h = fnv1a(&keys[k - 1], sizeof(uint64_t), h);
            else h = fnv1a(r.rows.data() + im.off, (size_t) im.n * (size_t) n_embd * sizeof(float), h);
        }
        r.imgs.push_back({i, im.n, h});
        for (int64_t j = 0; j < im.n; ++j)
            if (i + j >= n || ids[(size_t) (i + j)] != kImagePad)
                return "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                       " rows but fewer <|image_pad|> tokens";
        for (int64_t j = 0; j < im.n; ++j) {
            const int64_t y = j / im.nx, x = j % im.nx;
            put(i + j, p, p + y, p + x);
            r.cell_row[(size_t) (i + j)] = (int32_t) ((im.off / (size_t) n_embd) + (size_t) j);
        }
        i += im.n;
        p += std::max(im.nx, im.ny);
    }
    if (k != imgs.size()) return "the embeddings file has more images than the prompt";
    if (n > 0 && ids[(size_t) (n - 1)] == kImagePad) return "the prompt cannot end in an image";
    r.delta = (int32_t) (p - n);
    return "";
}

// ------------------------------------------------------------------------------------------------ serve
/// A batch slot: a session decoding (its next token is `x`, not yet in the state).
struct Slot {
    bool active = false, stop = false;
    int32_t x = 0;
    int64_t produced = 0, max_new = 0;
    Sampling smp;
    std::mt19937_64 rng;
    std::vector<int32_t> hist;
    Clock::time_point t0;
    int32_t draft = 0;            // --batch-mtp: the MTP block's proposal for the token after `x`
    bool draft_ready = false;
    long long offered = 0, accepted = 0;
};

/// The engine protocol (serve/server.py).  One request at a time on the control lines: GEN / GENI (alone: speculative
/// steps with the MTP block), or with --batch N BGEN / BGENI <slot> (the request's prompt is read into that slot's
/// session - the decode windows of the other slots go on between its chunks - then its tokens come as BT lines, one
/// window for every slot decoding, until BDONE).  BSTOP <slot> ends a slot at its next window; STOP the request on the
/// control lines.
struct Serve {
    Engine& E;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    std::vector<Slot> slots;
    int n_active = 0;
    std::vector<float> lg, lgw;            // (lgw: a verify window's rows, speculative sampling)
    std::vector<int> sids;
    std::vector<double> sprs;
    std::vector<int32_t> lkd;   // lookup drafts
    /// The continuation of the text's last n tokens (n = 4, then 3) at their latest earlier occurrence, up to 7 tokens
    /// (STRATA_Q36_LOOKUP=0: none).
    static void lookup_drafts(const std::vector<int32_t>& h, std::vector<int32_t>& out, bool bigrams = false) {
        out.clear();
        static const bool off = [] { const char* v = std::getenv("STRATA_Q36_LOOKUP"); return v && v[0] == '0'; }();
        if (off) return;
        const int e = (int) h.size();
        for (int n = 4; n >= (bigrams ? 2 : 3); --n) {
            if (e < n + 1) continue;
            for (int j = e - n - 1; j >= 0; --j) {
                bool ok = true;
                for (int k = 0; k < n && ok; ++k) ok = h[(size_t) (j + k)] == h[(size_t) (e - n + k)];
                if (!ok) continue;
                for (int k = j + n; k < e && (int) out.size() < 7; ++k) out.push_back(h[(size_t) k]);
                if (!out.empty()) return;
            }
        }
    }
    // decode windows of the other slots between two chunks of a prompt read: STRATA_Q36_READ_WINDOWS (default 1; a chunk
    // takes ~0.15 s at 512 tokens, a window ~0.012 s: more windows give the decoding slots more of the time a read takes)
    int read_windows = 1;

    explicit Serve(Engine& e) : E(e), slots((size_t) e.n_sess) {
        if (const char* v = std::getenv("STRATA_Q36_READ_WINDOWS")) read_windows = std::max(0, std::min(64, std::atoi(v)));
    }

    /// BSTOP / BYIELD lines among the queued ones: applied now (a window is a moment away at most).
    void poll_control() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lines.begin(); it != lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(it->c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
                it = lines.erase(it);
            } else if (it->rfind("BYIELD", 0) == 0) {   // (a read here does not give way: the server then goes on)
                it = lines.erase(it);
            } else {
                ++it;
            }
        }
    }

    /// One decode window with MTP proposals (--batch-mtp): every active slot's next token, and for up to kVerify - S of the
    /// slots (the greedy ones, in turn) also the proposal its MTP block made: the window verifies both at once.  A slot whose
    /// proposal the main model confirms moves two tokens in the window.  The proposals for the next window come right after
    /// it, from the hidden states the window just produced (the first one of a slot from the state its prompt left).
    int mtp_turn = 0;
    void window_mtp() {
        poll_control();
        const int N = (int) E.m->g.n_embd;
        std::vector<int> act;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) act.push_back(b);
        const int S = (int) act.size();
        if (S == 0) return;
        // who verifies a proposal this window: the greedy slots in turn, as many as fit beside one row per slot
        // (STRATA_Q36_MTP_SAMPLED=1: sampled slots can also verify proposals)
        const int room = Engine::kVerify - S;
        std::vector<char> cand((size_t) S, 0);
        int nc = 0;
        static const bool mtp_sampled = std::getenv("STRATA_Q36_MTP_SAMPLED") != nullptr && std::string(std::getenv("STRATA_Q36_MTP_SAMPLED")) != "0";
        for (int k = 0; k < S && nc < room; ++k) {
            const int i = (mtp_turn + k) % S;
            if (!slots[(size_t) act[(size_t) i]].smp.needs_logits() || mtp_sampled) { cand[(size_t) i] = 1; ++nc; }
        }
        ++mtp_turn;
        // a candidate without a proposal gets its first one from the state its last row left
        std::vector<Engine::MtpRow> first;
        std::vector<int> first_of;
        for (int i = 0; i < S; ++i) {
            Slot& sl = slots[(size_t) act[(size_t) i]];
            if (cand[(size_t) i] && !sl.draft_ready) {
                Engine::Sess& ss = E.sess[(size_t) act[(size_t) i]];
                first.push_back({act[(size_t) i], sl.x, ss.pos, ss.hlast});
                first_of.push_back(i);
            }
        }
        if (!first.empty()) {
            E.mtp_rows(first.data(), (int) first.size());
            for (size_t k = 0; k < first.size(); ++k) {
                Slot& sl = slots[(size_t) act[(size_t) first_of[k]]];
                sl.draft = E.mtp_pick[k];
                sl.draft_ready = true;
            }
        }
        std::vector<Engine::Group> gr((size_t) S);
        std::vector<int> row0((size_t) S);
        int T = 0;
        for (int i = 0; i < S; ++i) {
            const Slot& sl = slots[(size_t) act[(size_t) i]];
            gr[(size_t) i] = {act[(size_t) i], cand[(size_t) i] ? 2 : 1, {sl.x, sl.draft}};
            row0[(size_t) i] = T;
            T += gr[(size_t) i].n;
        }
        E.run_rows(gr.data(), S, true);
        // the picks: emit, decide how many rows each slot keeps
        std::vector<int> keep((size_t) S, 1);
        std::vector<int32_t> last((size_t) S, 0);
        std::vector<char> alive((size_t) S, 0);
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int n = gr[(size_t) i].n, r0 = row0[(size_t) i];
            int y0 = E.rows_pick[r0];
            if (sl.smp.needs_logits()) {
                E.host_logits_row(r0, lg);
                y0 = sample(lg, sl.smp, sl.hist, sl.rng);
            }
            bool two = n == 2 && y0 == sl.draft && !is_eos(y0) && !sl.stop && sl.produced + 2 <= sl.max_new &&
                       ss.pos + 3 <= E.ctx;   // (ss.pos: the position of the slot's next token: the window did not move it)
            if (n == 2) { ++sl.offered; if (two) ++sl.accepted; }
            const int rows_kept = two ? 2 : 1;
            keep[(size_t) i] = rows_kept;
            const int32_t fed[2] = {sl.x, sl.draft};
            bool done = false;
            int y = y0;
            for (int j = 0; j < rows_kept; ++j) {
                if (j == 1) y = E.rows_pick[r0 + 1];
                ss.live.push_back(fed[j]);
                std::printf("BT %d %d\n", b, y);
                ++sl.produced;
                sl.hist.push_back(y);
                const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                  : ss.pos + j + 2 > E.ctx ? "length" : nullptr;
                if (fin) {
                    std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                    if (sl.offered > 0)
                        std::fprintf(stderr, "strata batch: slot %d: %lld of %lld MTP proposals accepted\n", b, sl.accepted,
                                     sl.offered);
                    sl.active = false;
                    ss.active = false;
                    --n_active;
                    done = true;
                    break;
                }
            }
            last[(size_t) i] = y;
            alive[(size_t) i] = !done;
            if (!done) sl.x = y;
        }
        E.commit_rows(gr.data(), keep.data(), S);
        // the hidden state after each slot's last kept row (the seed of a later first proposal), and the next proposals
        std::vector<Engine::MtpRow> nx;
        std::vector<int> nx_of, nx_last;
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int r0 = row0[(size_t) i];
            CK(cudaMemcpyAsync(ss.hlast, E.hmain + (size_t) (r0 + keep[(size_t) i] - 1) * N, (size_t) N * 4,
                               cudaMemcpyDeviceToDevice, E.st));
            Slot& sl = slots[(size_t) b];
            sl.draft_ready = false;
            if (!alive[(size_t) i] || !cand[(size_t) i]) continue;
            const int64_t p_new = ss.pos;   // commit_rows moved it: the cell of the token the next window feeds
            if (keep[(size_t) i] == 2) {
                nx.push_back({b, sl.draft, p_new - 1, E.hmain + (size_t) r0 * N});
                nx.push_back({b, last[(size_t) i], p_new, E.hmain + (size_t) (r0 + 1) * N});
                nx_last.push_back((int) nx.size() - 1);
            } else {
                nx.push_back({b, last[(size_t) i], p_new, E.hmain + (size_t) r0 * N});
                nx_last.push_back((int) nx.size() - 1);
            }
            nx_of.push_back(i);
        }
        std::fflush(stdout);
        if (!nx.empty()) {
            // (more rows than the window holds: the proposals come in two calls)
            for (size_t at = 0, k = 0; at < nx.size();) {
                size_t take = std::min<size_t>(nx.size() - at, Engine::kVerify);
                while (take > 0 && at + take < nx.size() && nx[at + take].slot == nx[at + take - 1].slot) --take;   // a slot's rows together
                E.mtp_rows(nx.data() + at, (int) take);
                for (; k < nx_last.size() && (size_t) nx_last[k] < at + take; ++k) {
                    Slot& sl = slots[(size_t) act[(size_t) nx_of[k]]];
                    sl.draft = E.mtp_pick[(size_t) nx_last[k] - at];
                    sl.draft_ready = true;
                }
                at += take;
            }
        }
    }

    /// One decode window over every active slot: one token each.
    void window() {
        poll_control();
        if (E.bmtp && E.mtp_d > 0) {   // proposals need a row to spare and an eligible slot
            static const bool mtp_sampled = std::getenv("STRATA_Q36_MTP_SAMPLED") != nullptr && std::string(std::getenv("STRATA_Q36_MTP_SAMPLED")) != "0";
            int act = 0, elig = 0;
            for (const Slot& sl : slots)
                if (sl.active) { ++act; elig += (!sl.smp.needs_logits() || mtp_sampled); }
            if (elig > 0 && Engine::kVerify - act > 0) { window_mtp(); return; }
        }
        window_plain();
    }

    /// One token of every active slot, no proposals.
    void window_plain() {
        std::vector<Engine::Row> rows;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) rows.push_back({b, slots[(size_t) b].x});
        if (rows.empty()) return;
        E.step_rows(rows.data(), (int) rows.size());
        const size_t Nb = (size_t) E.m->g.n_embd * 4;
        for (size_t r = 0; r < rows.size(); ++r) {
            const int b = rows[r].slot;
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            if (E.bmtp)   // (the hidden state a later first proposal starts from)
                CK(cudaMemcpyAsync(ss.hlast, E.hmain + r * (size_t) E.m->g.n_embd, Nb, cudaMemcpyDeviceToDevice, E.st));
            sl.draft_ready = false;
            ss.live.push_back(sl.x);
            int y;
            if (sl.smp.needs_logits()) {
                E.host_logits_row((int) r, lg);
                y = sample(lg, sl.smp, sl.hist, sl.rng);
            } else {
                y = E.rows_pick[r];
            }
            std::printf("BT %d %d\n", b, y);
            ++sl.produced;
            sl.hist.push_back(y);
            const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                              : ss.pos + 1 > E.ctx ? "length" : nullptr;
            if (fin) {
                std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                ss.active = false;
                --n_active;
            } else {
                sl.x = y;
            }
        }
        std::fflush(stdout);
    }

    /// The longest common prefix of session ss's held tokens and `ids`, with the picture rule: a prefix that ends inside
    /// a picture is pulled back to that picture's start, and the pictures wholly inside the prefix must be the arriving
    /// ones (else 0).  It works whether the held run is shorter or longer than the prompt.
    size_t match_len(const Engine::Sess& ss, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        size_t L = 0;
        const size_t n = std::min(ss.live.size(), ids.size());
        while (L < n && ss.live[L] == ids[L]) ++L;
        for (const ImgKey& k : imgs) {                        // (a prefix ending inside a picture cannot be resumed there)
            if (k.cell >= (int64_t) L) continue;
            if (k.cell + k.n > (int64_t) L) L = k.cell > 0 ? (size_t) k.cell : 0;
        }
        if (L == 0) return 0;
        std::vector<ImgKey> arriving, held;
        for (const ImgKey& k : imgs)
            if (k.cell + k.n <= (int64_t) L) arriving.push_back(k);
        for (const ImgKey& k : ss.imgs)
            if (k.cell + k.n <= (int64_t) L) held.push_back(k);
        return arriving == held ? L : 0;
    }
    /// STRATA_Q36_SNAPSHOT: the length of session ss's snapshot prompt when it is a proper start of `ids` with the same
    /// pictures (the reply after it may differ), else 0.
    size_t snap_match(const Engine::Sess& ss, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        const size_t L = (size_t) ss.snap_pos;
        if (L == 0 || L >= ids.size() || ss.live.size() < L || !std::equal(ss.live.begin(), ss.live.begin() + (long) L, ids.begin()))
            return 0;
        std::vector<ImgKey> in_snap;
        for (const ImgKey& k : imgs) {
            if (k.cell + k.n <= (int64_t) L) in_snap.push_back(k);
            else if (k.cell < (int64_t) L) return 0;
        }
        return in_snap == ss.snap_imgs ? L : 0;
    }

    /// The length a request can resume session ss at.  With GDN checkpoints on: the whole held run when it starts the
    /// prompt (its state is exactly there, as before), else the newest checkpoint at or below the longest common prefix;
    /// 0 when no checkpoint that low (the caller then resets).  With STRATA_Q36_CKPT_N=0, the old rule: the whole held run
    /// and only when it is a strict prefix of the prompt.
    size_t resume_len(const Engine::Sess& ss, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        size_t L = match_len(ss, ids, imgs);
        if (L == 0 || ids.empty()) return 0;
        if (E.ckpt_n <= 0 || E.ckpt_bytes == 0)
            return (L == ss.live.size() && L < ids.size()) ? L : 0;
        const size_t last = ids.size() - 1;   // the last prompt token is always read (its logits pick the first)
        if (L > last) L = last;
        if (L == ss.live.size()) return L;    // the held run is exactly this prefix: its own state resumes it
        const int64_t p = E.ckpt_at_or_below(ss, L);
        return p > 0 ? (size_t) p : 0;
    }

    /// The session a request alone takes: the one that can resume furthest, else an empty one, else the least recently
    /// used (never a decoding slot).
    int pick_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < E.n_sess; ++i) {
            const Engine::Sess& ss = E.sess[(size_t) i];
            if (ss.active) continue;
            const size_t l = std::max(resume_len(ss, ids, imgs), snap_match(ss, ids, imgs));
            if (l > bl) { bl = l; best = i; }
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < E.sess[(size_t) lru].used) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : lru;
    }

    void request(const std::string& line) {
        const bool adm = line[0] == 'B';
        const bool geni = line.rfind(adm ? "BGENI " : "GENI ", 0) == 0;
        if (!adm && !geni && line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            std::fflush(stdout);
            return;
        }
        char* p = const_cast<char*>(line.c_str()) + (adm ? (geni ? 6 : 5) : (geni ? 5 : 4));
        int slot = -1;
        if (adm) {
            char* e1 = nullptr;
            const long b = std::strtol(p, &e1, 10);
            p = e1;
            slot = (int) b;
            if (e1 == line.c_str() || b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || E.n_sess < 2) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", E.n_sess < 2 ? 0 : E.n_sess);
                std::fflush(stdout);
                return;
            }
        }
        const long long max_new = std::strtoll(p, &p, 10);
        Sampling smp;
        std::vector<uint64_t> img_keys;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) { p = const_cast<char*>(st0); break; }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);
            else if (key == "img_keys") {
                const char* q = v;
                img_keys.clear();
                while (*q) {
                    char* qe = nullptr;
                    const unsigned long long x = std::strtoull(q, &qe, 16);
                    if (qe == q) { img_keys.clear(); break; }
                    img_keys.push_back((uint64_t) x);
                    q = *qe == ',' ? qe + 1 : qe;
                    if (*qe != ',' && *qe != '\0') { img_keys.clear(); break; }
                }
            }
        }
        std::string emb;
        if (geni) {
            while (*p == ' ') ++p;
            const char* e = p;
            while (*e && *e != ' ') ++e;
            emb.assign(p, (size_t) (e - p));
            p = const_cast<char*>(e);
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty() || (geni && emb.empty())) {
            std::printf("ERR bad request: max_new or the ids\n");
            std::fflush(stdout);
            return;
        }
        if (geni && !E.vision) {
            std::printf("ERR this engine was started without --vision\n");
            std::fflush(stdout);
            return;
        }
        if ((int64_t) ids.size() + max_new > E.ctx) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%d)\n", ids.size(), max_new, E.ctx);
            std::fflush(stdout);
            return;
        }
        bool bad = false;
        for (int32_t t : ids) bad |= t < 0 || t >= (int32_t) E.m->g.n_vocab;
        if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); std::fflush(stdout); return; }
        ImgReq ir;
        if (geni) {
            const std::string ve = build_images(emb, ids, E.m->g.n_embd, img_keys, ir);
            if (!ve.empty()) { std::printf("ERR %s\n", ve.c_str()); std::fflush(stdout); return; }
        }
        stop.store(false);
        // ---- the session: the held state continues when the request extends it (or resumes from a GDN checkpoint)
        const int s = adm ? slot : pick_session(ids, ir.imgs);
        Engine::Sess& ss = E.sess[(size_t) s];
        size_t reuse = resume_len(ss, ids, ir.imgs);
        if (adm) {   // another session holding more of this prompt (the conversation was read alone): copy its state
            int src = -1;
            size_t best = reuse;
            for (int i = 0; i < E.n_sess; ++i) {
                if (i == s || E.sess[(size_t) i].active) continue;
                const size_t l = resume_len(E.sess[(size_t) i], ids, ir.imgs);
                if (l > best) { best = l; src = i; }
            }
            if (src >= 0) {
                E.copy_session(src, s);
                reuse = best;
            }
        }
        E.select(s);
        if (reuse < ss.live.size()) {   // STRATA_Q36_SNAPSHOT: the prompt before the last reply matches: resume there
            // (when it reaches further than a GDN checkpoint would)
            const size_t l = snap_match(ss, ids, ir.imgs);
            if (l > reuse) {
                E.snap_restore();
                reuse = l;
                std::fprintf(stderr, "strata serve: session %d: resumed from the snapshot after the last prompt (%zu tokens)\n", s, l);
            }
        }
        if (reuse == 0) {
            E.reset();   // (no prefix, or none the session holds a GDN checkpoint at or below: read the prompt afresh)
            ss.live.clear();
            ss.imgs.clear();
        } else if (reuse < ss.live.size()) {
            // a GDN checkpoint at or below the divergence: its recurrent state back into conv / S / hlast, and the tokens
            // after it dropped (the attention K / V of the prefix stays in its cells: nothing to copy there)
            int32_t rd = 0;
            if (!E.ckpt_resume(ss, (int64_t) reuse, rd)) {
                std::printf("ERR the session's checkpoint at %zu is gone\n", reuse);
                std::fflush(stdout);
                return;
            }
            (void) rd;   // (ckpt_resume sets the engine's rotary offset itself)
            ss.live.resize(reuse);
            std::vector<ImgKey> hold;
            for (const ImgKey& k : ss.imgs)
                if (k.cell + k.n <= (int64_t) reuse) hold.push_back(k);
            ss.imgs.swap(hold);
        }
        if (geni) E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) ids.size(), ir.delta);
        else E.clear_images();
        const auto t0 = Clock::now();
        const Engine::TierSnap tstart = E.tier_snap();   // S7: the tier's counters for this request alone
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        bool cancelled = false;
        const int64_t got = E.process(ids.data() + reuse, fresh, [&](int64_t done) -> bool {
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) fresh, ms_since(t0),
                        (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
            std::fflush(stdout);
            if (n_active > 0 && done < fresh) {
                poll_control();
                // the slots decoding go on between a read's chunks (the last chunk's
                for (int w = 0; w < read_windows && n_active > 0; ++w) window();   // logits must stay for the first token)
            } else {
                poll_control();
            }
            if (stop.load() && done < fresh) { cancelled = true; return false; }
            return true;
        });
        ss.live.insert(ss.live.end(), ids.begin() + (long) reuse, ids.begin() + (long) reuse + (long) got);
        ss.imgs.clear();
        bool cut = false;
        for (const ImgKey& k : ir.imgs) {
            if (k.cell + k.n <= (int64_t) ss.live.size()) ss.imgs.push_back(k);
            else if (k.cell < (int64_t) ss.live.size()) cut = true;
        }
        if (cancelled && cut) {   // stopped inside a picture: the state cannot be continued, the next read starts over
            ss.live.clear();
            ss.imgs.clear();
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        if (!cancelled) E.snap_save();   // STRATA_Q36_SNAPSHOT: the state after this prompt, for a client that re-sends the reply differently
        const double prompt_ms = ms_since(t0);
        if (cancelled) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse, (long long) got);
            if (adm) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            return;
        }
        std::mt19937_64 rng(smp.seed);
        E.mtp_stats.clear();
        // #4590: the penalties count the reply's tokens (and the fed-back last prompt token), not the prompt; STRATA_PENALTY_PROMPT=1
        // restores the old window.  `ids` is the request's full prompt whether or not the session was resumed.
        static const bool pen_prompt = strata::kernels::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
        std::vector<int32_t> hist = strata::qwen35::penalty_history_start(ids, pen_prompt);
        const auto d0 = Clock::now();
        long long produced = 0, offered = 0, accepted = 0;
        const char* finish = "length";
        // greedy requests alone with the MTP block: speculative steps of mtp_d drafts (verified, so the text is the greedy
        // text); sampled ones, and requests beside others, one token at a time
        // (sampled ones too: speculative sampling of the MTP block's greedy drafts, spec_accept)
        const bool spec = E.mtp_d > 0 && !adm && std::getenv("STRATA_Q36_NO_SAMPLED_MTP") == nullptr ? true
                          : E.mtp_d > 0 && !smp.needs_logits() && !adm;
        bool have_nx = false;   // a sampled speculative step decided the next token already
        const uint64_t gseed = rng();   // the coupled drafts' noise for this request
        std::vector<int32_t> fix, drafts;
        strata::qwen35::mtp::Adaptive adapt{E.mtp_adapt};
        int32_t picks[16];
        int nx = smp.needs_logits() ? -1 : E.greedy();
        if (adm) {
            if (smp.needs_logits()) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            }
            std::printf("T %d\n", nx);
            ++produced;
            hist.push_back(nx);
            const char* fin = is_eos(nx) ? "stop" : stop.load() ? "cancel" : max_new <= 1 ? "length"
                              : E.pos + 1 > E.ctx ? "length" : nullptr;
            const bool cont = fin == nullptr;
            std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                        ms_since(d0), cont ? "length" : fin, reuse, (long long) fresh);
            if (cont) {
                Slot& sl = slots[(size_t) slot];
                sl = Slot{};
                sl.active = true;
                sl.x = nx;
                sl.produced = 1;
                sl.max_new = max_new;
                sl.smp = smp;
                sl.rng = rng;
                sl.hist = hist;
                sl.t0 = Clock::now();
                ss.active = true;
                ++n_active;
            }
            std::printf("BADM %d %d\n", slot, cont ? 1 : 0);
            std::fflush(stdout);
            std::fprintf(stderr, "strata batch: slot %d takes a prompt of %zu tokens = %zu reused + %lld read in %.0f ms (%.1f "
                         "tok/s)%s\n", slot, ids.size(), reuse, (long long) fresh, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, cont ? "" : ", done at once");
            return;
        }
        for (;;) {
            if (smp.needs_logits() && !have_nx) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            }
            have_nx = false;
            auto emit = [&](int t) {   // false: the answer ends here
                std::printf("T %d\n", t);
                std::fflush(stdout);
                ++produced;
                hist.push_back(t);
                if (is_eos(t)) { finish = "stop"; return false; }
                if (produced >= max_new) return false;
                if (stop.load()) { finish = "cancel"; return false; }
                return true;
            };
            if (!emit(nx)) break;
            if (n_active > 0) window();
            if (spec && smp.needs_logits() && n_active == 0 && E.pos + E.mtp_d + 1 <= E.ctx) {
                // speculative sampling: the window's row i is the distribution after x and the first i drafts
                lookup_drafts(hist, lkd, E.mtp_lookup);
                static const bool gum_off = [] { const char* v = std::getenv("STRATA_Q36_GUMBEL"); return v && v[0] == '0'; }();
                const bool gum = !gum_off && smp.temperature > 0.f;
                const int64_t p_x = E.pos;   // x's cell: row a samples the token at p_x + 1 + a
                E.gumbel_on = gum;
                static const bool pen_off = [] { const char* v = std::getenv("STRATA_Q36_DRAFT_PEN"); return v && v[0] == '0'; }();
                if (!pen_off) E.pen_set(hist, smp.last_n, smp.repeat, smp.freq, smp.present);
                E.g_seed = gseed;
                E.g_inv_t = gum ? 1.f / smp.temperature : 1.f;
                E.g_top_k = smp.top_k > 0 ? smp.top_k : 64;
                E.mtp_conf_active = E.mtp_conf;
                E.mtp_cum_active = E.mtp_cum;
                E.mtp_lookup_active = E.mtp_lookup;
                E.mtp_device_chain_active = E.mtp_device_chain;
                const bool use_lookup = !lkd.empty() &&
                    (E.mtp_lookup_active || (!E.mtp_conf_active && !E.mtp_cum_active));
                const long long before_lookup = E.lookup_steps;
                const int D = E.spec_verify(nx, fix,
                                            E.mtp_conf_active || E.mtp_cum_active ? E.mtp_d : adapt.choose(E.mtp_d), drafts,
                                            use_lookup ? &lkd : nullptr, true);
                E.mtp_lookup_active = E.mtp_cum_active = E.mtp_device_chain_active = false;
                E.mtp_conf_active = false;
                E.gumbel_on = false;
                E.pen_on = false;
                float* rows_lg = E.host_logits_rows(D + 1);
                std::vector<int32_t> h2 = hist;
                int a = 0, next = -1;
                const size_t V = (size_t) E.m->g.n_vocab;
                for (; a <= D; ++a) {
                    sample_dist(rows_lg + (size_t) a * V, V, smp, h2, sids, sprs);
                    if (gum) {   // coupled: the target's sample decides, the draft matched it or not
                        const int t = gumbel_pick(sids, sprs, gseed, p_x + 1 + a);
                        if (a == D || t != drafts[(size_t) a]) { next = t; break; }
                        h2.push_back(t);
                        continue;
                    }
                    if (a == D) {   // every draft kept: the token after them from the last row
                        std::uniform_real_distribution<double> u01(0.0, 1.0);
                        double r = u01(rng);
                        next = sids.back();
                        for (size_t i = 0; i < sids.size(); ++i)
                            if ((r -= sprs[i]) <= 0) { next = sids[i]; break; }
                        break;
                    }
                    const int t = spec_accept(sids, sprs, drafts[(size_t) a], rng);
                    if (t >= 0) { next = t; break; }
                    h2.push_back(drafts[(size_t) a]);
                }
                // a stop keeps only x (as spec_step's cancel): the token after x is row 0's, the first draft when it
                // was kept, not `next` (the token after every kept draft)
                if (stop.load() && a > 0) {
                    next = drafts[0];
                    a = 0;
                }
                E.spec_commit(a);
                E.mtp_stats.record(D, a, E.lookup_steps != before_lookup);
                adapt.record(D, a);
                offered += D;
                accepted += a;
                ss.live.push_back(nx);
                for (int i = 0; i < a; ++i) ss.live.push_back(drafts[(size_t) i]);
                fix.assign(drafts.begin(), drafts.begin() + a);
                bool ended = false;
                for (int i = 0; i < a && !ended; ++i)
                    if (!emit(drafts[(size_t) i])) ended = true;
                if (ended) break;
                nx = next;
                have_nx = true;
                continue;
            }
            if (spec && n_active == 0 && E.pos + E.mtp_d + 1 <= E.ctx) {
                const int want = adapt.choose(E.mtp_d);
                if (E.mtp_ngram) strata::qwen35::mtp::lookup(hist, lkd, Engine::kVerify - 1);
                const int a = E.spec_step(nx, fix, want, drafts, picks, &stop,
                                          E.mtp_ngram && !lkd.empty() ? &lkd : nullptr);
                adapt.record((int) drafts.size(), a);
                offered += (E.mtp_adapt || E.mtp_ngram || E.mtp_stats.enabled) ? drafts.size() : (size_t) E.mtp_d;
                accepted += a;
                // the state now holds x and every accepted draft, whether or not the answer ends inside them (an end of
                // answer, max_new): the held tokens say so, so a later request that continues this conversation matches them
                // (a prompt that has the same tokens next reuses the state, any other reads from the start) and never reads
                // a token twice
                ss.live.push_back(nx);
                for (int i = 0; i < a; ++i) ss.live.push_back(drafts[(size_t) i]);
                fix.assign(drafts.begin(), drafts.begin() + a);
                bool ended = false;
                for (int i = 0; i < a && !ended; ++i)
                    if (!emit(drafts[(size_t) i])) ended = true;
                if (ended) break;
                nx = picks[a];
                continue;
            }
            if (E.pos + 1 > E.ctx) break;
            const int32_t one = nx;
            E.process(&one, 1, [](int64_t) {});
            ss.live.push_back(nx);
            fix.clear();
            if (!smp.needs_logits()) nx = E.greedy();
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        const double decode_ms = ms_since(d0);
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                    decode_ms, finish, accepted, offered, reuse, (long long) fresh);
        std::fflush(stdout);
        E.mtp_stats.print("request");
        E.mtp_stats.clear();
        std::fprintf(stderr, "strata serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld (%s), %d ckpt\n", s, ids.size(), reuse,
                     (long long) fresh, prompt_ms, prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced,
                     decode_ms, decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, accepted, offered, finish,
                     E.ckpt_count(ss));
        if (E.peer.comp != nullptr) {   // S7: the same request's tier counters (the DONE line above is the launcher's)
            char where[32];
            std::snprintf(where, sizeof where, " session %d", s);
            E.tier_line(tstart, where);
        }
    }

    int run() {
        if (E.n_sess > 1) std::printf("INFO batch_slots=%d slot_cache=1\n", E.n_sess);
        if (E.expert_info.experts > 0) std::fputs(strata::qwen35::expert_info_line(E.expert_info).c_str(), stdout);   // #5012
        std::printf("READY %d stop\n", E.ctx);
        std::fflush(stdout);
        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop.store(true); continue; }
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(l);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
        reader.detach();
        for (;;) {
            std::string line;
            bool have = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (n_active == 0) cv.wait(lk, [&] { return eof || !lines.empty(); });
                if (!lines.empty()) {
                    line = lines.front();
                    lines.pop_front();
                    have = true;
                } else if (n_active == 0) {
                    return 0;
                }
            }
            if (!have) { window(); continue; }
            if (line.empty()) continue;
            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            } else if (line.rfind("BYIELD", 0) == 0) {
                // (a read that has ended)
            } else if (line.rfind("GEN", 0) == 0 || line.rfind("BGEN", 0) == 0) {
                request(line);
            } else {
                std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
                std::fflush(stdout);
            }
            if (n_active > 0) window();
        }
    }
};

int serve(Engine& E) {
    Serve sv(E);
    return sv.run();
}

}  // namespace

int strata::qwen35::run(int argc, char** argv) {
    std::string model, tokens, force, dump_full, emb_file, dump_profile;
    std::string pack = std::getenv("STRATA_Q36_PACK") ? std::getenv("STRATA_Q36_PACK") : "";
    // --expert-profile: the STRP v1 ranking the expert storage (q36_pack_runtime.cuh) and the --peer-device tier both read
    std::string expert_profile, expert_trace;
    int peer_device = -1, peer_slots = 0, peer_reserve = 600;
    int ctx = 32768, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, cpu_threads = 0, hybrid_rows = 128;
    int kv_resident = 0;
    double expert_vram = -1.0;
    bool warm = true;
    bool tensor_split = q36tp::enabled();
    q36rope::Options rope_opt;
    int expert_slots = 0, batch = 0, draft_vocab = -1;
    bool serve_mode = false, graph = true, vision = false, batch_mtp = false;
    std::string layer_split = "auto";
    // --kv-cache-type (--kv / --kv=V the same; STRATA_Q36_KV its default): f16 (the default), int8 (a scale per row),
    // int8g64 (a scale per 64 values), f32 (or fp32).  upstream's --kv spellings (#6430) map here: fp16 / half -> f16,
    // fp8 / q8 / q8_0 -> int8; its fp4 (rotated q4_0) has no kernels in this engine's attention and is refused
    KvType cache_type = KvType::F16;
    auto kv_type_of = [](const std::string& v, KvType& t) {
        if (v == "f16" || v == "fp16" || v == "half") t = KvType::F16;
        else if (v == "int8" || v == "fp8" || v == "q8" || v == "q8_0") t = KvType::Int8;
        else if (v == "int8g64") t = KvType::Int8G64;
        else if (v == "f32" || v == "fp32") t = KvType::F32;
        else return false;
        return true;
    };
    if (const char* kv_env = std::getenv("STRATA_Q36_KV"); kv_env && *kv_env && !kv_type_of(kv_env, cache_type)) {
        std::fprintf(stderr, "strata-q36: STRATA_Q36_KV takes f16, int8, int8g64 or f32\n");
        return 2;
    }
    float spec_min_p = std::getenv("STRATA_Q36_SPEC_MIN_P") ? (float) std::atof(std::getenv("STRATA_Q36_SPEC_MIN_P")) : 0.f;   // as Flash-Next's engine: auto, 0 (one device), or the first layer of each later device
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "strata-q36: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // strata's names where they mean the same thing (the family switch passes strata's command line on)
        if (a == "--model" || a == "--native") model = next();
        else if (a == "--pack") pack = next();
        else if (a == "--expert-profile") expert_profile = next();
        else if (a == "--trace-experts") expert_trace = next();
        else if (a == "--max-new") n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") graph = false;
        else if (a == "--pool-workers") cpu_threads = std::atoi(next().c_str());
        else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {}            // --tokens decodes greedily here anyway
        else if (a == "--serve") serve_mode = true;
        else if (a == "--kv-cache-type" || a == "--kv" || a.rfind("--kv=", 0) == 0) {
            const std::string v = a.rfind("--kv=", 0) == 0 ? a.substr(5) : next();
            if (!kv_type_of(v, cache_type)) {
                std::fprintf(stderr, "strata-q36: %s takes f16 (fp16), int8 (fp8), int8g64 or f32 (not %s)\n",
                             a.rfind("--kv=", 0) == 0 ? "--kv" : a.c_str(), v.c_str());
                return 2;
            }
        }
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--kv-resident") kv_resident = std::atoi(next().c_str());   // VRAM cells per K / V; the rest host-mapped
        else if (a == "--rope-scaling") rope_opt.type = next();
        else if (a == "--rope-scale") rope_opt.factor = std::atof(next().c_str());
        else if (a == "--rope-freq-scale") rope_opt.freq_scale = std::atof(next().c_str());
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") tokens = next();
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--emb") emb_file = next();   // --tokens with pictures: a strata-vision file (the ids carry <|image_pad|> runs)
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--bench-pp") bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") bench_tg = std::atoi(next().c_str());
        else if (a == "--no-graph") graph = false;
        else if (a == "--no-warmup") warm = false;
        else if (a == "--mtp") {
            // a number of drafts; Flash-Next's "--mtp <draft layer dir>" means nothing for this family
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) mtp_d = std::atoi(v.c_str());
            else std::fprintf(stderr, "strata-q36: ignoring --mtp %s (this family's MTP is the GGUF's own block: --mtp N "
                                      "drafts)\n", v.c_str());
        }
        else if (a == "--draft-vocab") draft_vocab = std::atoi(next().c_str());   // the MTP drafts pick among the first N token ids
        else if (a == "--vision") vision = true;                                  // pictures (GENI): the encoder is strata-vision's
        else if (a == "--batch" || a == "--slots") batch = std::atoi(next().c_str());   // sessions decoding together
        else if (a == "--batch-mtp") batch_mtp = true;                                  // ... each verifying an MTP proposal
        else if (a == "--expert-vram") expert_vram = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") expert_slots = std::atoi(next().c_str());
        else if (a == "--dump-expert-profile") dump_profile = next();   // STRP profile of the routing counts
        else if (a == "--peer-device") peer_device = std::atoi(next().c_str());        // the second card's tier
        else if (a == "--peer-slots") peer_slots = std::atoi(next().c_str());          // 0: as many as fit
        else if (a == "--peer-reserve-mib" || a == "--peer-reserve") peer_reserve = std::atoi(next().c_str());  // left free on the peer
        else if (a == "--hybrid-rows") hybrid_rows = std::atoi(next().c_str());
        else if (a == "--layer-split") layer_split = next();
        else if (a == "--tensor-split") tensor_split = true;
        else if (a == "--spec-min-p") spec_min_p = (float) std::atof(next().c_str());
        else if (serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "strata-q36: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr,
                         "usage: strata-q36 --model GGUF [--max-context 32768] [--chunk 512] [--no-graph] [--tensor-split]\n"
                         "       [--kv-cache-type f16|int8|int8g64|f32] (default: f16) [--kv-resident N]\n"
                         "       [--rope-scaling none|linear|yarn] [--rope-scale F] [--rope-freq-scale F]\n"
                         "       [--expert-vram GiB] [--expert-slots N] [--pack DIR] [--expert-profile FILE] [--trace-experts FILE]\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N "
                         "--bench-tg N)\n");
            return 2;
        }
    }
    if (model.empty()) { std::fprintf(stderr, "strata-q36: --model is required\n"); return 2; }
    if (strata::core::apply_default_cuda_module_loading()) {
        std::fprintf(stderr, "strata-q36: volta-forever detected: setting CUDA_MODULE_LOADING=LAZY\n");
    }
#if !defined(_WIN32)
    setenv("STRATA_Q8_PACKED", "1", 0);   // the packed Q8_0 decode copy unless STRATA_Q8_PACKED is set otherwise
    setenv("STRATA_MMQ_KQ", "1", 0);      // the K-quant MMQ prompt kernels (every expert of this family is a K-quant)
#else
    if (std::getenv("STRATA_MMQ_KQ") == nullptr) _putenv_s("STRATA_MMQ_KQ", "1");
    if (std::getenv("STRATA_Q8_PACKED") == nullptr) _putenv_s("STRATA_Q8_PACKED", "1");   // as on Linux (it was missing here)
#endif
    // Strata's fused prompt kernels for this family's formats (moe_fused_iq_q36.cu): the K-quant, Q6_K and Q8_0 gate/up
    // instances are opt-in for Flash-Next's packs; this engine sets them up by default (=0 keeps a format on MMQ), and in a build without MMQ the Turing set-up too
    // (own_only_switches.hpp, q36_entry_switches: the same switches on both entries, strata --model and the standalone strata-q36)
    for (const char* v : strata::prefill::q36_entry_switches(MMQ::built())) {
#if !defined(_WIN32)
        setenv(v, "1", 0);
#else
        if (std::getenv(v) == nullptr) _putenv_s(v, "1");
#endif
    }
    // (HIP: gfx12 cards take the fused kernels through the same value: fused_tile::q36_takes_gfx12; other cards keep their route)
    // A build without llama.cpp's MMQ (MMQ::built() false: strata_pf_own with mmq_absent.cpp) has no MMQ tile for any layer, so a layer takes the fused kernels or the
    // whole prompt takes the grouped kernels.  `strata` already sets STRATA_PF_FUSED=1 before main in such a build (prefill.cpp, g_own_only_defaults), which makes every
    // sm_80+ card whose kernels cover a layer's pair take them (fused_tile::q36_takes); this standalone engine does not link that code, so it does the same here: the same
    // behaviour on both entry points.  A value you set is kept (=0 keeps every layer on the grouped kernels).  A build with MMQ is unchanged.
    {
        const int pf_now = strata::prefill::fused_tile::pf_env(std::getenv("STRATA_PF_FUSED"));
        if (pf_now < 0 && strata::prefill::fused_tile::q36_start_env(MMQ::built(), pf_now) == 1) {
#if !defined(_WIN32)
            setenv("STRATA_PF_FUSED", "1", 1);
#else
            _putenv_s("STRATA_PF_FUSED", "1");
#endif
        }
    }
    if (mtp_d < 0 || mtp_d > 7) { std::fprintf(stderr, "strata-q36: --mtp takes 0 .. 7 drafts\n"); return 2; }
    if (chunk < 0 || chunk > 4096 || ctx < 256) { std::fprintf(stderr, "strata-q36: bad --chunk / --max-context\n"); return 2; }
    if (kv_resident < 0 || (kv_resident > 0 && (kv_resident < 20480 || kv_resident <= std::max(chunk, Engine::kVerify)))) {
        std::fprintf(stderr, "strata-q36: --kv-resident takes at least 20480 cells (more than --chunk)\n"); return 2;
    }
    // TP with --expert-vram / --expert-slots: each rank's half-experts in VRAM by that budget / count, the rest on the
    // CPU pool (place_experts_tp), as STRATA_Q36_TP_HYBRID=1 does by the free VRAM
    if (tensor_split && chunk == 0) {
        const char* cv = std::getenv("STRATA_Q36_CHUNK");
        chunk = cv ? std::max(Engine::kVerify, std::min(4096, std::atoi(cv))) : 512;
    }
    Model m, tp_peer;
    std::string err;
    std::vector<int> dev_of;
    try {
        if (tensor_split) {
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices != 2) {
                std::fprintf(stderr, "strata-q36: TP requires exactly two visible GPUs (use HIP_VISIBLE_DEVICES)\n"); return 2;
            }
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                if (!load(model, d == 0 ? m : tp_peer, err, mtp_d > 0, {}, 1, d)) {
                    std::fprintf(stderr, "strata-q36: %s\n", err.c_str()); return 1;
                }
            }
            CK(cudaSetDevice(0));
        } else {
        dev_of = plan_split(model, layer_split, ctx, batch, cache_type, kv_resident, err);
        if (!err.empty()) { std::fprintf(stderr, "strata-q36: %s\n", err.c_str()); return 2; }
        const int n_dev = dev_of.empty() ? 1 : dev_of.back() + 1;
        if (!dev_of.empty()) CK(cudaSetDevice(0));
        if (!load(model, m, err, mtp_d > 0, dev_of, n_dev)) { std::fprintf(stderr, "strata-q36: %s\n", err.c_str()); return 1; }
        }
        if (!pack.empty() || !expert_profile.empty()) {
            prepare_expert_storage(m, pack, expert_profile);
            if (tensor_split) prepare_expert_storage(tp_peer, pack, expert_profile);
        }
        if (!expert_trace.empty()) {
            m.expert_trace.open(expert_trace, size_t(m.g.n_layers + m.g.n_mtp_layers), size_t(m.g.n_expert));
            graph = false;
            std::fprintf(stderr, "strata-q36: --trace-experts %s: routing counts enabled, graphs disabled\n", expert_trace.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-q36: %s\n", e.what());
        return 1;
    }
    Engine E;
    E.dump_profile = dump_profile;
    E.native_path = model;
    E.peer_device = peer_device;
    E.peer_slots = peer_slots;
    E.peer_reserve_mib = peer_reserve;
    E.expert_profile = expert_profile;
    E.use_graph = graph;
    if (m.expert_trace.active()) E.mtp_graph = false;
    E.cache_type = cache_type;
    std::fprintf(stderr, "strata-q36: KV cache type %s (%zu bytes per head per cell, K or V)\n",
                 cache_type == KvType::F16 ? "f16" : cache_type == KvType::Int8 ? "int8" :
                 cache_type == KvType::Int8G64 ? "int8g64" : "f32",
                 kv_row_bytes(cache_type, (int) m.g.head_dim));
    if (cache_type == KvType::Int8G64 && (m.g.head_dim % kKvGroup != 0 || m.g.head_dim > kThreads)) {
        std::fprintf(stderr, "strata-q36: --kv-cache-type int8g64 needs a head_dim divisible by %d and <= %d\n", kKvGroup, kThreads);
        return 2;
    }
    if (!dev_of.empty()) {
        E.n_dev = dev_of.back() + 1;
        E.home = E.n_dev - 1;
        E.dev_of = dev_of;
        E.cur_dev = 0;
        CK(cudaSetDevice(0));
        E.use_graph = false;
        if (chunk == 0) chunk = std::getenv("STRATA_Q36_CHUNK") ? std::max(256, std::min(4096, std::atoi(std::getenv("STRATA_Q36_CHUNK")))) : 2048;
    }
    if (chunk == 0) {
        // auto: the largest chunk (4096 .. 1024) that fits beside every expert in VRAM; 2048 when they will not all fit (a prompt chunk streams every layer's
        // experts over PCIe once, so a bigger chunk pays that once for more tokens)
        size_t fr = 0, tot = 0, experts = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        for (const Layer& L : m.layers) experts += L.stride * (size_t) m.g.n_expert;
        const size_t fr_raw = fr;   // before the packed Q8_0 copies count as given back
        // (the MTP block's experts can go to the CPU, the packed Q8_0 copies can be given back: see place_experts)
        size_t packed = 0;
        for (const auto& pk : m.packed) packed += std::get<2>(pk);
        fr += packed;
        // the engine's buffers at 512 (~1.1 GiB on gfx1201 at 8K, less the scores buffer's shrink) + the small reserve
        const double want = (double) experts + 1.1 * (1ull << 30);
        const bool fits = expert_slots <= 0 && (expert_vram < 0 ? want <= (double) fr
                                                               : (double) experts <= expert_vram * (double) (1ull << 30));
        chunk = fits ? 512 : 2048;
        const double GiB = (double) (1ull << 30);
        if (fits && expert_vram < 0) {
            // a bigger prompt chunk feeds the MMQ expert kernels more rows per expert (R9700, UD-Q4_K_XL, pp4096: 512 3390, 1024
            // 4495, 2048 5353, 4096 5750 tok/s): the largest that fits beside the experts.  Its buffers grow by about 0.5 MiB per
            // token (measured 0.47: 1.66 GiB more at 4096 than at 512), the sessions' K / V caches by 50 KB per cell and session.
            // With several slots a long prompt would hold the other slots' windows for a whole chunk: 1024 at most there.
            // (measured on a 32 GB R9700 at 8192 cells, 512 chunk: 1.77 GiB of buffers + K / V; the free room after init must still hold
            // every expert and the 0.77 GiB reserve, or place_experts gives the packed decode copies back - slower decode - or goes hybrid)
            const int ns = std::max(1, batch);
            size_t n_attn = m.has_mtp ? 1 : 0;
            for (const Layer& L : m.layers) if (L.attn) ++n_attn;
            // per cell: a session's K / V at the --kv-cache-type width, and the fp16 copies the prompt attention keeps
            const double kv_one = (double) m.g.n_head_kv * (double) kv_row_bytes(cache_type, (int) m.g.head_dim) * 2.0 * (double) n_attn;
            const double kv_shared = (double) (m.g.n_head_kv * m.g.head_dim * 2 * 2);
            const double kv_cells = kv_resident > 0 && kv_resident < ctx ? kv_resident : ctx;   // --kv-resident: VRAM holds a ring
            const double sess_extra = std::max(0.0, kv_cells * (kv_one * ns + kv_shared) - 8192.0 * (kv_one + kv_shared));
            const int cap = ns > 1 ? 1024 : 4096;
            for (int c : {4096, 2048, 1024})
                if (c <= cap && (double) experts + 2.75 * GiB + (double) (c - 512) * 0.5 * 1048576.0 + sess_extra <= (double) fr_raw) {   // (no give-back of the packed decode copies for a bigger chunk)
                    chunk = c;
                    break;
                }
        } else if (!fits) {
            // the hybrid mode: 2048 (a chunk streams every layer's experts over PCIe once); a small card, where the chunk's buffers
            // would take the slots' room, falls back to less
            const double fr_gib = (double) fr / GiB;
            chunk = fr_gib >= 7.5 ? 2048 : fr_gib >= 5.5 ? 1024 : 512;
        }
        if (const char* cv = std::getenv("STRATA_Q36_CHUNK")) chunk = std::max(256, std::min(4096, std::atoi(cv)));   // force a chunk (512: the old default)
        if (std::getenv("STRATA_Q36_PLACE_DEBUG"))
            std::fprintf(stderr, "strata-q36: chunk rule: free %.2f GiB (raw %.2f, with %.2f packed), main experts %.2f GiB, chunk %d\n",
                         fr / 1073741824.0, fr_raw / 1073741824.0, packed / 1073741824.0, experts / 1073741824.0, chunk);
    }
    E.tp_graph = graph;
    // --kv-resident N below the context: N VRAM cells per K / V head - a ring of the last N - N/4 cells, and a staging
    // window of the N/4 (at most 8192) cold cells below it - and every cell in mapped host memory
    E.kv_prefetch = kv_resident > 0 && kv_resident < ctx ? std::min(kv_resident / 4, 8192) : 0;
    E.kv_resident = E.kv_prefetch ? kv_resident - E.kv_prefetch : 0;
    if (E.kv_resident) std::fprintf(stderr, "strata-q36: --kv-resident %d: every one of %d cells in mapped host memory, "
                                          "a VRAM ring of %d + a staging window of %d cells per device\n",
                                          kv_resident, ctx, E.kv_resident, E.kv_prefetch);
    strata::kernels::RopeScaling rope_sc;
    if (!q36rope::resolve(m.file->meta(), m.rope_base, rope_opt, rope_sc, err)) {
        std::fprintf(stderr, "strata-q36: %s\n", err.c_str()); return 2;
    }
    E.rope_scaled = rope_sc.type != strata::kernels::RopeScalingType::None;
    E.rope_args = rope_sc.kernel_args(m.n_rot);
    if (E.rope_scaled) std::fprintf(stderr, "strata-q36: rope scaling %s, factor %.6g, freq_scale %.6g, "
                                    "base %.6g, original context %.0f, mscale %.6g\n",
                                    rope_sc.type == strata::kernels::RopeScalingType::YaRN ? "yarn" : "linear",
                                    rope_sc.factor, rope_sc.freq_scale(), rope_sc.freq_base, rope_sc.orig_ctx, rope_sc.mscale());
    if (tensor_split) E.tp_init(m, tp_peer, ctx, chunk, batch, vision);
    else E.init(m, ctx, chunk, batch, vision);
    try {
        if (tensor_split ? !place_experts_tp(m, tp_peer, E, cpu_threads, expert_vram, expert_slots, err)
                         : E.n_dev > 1 ? !place_experts_split(m, E, cpu_threads, hybrid_rows, err)
                                         : !place_experts(m, E, expert_vram, cpu_threads, hybrid_rows, expert_slots, err)) {
            std::fprintf(stderr, "strata-q36: %s\n", err.c_str());
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-q36: %s\n", e.what());
        return 1;
    }
    E.decode_init();
    E.expert_info = strata::qwen35::expert_info(m.layers, m.g.n_expert);   // #5012: what the placement left in VRAM
    struct Report {
        Engine& E;
        ~Report() {
            try { E.m->expert_trace.save(); }
            catch (const std::exception& e) { std::fprintf(stderr, "strata-q36: %s\n", e.what()); }
            if (E.tp && E.tp_skew) E.tp_report_skew();
            if (E.tp && E.tp_launch_stats) {
                for (int kind = 0; kind < 3; ++kind) for (int t = 1; t <= E.kVerify; ++t) {
                    const long long graph = E.tp_graph_replays[kind][t], eager = E.tp_eager_calls[kind][t];
                    if (graph || eager) std::fprintf(stderr,
                        "strata-q36 TP_LAUNCH_STATS used %s T=%d: %lld graph replays, %lld eager forwards\n",
                        kind == 2 ? "MTP" : kind == 1 ? "verify" : "main", t, graph, eager);
                }
            }
            if (E.tp && E.tp_check) std::fprintf(stderr, "strata-q36 TP_CHECK: %lld bit-equal replica comparisons\n", E.tp_checks);
            if (E.verify_k || E.tp_join_q8_check)
                std::fprintf(stderr, "strata-q36 VERIFY: %lld comparisons, %lld mismatches\n", E.v_calls, E.v_bad);
            if (E.verify_k)
                for (const auto& kv : E.v_by)
                    std::fprintf(stderr, "strata-q36 VERIFY   %s: %lld mismatches\n", kv.first.c_str(), kv.second);
            if (E.verify_k)
                for (const auto& kv : E.v_checked)
                    std::fprintf(stderr, "strata-q36 VERIFY checked %s: %lld comparisons\n", kv.first.c_str(), kv.second);
            E.mtp_stats.print("total");
            if (E.mtp_device_chain && E.mtp_chain_steps)
                std::fprintf(stderr, "strata-q36 MTP_DEVICE_CHAIN: %lld steps, %.3f queued MTP calls/step\n",
                             E.mtp_chain_steps, (double) E.mtp_chain_calls / E.mtp_chain_steps);
            if (E.mtp_cost && E.mtp_cost_calls)
                std::fprintf(stderr, "strata-q36 MTP_COST: %lld block calls, %.3f ms/block call; "
                                     "%lld draft heads, %.3f ms/draft head (synchronized eager TP; diagnostic only)\n",
                             E.mtp_cost_calls, E.mtp_block_ms / E.mtp_cost_calls, E.mtp_head_calls,
                             E.mtp_head_calls ? E.mtp_head_ms / E.mtp_head_calls : 0.);
            if (E.mtp_cost && E.mtp_cost_calls)
                std::fprintf(stderr, "strata-q36 MTP_STAGE: input+eh_proj %.3f ms/call, attention+mixer %.3f ms/call, "
                                     "MoE+shared %.3f ms/call (synchronized eager TP)\n",
                             E.mtp_input_ms / E.mtp_cost_calls, E.mtp_mixer_ms / E.mtp_cost_calls,
                             E.mtp_moe_ms / E.mtp_cost_calls);
            if (E.mtp_cost && E.mtp_t1_calls)
                std::fprintf(stderr, "strata-q36 MTP_STAGE_T1: %lld calls; input+eh_proj %.3f ms/call, "
                                     "attention+mixer %.3f ms/call, MoE+shared %.3f ms/call, "
                                     "draft head %.3f ms/call (synchronized eager TP)\n",
                             E.mtp_t1_calls, E.mtp_t1_input_ms / E.mtp_t1_calls,
                             E.mtp_t1_mixer_ms / E.mtp_t1_calls, E.mtp_t1_moe_ms / E.mtp_t1_calls,
                             E.mtp_t1_head_calls ? E.mtp_t1_head_ms / E.mtp_t1_head_calls : 0.);
            if (E.mtp_cost && E.mtp_input_detail)
                for (int bucket = 0; bucket < 2; ++bucket) if (E.mtp_input_phase_calls[bucket])
                    for (int d = 0; d < 2; ++d)
                        std::fprintf(stderr, "strata-q36 MTP_INPUT_DETAIL %s rank %d: %lld calls, "
                                             "embedding+norm %.3f ms, eh_proj+exchange %.3f ms, postnorm %.3f ms "
                                             "(GPU events per call)\n", bucket ? "batched" : "T=1", d,
                                     E.mtp_input_phase_calls[bucket],
                                     E.mtp_input_phase_ms[bucket][d][0] / E.mtp_input_phase_calls[bucket],
                                     E.mtp_input_phase_ms[bucket][d][1] / E.mtp_input_phase_calls[bucket],
                                     E.mtp_input_phase_ms[bucket][d][2] / E.mtp_input_phase_calls[bucket]);
            if (!E.m->hybrid) return;
            const long long n = E.hy_cpu + E.hy_gpu;
            std::fprintf(stderr, "strata-q36: hybrid experts: %lld of %lld batch entries on the GPU (%.1f%%), %lld on the "
                         "CPU pool in %.0f ms, %lld slot replacements\n", E.hy_gpu, n, n ? 100.0 * E.hy_gpu / n : 0.0,
                         E.hy_cpu, E.hy_cpu_ms, E.hy_swaps);
            std::fprintf(stderr, "strata-q36: rebalances: decode %lld in %.0f ms (%lld swaps), after prompts %lld in %.0f ms "
                         "(%lld swaps)\n", E.hy_reb_n[0], E.hy_reb_ms[0], E.hy_reb_sw[0], E.hy_reb_n[1], E.hy_reb_ms[1],
                         E.hy_reb_sw[1]);
            if (E.peer.entries > 0)   // --peer-device: what the second card computed, flag on only
                std::fprintf(stderr, "strata-q36: peer share: %lld batch entries on card %d in %lld layer launches "
                             "(%.1f per launch)\n", (long long) E.peer.entries, E.peer.device,
                             (long long) E.peer.launches,
                             E.peer.launches ? (double) E.peer.entries / (double) E.peer.launches : 0.0);
            if (E.peer.comp != nullptr && E.prompt_chunks > 0)   // S4: the prompt path's side of the tier
                std::fprintf(stderr, "strata-q36: prompt path: %lld chunk(s) ran on card 0 with the tier on CUDA%d, "
                             "which took no prompt row\n", E.prompt_chunks, E.peer.device);
            if (E.peer.comp != nullptr)   // S7: the run's tier summary (hits x blob bytes ~ the blobs read, hits x row
                E.tier_line(Engine::TierSnap{0, 0, 0, 0, 0, 0.0, 0.0}, " summary");   // bytes ~ the PCIe volume back)
            if (E.peer.comp != nullptr && E.peer.swaps > 0)   // S6: what the tier moved to follow the conversation
                std::fprintf(stderr, "strata-q36: peer tier motion: %lld swap(s), %.1f MiB of expert blobs copied to "
                             "card %d\n", E.peer.swaps, (double) E.peer.swap_bytes / (double) (1 << 20), E.peer.device);
        }
    } report{E};
    E.reset();
    if (E.tp) E.tp_prepare_launch_stats(mtp_d);
    E.mtp_d = m.has_mtp ? mtp_d : 0;
    const auto on = [](const char* name) { const char* v = std::getenv(name); return v && std::strcmp(v, "1") == 0; };
    if (on("STRATA_Q36_TPX_GU16")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_GU16=1 (TP gate/up 16-lane rows)\n");
    if (on("STRATA_Q36_TPX_GU16_OTHER")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_GU16_OTHER=1 (include other GU formats)\n");
    if (on("STRATA_Q36_TPX_GU_CHECK")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_GU_CHECK=1 (compare and restore old GU values)\n");
    if (on("STRATA_Q36_TPX_TRACE")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_TRACE=1 (print captured TPX kernel shapes)\n");
    if (on("STRATA_Q36_TPX_DOWN16")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_DOWN16=1 (TP down 16-lane rows)\n");
    if (on("STRATA_Q36_TPX_Q8_ROW")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_Q8_ROW=1 (TP Q8_0 dense row waves)\n");
    if (on("STRATA_Q36_TPX_Q8_HEAD_ROW")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_Q8_HEAD_ROW=1 (TP Q8_0 head row waves)\n");
    if (on("STRATA_Q36_TPX_K_ROW")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_K_ROW=1 (TP IQ4_XS/Q4_K/Q5_K dense row waves)\n");
    if (on("STRATA_Q36_TPX_Q8_T1_ROW")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_Q8_T1_ROW=1 (T=1 Q8_0 row waves)\n");
    if (on("STRATA_Q36_TPX_Q8_T1_FUSE")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_Q8_T1_FUSE=1 (T=1 TP Q8 GDN/attention projections)\n");
    if (on("STRATA_Q36_TPX_GU_FUSED_T1")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_GU_FUSED_T1=1 (T=1 IQ3_XXS/IQ4_XS fused gate/up)\n");
    if (on("STRATA_Q36_TPX_DENSE_TRACE")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TPX_DENSE_TRACE=1 (T=1 dense TP shard bytes per call site)\n");
    if (on("STRATA_Q36_Q4_DENSE")) std::fprintf(stderr, "strata-q36: STRATA_Q36_Q4_DENSE=1 (Q4_0 dense row waves)\n");
    if (on("STRATA_Q36_TP_MTP_HEAD")) std::fprintf(stderr, "strata-q36: STRATA_Q36_TP_MTP_HEAD=1 (sharded nextn head)\n");
    E.mtp_stats.enabled = on("STRATA_Q36_MTP_STATS");
    E.mtp_adapt = on("STRATA_Q36_MTP_ADAPT");
    E.mtp_ngram = on("STRATA_Q36_MTP_NGRAM");
    E.mtp_conf = on("STRATA_Q36_MTP_CONF");
    E.mtp_short_head = on("STRATA_Q36_MTP_SHORT_HEAD");
    E.mtp_cost = on("STRATA_Q36_MTP_COST");
    if (const char* p = std::getenv("STRATA_Q36_MTP_CUM_P")) E.mtp_cum_p = (float) std::atof(p);
    if (const char* p = std::getenv("STRATA_Q36_MTP_CONF_P")) E.mtp_conf_p = (float) std::atof(p);
    if (E.mtp_conf && !(E.mtp_conf_p > 0.f && E.mtp_conf_p <= 1.f)) {
        std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_CONF_P needs 0 < p <= 1\n"); return 2;
    }
    if (E.mtp_cum && !(E.mtp_cum_p > 0.f && E.mtp_cum_p <= 1.f)) {
        std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_CUM_P needs 0 < p <= 1\n"); return 2;
    }
    if (E.mtp_stats.enabled) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_STATS=1 (acceptance by draft position)\n");
    if (E.mtp_adapt) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_ADAPT=1 (recent conditional acceptance)\n");
    if (E.mtp_ngram) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_NGRAM=1 (greedy lookup drafts)\n");
    if (E.mtp_conf) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_CONF=1 (sampled draft probability floor %.3f)\n", E.mtp_conf_p);
    if (E.mtp_short_head) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_SHORT_HEAD=1 (TP draft head prefix on rank zero when eligible)\n");
    if (E.mtp_cost) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_COST=1 (synchronized eager TP MTP/head timing)\n");
    if (E.mtp_fuse_norm) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_FUSE_NORM=1 (paired MTP input norms)\n");
    if (E.mtp_tpx) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_TPX=1 (MTP native experts, TPX when its format flags allow; GU type %d, down type %d)\n",
                                 m.mtp.L.gu_type, m.mtp.L.d_type);
    if (E.mtp_lookup) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_LOOKUP=1 (sampled lookup after first MTP agreement)\n");
    if (E.mtp_cum) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_CUM=1 (sampled cumulative draft probability floor %.3f)\n", E.mtp_cum_p);
    if (E.mtp_device_chain) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_DEVICE_CHAIN=1 (TP sampled drafts queued before one host readback; penalties and lookup use the host path)\n");
    if (E.mtp_split_eh) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_SPLIT_EH=1 (%s; eh_proj type %d, %lld x %lld)\n",
                                     E.tp_split_eh_eligible(2) ? "TP batched input projection split by output rows" : "inactive for this model/path",
                                     m.eh_proj.type, (long long) m.eh_proj.n_in, (long long) m.eh_proj.n_out);
    if (E.mtp_input_detail) std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_INPUT_DETAIL=1 (GPU event breakdown with MTP_COST)\n");
    if (draft_vocab < 0 && on("STRATA_Q36_MTP_VOCAB")) {
        draft_vocab = (int) std::min<int64_t>(65536, m.g.n_vocab);
        std::fprintf(stderr, "strata-q36: STRATA_Q36_MTP_VOCAB=1 (first %d draft head rows)\n", draft_vocab);
    }
    if (draft_vocab < 0 && std::getenv("STRATA_Q36_DRAFT_VOCAB") != nullptr) draft_vocab = std::atoi(std::getenv("STRATA_Q36_DRAFT_VOCAB"));
    E.draft_n = std::max(0, draft_vocab);
    if (E.tp && E.mtp_split_head && E.mtp_d > 0) E.prepare_mtp_split_head();
    if (E.tp && E.mtp_device_chain && E.mtp_d > 0) {
        E.use_dev(E.home);
        CK(cudaMalloc((void**) &E.mtp_chain_picks, (size_t) Engine::kVerify * sizeof(int32_t)));
        CK(cudaMalloc((void**) &E.mtp_chain_probs, (size_t) Engine::kVerify * sizeof(float)));
    }
    E.spec_min_p = spec_min_p;
    E.bmtp = (batch_mtp || (std::getenv("STRATA_BATCH_MTP") != nullptr && std::string(std::getenv("STRATA_BATCH_MTP")) != "0")) && E.n_sess > 1 && E.mtp_d > 0;
    if (batch_mtp && !E.bmtp) std::fprintf(stderr, "strata-q36: --batch-mtp needs --batch N (2 or more) and --mtp N: ignored\n");
    if (warm) E.warmup();
    if (E.mtp_cost) {
        E.mtp_cost_calls = E.mtp_head_calls = 0;
        E.mtp_block_ms = E.mtp_head_ms = E.mtp_input_ms = E.mtp_mixer_ms = E.mtp_moe_ms = 0.;
        E.mtp_t1_calls = E.mtp_t1_head_calls = 0;
        E.mtp_t1_input_ms = E.mtp_t1_mixer_ms = E.mtp_t1_moe_ms = E.mtp_t1_head_ms = 0.;
        std::memset(E.mtp_input_phase_ms, 0, sizeof(E.mtp_input_phase_ms));
        std::memset(E.mtp_input_phase_calls, 0, sizeof(E.mtp_input_phase_calls));
    }
    if (serve_mode) return serve(E);
    if (bench_pp > 0 || bench_tg > 0) {
        // llama-bench's shapes: a prompt of bench_pp tokens from a fresh state, then bench_tg tokens one at a time
        std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
        std::mt19937 rng(1234);
        for (auto& t : toks) t = (int32_t) (rng() % 200000u);
        for (int rep = 0; rep < 3; ++rep) {
            E.reset();
            const Engine::TierSnap tstart = E.tier_snap();   // S7: the tier's counters for this rep alone
            const auto t0 = Clock::now();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            CK(cudaStreamSynchronize(E.st));
            const double pp_ms = ms_since(t0);
            const auto t1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(t1);
            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), bench_tg,
                        bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0);
            std::fflush(stdout);
            if (E.peer.comp != nullptr) {   // S7: hits, PCIe volume and the wait on card 1, for this rep
                char where[32];
                std::snprintf(where, sizeof where, " rep %d", rep);
                E.tier_line(tstart, where);
            }
        }
        return 0;
    }
    const std::vector<int32_t> prompt = parse_ids(tokens.c_str()), forced = parse_ids(force.c_str());
    if (prompt.empty()) { std::fprintf(stderr, "strata-q36: --tokens, --serve or --bench-pp is required\n"); return 2; }
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    FILE* ff = dump_full.empty() ? nullptr : std::fopen(dump_full.c_str(), "wb");
    std::vector<float> lg;
    std::vector<int32_t> gen;
    if (!emb_file.empty()) {
        if (!vision) { std::fprintf(stderr, "strata-q36: --emb needs --vision\n"); return 2; }
        ImgReq ir;
        const std::string ve = build_images(emb_file, prompt, m.g.n_embd, {}, ir);
        if (!ve.empty()) { std::fprintf(stderr, "strata-q36: %s\n", ve.c_str()); return 2; }
        E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) prompt.size(), ir.delta);
        std::fprintf(stderr, "strata-q36: %zu picture(s), %zu rows, text after them at cell + %d\n", ir.imgs.size(),
                     ir.rows.size() / (size_t) m.g.n_embd, (int) ir.delta);
    }
    const auto t0 = Clock::now();
    E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    if (E.mtp_d > 0 && forced.empty() && !ff) {
        long long offered = 0, accepted = 0;
        strata::qwen35::mtp::Adaptive adapt{E.mtp_adapt};
        std::vector<int32_t> fix, drafts;
        std::vector<int32_t> lkd;
        int32_t picks[16];
        int nx = E.greedy();
        while ((int) gen.size() < n_gen) {
            gen.push_back(nx);
            if ((int) gen.size() >= n_gen) break;
            if (E.mtp_ngram) strata::qwen35::mtp::lookup(gen, lkd, Engine::kVerify - 1);
            const int a = E.spec_step(nx, fix, adapt.choose(E.mtp_d), drafts, picks, nullptr,
                                      E.mtp_ngram && !lkd.empty() ? &lkd : nullptr);
            adapt.record((int) drafts.size(), a);
            offered += (E.mtp_adapt || E.mtp_ngram || E.mtp_stats.enabled) ? drafts.size() : (size_t) E.mtp_d;
            accepted += a;
            fix.assign(drafts.begin(), drafts.begin() + a);
            for (int i = 0; i < a && (int) gen.size() < n_gen; ++i) gen.push_back(drafts[(size_t) i]);
            nx = picks[a];
        }
        gen.resize((size_t) n_gen);
        std::printf("gen:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\n");
        std::fprintf(stderr, "strata-q36: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: "
                     "%lld of %lld accepted (%.0f%%)\n", prompt.size(), pp_ms, gen.size(), ms_since(t1),
                     gen.size() / (ms_since(t1) / 1000.0), E.mtp_d, accepted, offered,
                     offered ? 100.0 * accepted / offered : 0.0);
        return 0;
    }
    for (int i = 0; i < n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    if (ff) std::fclose(ff);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "strata-q36: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    return 0;
}
