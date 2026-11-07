// q4d's QSA: the attention layers' block selection (qsa.cuh's, as llama.cpp's qwen4exp graph builds it) for the head-split
// attention. Every card computes the same selection from the same mixed rows and keeps every selected position (each card
// reads its own KV heads at all of them). The indexer's state lives in the K/V pages (s27_attn.cuh S27_QSA_RAW, S27_QSA_POOLED):
// each position's raw indexer key and each complete block's pooled key, so a page carries its own and a reused prefix's
// pages need nothing more.
//   blocks of QSA_POOL positions in order; a block's key is the mean of its members' raw keys (f16), RMS-normed and rotated to
//   its first member's position, stored f16. A row at position p sees the complete blocks [0, (p + 1) / 4) and always attends
//   its tail, the last (p + 1) % 4 positions; it scores the visible blocks with its indexer query (QSA_HEADS heads, each
//   RMS-normed and rotated to p): sum over heads of relu(q_h . k) / sqrt(QSA_KEY), and keeps the QSA_TOP highest (the lower
//   block on a tie). With QSA_TOP or fewer visible blocks every block is kept: the attention is dense (n_cells -1).
#pragma once

#include "s27_attn.cuh"

namespace fnx {

constexpr int Q4Q_POOL = 4, Q4Q_TOP = QSA_TOP_K / Q4Q_POOL, Q4Q_DIM = QSA_KEY;
constexpr int Q4Q_ROWS = QSA_HEADS * QSA_KEY + QSA_KEY;            // the projection's rows (kernels.cu qsa_proj): q heads, then k
constexpr int Q4Q_MAXSEL = Q4Q_TOP * Q4Q_POOL + Q4Q_POOL - 1;      // a row's most attended positions: its blocks and its tail
static_assert(S27_PP % Q4Q_POOL == 0 && QSA_TOP_K % Q4Q_POOL == 0 && Q4Q_DIM % 32 == 0 && NROT <= Q4Q_DIM,
              "a block never crosses a page; the indexer key is whole warps and holds the rotary");

__device__ __forceinline__ size_t q4q_raw(const int* pt, int slot, int p) {
    return (size_t) pt[p / S27_PP] * S27_PAGE + (size_t) slot * S27_SLOT + S27_QSA_RAW + (size_t) (p % S27_PP) * Q4Q_DIM;
}
// block j: positions 4j .. 4j + 3, all on the page of 4j
__device__ __forceinline__ size_t q4q_pooled(const int* pt, int slot, int j) {
    const int p = j * Q4Q_POOL;
    return (size_t) pt[p / S27_PP] * S27_PAGE + (size_t) slot * S27_SLOT + S27_QSA_POOLED + (size_t) ((p % S27_PP) / Q4Q_POOL) * Q4Q_DIM;
}

__device__ __forceinline__ float q4q_sum(float v, float* sh) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < Q4Q_DIM / 32; ++i) s += sh[i];
    __syncthreads();
    return s;
}

// v (one value a thread, Q4Q_DIM threads): RMS norm with w, then NEOX rotary on the first NROT dims at pos (qsa.cuh idx_norm_rope)
__device__ __forceinline__ float q4q_norm_rope(float v, const float* w, int pos, float eps, const Rope& rope, float* sh, float* buf) {
    const int i = threadIdx.x;
    const float ms = q4q_sum(v * v, sh) / (float) Q4Q_DIM;
    const float y = v * rsqrtf(ms + eps) * w[i];
    buf[i] = y;
    __syncthreads();
    float out = y;
    if (i < NROT) {
        const int k = i % (NROT / 2);
        const float theta = (float) rope_pos(rope, pos, k) * rope_unit_freq(rope, k, NROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= rope.mscale, cs *= rope.mscale;
        const float x0 = buf[k], x1 = buf[k + NROT / 2];
        out = i < NROT / 2 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    return out;
}

// block (row t, part): part < QSA_HEADS: the indexer query head normed and rotated into q; part QSA_HEADS: the raw key into
// the row's page
static __global__ void __launch_bounds__(Q4Q_DIM) k_q4q_prep(const float* __restrict__ y, const float* __restrict__ qn, __half* pool, int slot,
                                                         const int* pos0p, const int* pt0, LaneRows lr, const int* const* tabs, float eps,
                                                         Rope rope, float* __restrict__ q) {
    __shared__ float sh[Q4Q_DIM / 32];
    __shared__ float buf[Q4Q_DIM];
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, p = s27_row_pos(lr, pos0p, t);
    if (tabs) rope.tab = tabs[t];
    const float* yt = y + (size_t) t * Q4Q_ROWS;
    if (part < QSA_HEADS)
        q[(size_t) t * QSA_HEADS * Q4Q_DIM + part * Q4Q_DIM + i] = q4q_norm_rope(yt[part * Q4Q_DIM + i], qn, p, eps, rope, sh, buf);
    else
        pool[q4q_raw(s27_row_pt(lr, pt0, t), slot, p) + i] = __float2half_rn(yt[QSA_HEADS * Q4Q_DIM + i]);
}

// a row whose position completes a block pools it from its members' raw keys (k_q4q_prep stored this window's)
static __global__ void __launch_bounds__(Q4Q_DIM) k_q4q_pool(__half* pool, int slot, const int* pos0p, const int* pt0, LaneRows lr,
                                                         const int* const* tabs, const float* __restrict__ kn, float eps, Rope rope) {
    const int t = blockIdx.x, i = threadIdx.x, p = s27_row_pos(lr, pos0p, t);
    if ((p + 1) % Q4Q_POOL != 0) return;
    __shared__ float sh[Q4Q_DIM / 32];
    __shared__ float buf[Q4Q_DIM];
    if (tabs) rope.tab = tabs[t];
    const int* pt = s27_row_pt(lr, pt0, t);
    float v = 0.f;
#pragma unroll
    for (int m = 0; m < Q4Q_POOL; ++m) v += __half2float(pool[q4q_raw(pt, slot, p - (Q4Q_POOL - 1) + m) + i]);
    v *= 1.0f / (float) Q4Q_POOL;
    const int j = (p + 1) / Q4Q_POOL - 1;
    pool[q4q_pooled(pt, slot, j) + i] = __float2half_rn(q4q_norm_rope(v, kn, p - (Q4Q_POOL - 1), eps, rope, sh, buf));
}

// scores[t][j] for the visible blocks j of rows with more than Q4Q_TOP of them: a thread per block
static __global__ void __launch_bounds__(256) k_q4q_score(const float* __restrict__ q, const __half* __restrict__ pool, int slot,
                                                      const int* pos0p, const int* pt0, LaneRows lr, float* __restrict__ scores,
                                                      int max_pools) {
    const int t = blockIdx.y, p = s27_row_pos(lr, pos0p, t), nv = (p + 1) / Q4Q_POOL;
    if (nv <= Q4Q_TOP) return;
    __shared__ float qs[QSA_HEADS * Q4Q_DIM];
    for (int k = threadIdx.x; k < QSA_HEADS * Q4Q_DIM; k += blockDim.x) qs[k] = q[(size_t) t * QSA_HEADS * Q4Q_DIM + k];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nv) return;
    const uint4* kr = reinterpret_cast<const uint4*>(pool + q4q_pooled(s27_row_pt(lr, pt0, t), slot, j));
    float d[QSA_HEADS] = {};
#pragma unroll 4
    for (int c = 0; c < Q4Q_DIM / 8; ++c) {
        const uint4 u = kr[c];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 kv = __half22float2(h2[k]);
            const int dim = c * 8 + 2 * k;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) d[h] = fmaf(qs[h * Q4Q_DIM + dim], kv.x, fmaf(qs[h * Q4Q_DIM + dim + 1], kv.y, d[h]));
        }
    }
    const float w = rsqrtf((float) Q4Q_DIM);
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(d[h], 0.f) * w;
    scores[(size_t) t * max_pools + j] = s;
}

// row t's attended positions, ascending, into cells[t] (n_cells[t] of them), or n_cells[t] = -1 when every visible block is
// kept. A block per row: a radix select of the Q4Q_TOP-th highest score (scores >= 0: their bits order as unsigned), then the
// blocks above it and the first ties by index, then the tail (qsa.cuh k_idx_select with every block on every card)
constexpr int Q4Q_SEL_THREADS = 1024;
static __global__ void __launch_bounds__(Q4Q_SEL_THREADS) k_q4q_select(const float* __restrict__ scores, int* __restrict__ cells,
                                                                   int* __restrict__ n_cells, int max_pools, const int* pos0p, LaneRows lr) {
    const int t = blockIdx.x, tid = threadIdx.x, p = s27_row_pos(lr, pos0p, t), nv = (p + 1) / Q4Q_POOL, n_tail = (p + 1) % Q4Q_POOL;
    if (nv <= Q4Q_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = Q4Q_TOP;   // the want-th largest among keys matching prefix on mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += Q4Q_SEL_THREADS) hist[b] = 0;
        __syncthreads();
        // a warp's keys of one bin counted with one atomic (the scores share their high bits: one atomic a key would queue on
        // two or three bins)
        for (int j0 = 0; j0 < nv; j0 += Q4Q_SEL_THREADS) {
            const int j = j0 + tid;
            const unsigned k = j < nv ? key[j] : 0u;
            const bool in = j < nv && (k & mask) == prefix;
            const unsigned bin = in ? (k >> shift) & 255u : 256u;
#if FNX_HIP
            const unsigned peers = (unsigned) __match_any_sync(0xffffffffull, bin);   // HIP wants a 64-bit mask (wave32: the high half is empty)
#else
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
#endif
            if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
        }
        __syncthreads();
        if (tid == 0) {   // the highest bin b where the count from 255 down reaches want (bin 0 at the last)
            unsigned acc = 0;
            int b = 255;
            for (; b > 0; --b) {
                if (acc + hist[b] >= want) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned) b << shift);
            want_s = want - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix: the threshold key; the first `want` ties at it are kept. Contiguous chunks per thread
    const unsigned thr = prefix;
    const int chunk = (nv + Q4Q_SEL_THREADS - 1) / Q4Q_SEL_THREADS, j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_gt = 0, n_eq = 0;
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        n_gt += k > thr;
        n_eq += k == thr;
    }
    __shared__ int s_tk[Q4Q_SEL_THREADS], s_eq[Q4Q_SEL_THREADS];
    s_eq[tid] = n_eq;
    __syncthreads();
    for (int o = 1; o < Q4Q_SEL_THREADS; o <<= 1) {   // inclusive scan of the ties
        const int e = tid >= o ? s_eq[tid - o] : 0;
        __syncthreads();
        s_eq[tid] += e;
        __syncthreads();
    }
    const int eq_start = s_eq[tid] - n_eq;
    const int take_eq = max(0, min(n_eq, (int) want - eq_start));
    const int own = n_gt + take_eq;   // blocks of the chunk taken
    s_tk[tid] = own;
    __syncthreads();
    for (int o = 1; o < Q4Q_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_tk[tid - o] : 0;
        __syncthreads();
        s_tk[tid] += a;
        __syncthreads();
    }
    int out = s_tk[tid] - own;
    int* row = cells + (size_t) t * Q4Q_MAXSEL;
    int eq_before = eq_start;
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        bool take = k > thr;
        if (k == thr) take = eq_before++ < (int) want;
        if (take) {
#pragma unroll
            for (int m = 0; m < Q4Q_POOL; ++m) row[out * Q4Q_POOL + m] = j * Q4Q_POOL + m;
            ++out;
        }
    }
    if (tid == Q4Q_SEL_THREADS - 1) {   // the last chunk's thread: `out` is the selected-block count (Q4Q_TOP)
        int n = out * Q4Q_POOL;
        for (int m = 0; m < n_tail; ++m) row[n++] = p - n_tail + 1 + m;
        n_cells[t] = n;
    }
}

}  // namespace fnx
