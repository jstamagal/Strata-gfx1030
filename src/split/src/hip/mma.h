// HIP stand-in for CUDA's <mma.h>: nvcuda::wmma's 16x16x16 half / float fragments on the v_wmma_f32_16x16x16_f16 instruction (wave32).
// gfx12 (RDNA4: gfx1200, gfx1201), checked on an R9700 by results/gdn/GDN-A/micro/wmma12.cpp, src/prefill/gdn_wmma12.inc: A and B take 8 halves a lane,
// lane l holding row (A) or column (B) l & 15 and k = 8 * (l >> 4) + 0..7; the accumulator lane l holds column l & 15 and rows 8 * (l >> 4) + 0..7.
// gfx11 (RDNA3: gfx1100..1103, gfx115x; FNX_WMMA_GFX11, selected by the device pass's __GFX11__): A and B take all 16 k a lane (lanes l and l + 16 hold the same
// row or column l & 15), the accumulator lane l holds column l & 15 and rows 2 * i + (l >> 4) for i = 0..7, the builtin has no _gfx12 suffix. The gfx11 path
// has NOT been run on a card yet; hip/selftest.h checks it on the card before the engine may use it. Only what src/split uses is here.
// gfx103x (RDNA2: V620, RX 6000; FNX_MMA_SW, no WMMA instruction): gfx12's operand and accumulator layout, the product in software (fnx_mma_sw): the
// B column's other 8 k from lane l ^ 16, each A row from lanes m and m + 16 (ds_bpermute), v_dot2_f32_f16 pairs into the f32 sums. 64 dot2 a lane per
// 16 x 16 x 16 tile (no product computed twice) plus 68 shuffles. Only the prompt path (moe_mma, attention and QSA tiles) reaches it; decode never does.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#if defined(__GFX11__)
#define FNX_WMMA_GFX11 1
#else
#define FNX_WMMA_GFX11 0
#endif
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || defined(__gfx1034__) || \
    defined(__gfx1035__) || defined(__gfx1036__)
#define FNX_MMA_SW 1
#else
#define FNX_MMA_SW 0
#endif

namespace nvcuda {
namespace wmma {

struct row_major {};
struct col_major {};
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
enum layout_t { mem_row_major, mem_col_major };

typedef _Float16 fnx_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 fnx_h16 __attribute__((ext_vector_type(16)));
typedef float fnx_f8 __attribute__((ext_vector_type(8)));
#if FNX_WMMA_GFX11
typedef fnx_h16 fnx_hab;   // an A or B operand
constexpr int FNX_KPL = 16;   // k values a lane holds
#else
typedef fnx_h8 fnx_hab;
constexpr int FNX_KPL = 8;
#endif
// the operand's 16 (gfx11) or 8 (gfx12) k values of row/column m from p (16-byte aligned, consecutive halves)
__device__ __forceinline__ fnx_hab fnx_ld_ab(const __half* p) {
#if FNX_WMMA_GFX11
    const fnx_h8 lo = *reinterpret_cast<const fnx_h8*>(p), hi = *reinterpret_cast<const fnx_h8*>(p + 8);
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#else
    return *reinterpret_cast<const fnx_h8*>(p);
#endif
}

template <typename Use, int M, int N, int K, typename T, typename Layout = void> struct fragment;
template <typename L> struct fragment<matrix_a, 16, 16, 16, __half, L> { fnx_hab v; };
template <typename L> struct fragment<matrix_b, 16, 16, 16, __half, L> { fnx_hab v; };
template <> struct fragment<accumulator, 16, 16, 16, float, void> { fnx_f8 v; };

__device__ __forceinline__ int fnx_lane() { return threadIdx.x & 31; }

#if FNX_MMA_SW
typedef _Float16 fnx_h2 __attribute__((ext_vector_type(2)));
union fnx_u8 {   // 8 halves: 4 dwords for the shuffles, 4 pairs for dot2
    fnx_h8 h;
    int i[4];
    fnx_h2 p[4];
};
// d = a b + c in gfx12's layout (above): lane l holds column n = l & 15, rows 8 (l >> 4) + 0..7 of d, A row l & 15 and B column l & 15 at k 8 (l >> 4) + 0..7
__device__ __forceinline__ fnx_f8 fnx_mma_sw(const fnx_h8& a, const fnx_h8& b, const fnx_f8& c) {
    const int l = threadIdx.x & 31, lh = l >> 4;
    fnx_u8 ua, ub, bx;
    ua.h = a;
    ub.h = b;
#pragma unroll
    for (int q = 0; q < 4; ++q) bx.i[q] = __builtin_amdgcn_ds_bpermute((l ^ 16) << 2, ub.i[q]);
    const fnx_u8 b0 = lh ? bx : ub, b1 = lh ? ub : bx;   // column n at k 0..7, k 8..15
    fnx_f8 d = c;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = 8 * lh + i;
        fnx_u8 a0, a1;   // row m at k 0..7 (lane m), k 8..15 (lane m + 16)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0.i[q] = __builtin_amdgcn_ds_bpermute(m << 2, ua.i[q]);
            a1.i[q] = __builtin_amdgcn_ds_bpermute((m + 16) << 2, ua.i[q]);
        }
        float s = d[i];
#pragma unroll
        for (int q = 0; q < 4; ++q) s = __builtin_amdgcn_fdot2(a0.p[q], b0.p[q], s, false);
#pragma unroll
        for (int q = 0; q < 4; ++q) s = __builtin_amdgcn_fdot2(a1.p[q], b1.p[q], s, false);
        d[i] = s;
    }
    return d;
}
#endif

// A (16 x 16, M x K): row_major ptr[m * ldm + k], col_major ptr[k * ldm + m]
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_a, 16, 16, 16, __half, row_major>& f, const __half* p, unsigned ldm) {
    const int l = fnx_lane(), m = l & 15, k0 = FNX_WMMA_GFX11 ? 0 : 8 * (l >> 4);
    f.v = fnx_ld_ab(p + (size_t) m * ldm + k0);   // 16 bytes a vector, ldm a multiple of 8 (the sources keep that)
}
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_a, 16, 16, 16, __half, col_major>& f, const __half* p, unsigned ldm) {
    const int l = fnx_lane(), m = l & 15, k0 = FNX_WMMA_GFX11 ? 0 : 8 * (l >> 4);
#pragma unroll
    for (int i = 0; i < FNX_KPL; ++i) f.v[i] = (_Float16) __half2float(p[(size_t) (k0 + i) * ldm + m]);
}
// B (16 x 16, K x N): col_major ptr[n * ldm + k], row_major ptr[k * ldm + n]
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_b, 16, 16, 16, __half, col_major>& f, const __half* p, unsigned ldm) {
    const int l = fnx_lane(), n = l & 15, k0 = FNX_WMMA_GFX11 ? 0 : 8 * (l >> 4);
    f.v = fnx_ld_ab(p + (size_t) n * ldm + k0);
}
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_b, 16, 16, 16, __half, row_major>& f, const __half* p, unsigned ldm) {
    const int l = fnx_lane(), n = l & 15, k0 = FNX_WMMA_GFX11 ? 0 : 8 * (l >> 4);
#pragma unroll
    for (int i = 0; i < FNX_KPL; ++i) f.v[i] = (_Float16) __half2float(p[(size_t) (k0 + i) * ldm + n]);
}
__device__ __forceinline__ void fill_fragment(fragment<accumulator, 16, 16, 16, float>& f, float x) {
#pragma unroll
    for (int i = 0; i < 8; ++i) f.v[i] = x;
}
template <typename LA, typename LB>
__device__ __forceinline__ void mma_sync(fragment<accumulator, 16, 16, 16, float>& d, const fragment<matrix_a, 16, 16, 16, __half, LA>& a,
                                         const fragment<matrix_b, 16, 16, 16, __half, LB>& b,
                                         const fragment<accumulator, 16, 16, 16, float>& c) {
#if FNX_WMMA_GFX11
    d.v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.v, b.v, c.v);
#elif defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    d.v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a.v, b.v, c.v);
#elif FNX_MMA_SW
    d.v = fnx_mma_sw(a.v, b.v, c.v);
#else
    (void) a; (void) b; (void) c; (void) d;
    __builtin_trap();   // not a gfx11 / gfx12 / gfx103x device pass (the host pass compiles this branch only)
#endif
}
__device__ __forceinline__ void store_matrix_sync(float* p, const fragment<accumulator, 16, 16, 16, float>& f, unsigned ldm, layout_t layout) {
    const int l = fnx_lane(), n = l & 15;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = FNX_WMMA_GFX11 ? 2 * i + (l >> 4) : 8 * (l >> 4) + i;   // accumulator element i's row
        if (layout == mem_row_major) p[(size_t) r * ldm + n] = f.v[i];
        else p[(size_t) n * ldm + r] = f.v[i];
    }
}

}  // namespace wmma
}  // namespace nvcuda
