// STRATA_DP4A(a, b, c): the signed four-lane byte dot product with an int32 accumulator, for device code, plus strata_spin_pause().
//
//   STRATA_DP4A(a, b, c) == c + sum over k = 0..3 of (signed byte k of a) * (signed byte k of b), modulo 2^32.
//
// Where the hardware has the instruction (CUDA compute capability >= 6.1, and HIP through hip_compat) it is __dp4a.  Below 6.1 the
// same value is formed in registers: each operand byte is sign-extended, multiplied, and the four products are added to c.  The
// operands are plain values, so a and b may be the same register and c may share a register with either of them.
//
#pragma once

#include <cstdint>

#if defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>   // the HIP compat layer: __dp4a, __nanosleep
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 610)

// Software form for sm_60 and older: four chained PTX `vmad` instructions, one per byte lane.  vmad with the .s32 types and a byte
// selector (.b0 .. .b3) sign-extends the selected bytes of both sources, multiplies, and adds the third operand modulo 2^32 (no .sat).
// Each lane is its own single-instruction asm statement, so an output register may share a register with any input without harm.
__device__ __forceinline__ int strata_dp4a(const int a, const int b, const int c) {
    int r;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    asm("vmad.s32.s32.s32 %0, %1.b1, %2.b1, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b2, %2.b2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b3, %2.b3, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    return r;
}
#define STRATA_DP4A(a, b, c) strata_dp4a((a), (b), (c))

#else

#define STRATA_DP4A(a, b, c) __dp4a((a), (b), (c))

#endif

#ifdef STRATA_RDNA2_DOT_Z
[[maybe_unused]] static constexpr int strata_rdna2_dot_z_build = STRATA_RDNA2_DOT_Z;
#else
[[maybe_unused]] static constexpr bool strata_rdna2_dot_z_build = false;
#endif
// Owner dfb9b770b / a508a95b9 / 4d623c1f6: a literal-zero VOP3P chain head
// avoids v_mov_b32 0 + v_dot4c on gfx103x. Source-scoped build controls let the
// expert, dense/rowset, head and attention schedules be measured independently.
// Nonzero links, other HIP architectures and CUDA retain their original dot.
__device__ __forceinline__ int strata_dp4a_z(int a, int b, int c) {
#if defined(STRATA_RDNA2_DOT_Z) && defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    if (__builtin_constant_p(c) && c == 0) {
#if STRATA_RDNA2_DOT_Z == 2
        // A zero head is a sum of only four signed-byte products, |sum| <= 65536:
        // clamp cannot change it, and forces VOP3P while preserving compiler latency knowledge.
        return __builtin_amdgcn_sdot4(a, b, 0, true);
#else
        asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(c) : "v"(a), "v"(b));
        return c;
#endif
    }
#endif
    return STRATA_DP4A(a, b, c);
}
#if defined(STRATA_RDNA2_DOT_Z)
#undef STRATA_DP4A
#define STRATA_DP4A(a, b, c) strata_dp4a_z((a), (b), (c))
#endif

// Two integer forms that the AMDGPU backend compiles to v_mul_lo_u32, which runs at quarter rate on gfx10 (RDNA2):
//
//   * a per-byte mask: one bit per byte (b has bits only at 0x01010101) to 0x00 / 0xFF bytes.  (b << 8) - b and
//     b * 255 both fold to a 32-bit multiply.  v_perm_b32 with selector byte 12 + bit gives 0x00 (12) or 0xFF
//     (13) per byte - the same bits in one full-rate instruction.
//   * a byte broadcast: v * 0x01010101 for an 8-bit v.  v_perm_b32 with selector 0 copies byte 0 to all four.
//   * a scale multiply where both operands fit in 24 signed bits and the product fits in 32 (a q8 dot sum times a
//     6-bit K-quant scale): __mul24 is v_mul_i32_i24, full rate, the same integer.
//
// Only the HIP device pass takes the new forms; CUDA and the host pass keep the original expressions, so their
// code is unchanged.  Same integers everywhere, so the outputs are bitwise the old ones.
#if defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ uint32_t strata_bytemask(uint32_t b) { return __builtin_amdgcn_perm(0u, 0u, 0x0C0C0C0Cu + b); }
__device__ __forceinline__ uint32_t strata_bytebcast(uint32_t v) { return __builtin_amdgcn_perm(v, v, 0u); }
__device__ __forceinline__ int strata_smul(int a, int b) { return __mul24(a, b); }
#else
__device__ __forceinline__ uint32_t strata_bytemask(uint32_t b) { return (b << 8) - b; }
__device__ __forceinline__ uint32_t strata_bytebcast(uint32_t v) { return v * 0x01010101u; }
__device__ __forceinline__ int strata_smul(int a, int b) { return a * b; }
#endif

// Yield the thread while a flag is polled.  Below compute capability 7.0 there is no sleep instruction and a plain spin is correct.
__device__ __forceinline__ void strata_spin_pause() {
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700))
    __nanosleep(100);   // every target but CUDA below 7.0 (HIP's compat layer has __nanosleep too)
#endif
}
