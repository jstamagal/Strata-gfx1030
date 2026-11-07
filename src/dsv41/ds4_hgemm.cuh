// src/dsv41/ds4_hgemm.cuh - the chunked prompt's dense GEMMs as rocBLAS FP16 in / FP16 out on RDNA2 (gfx103x).
//
// rocBLAS on gfx1030 has tuned kernels for FP16 -> FP16 ("HH") only; FP16 in / FP32 out ("HS", the library call
// gemm() makes) runs a fallback tile at 5.6-9 TFLOPS.  HH at the best of rocBLAS's own solutions for the shape runs at
// 19-36 TFLOPS on a V620 at the pack's shapes (REPORT.md of lane dsv41-mm); rocBLAS's default HH pick is far from that
// on several of them (wq_b at 256 rows: 4.1 TFLOPS), so a solution table picks the kernel per shape and row bucket.
// The FP16 result lands at the start of each FP32 row of y (ldc = 2 ldy halves) and is widened there in place.
// Output-changing: every output is rounded to FP16 once (<= 2^-11 relative) before it is widened.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::ds4::hgemm {

/// Whether device `dev`'s chunk GEMMs take this route: DS4_RDNA2_GEMM unset = gfx103x devices, 0 / hs = none (the
/// library's FP16 in / FP32 out call), all = every AMD device.  False on CUDA builds.
bool on(int dev);

/// y[r * ldy + c] = sum_k x[r * ldx + k] * W[c * k + k'] for r < rows, c < n (W [n][k] FP16, x FP16, y FP32, beta 0),
/// on stream s through the handle in *slot (created on first use, one per device stream).  False: not taken, nothing
/// written (the caller runs its own GEMM).
bool run(void** slot, int dev, const uint16_t* W, int n, int k, const uint16_t* x, int ldx, int rows, float* y, int ldy,
         cudaStream_t s);

/// Frees the handle run() made in slot (none: nothing), on the current device.
void release(void*& slot);

/// DS4_F16_RANGE=1: the largest |output| and the outputs past 65504 (or not finite) since the last call, on device
/// dev; printed by the caller.  False when the counters are off.
bool range(int dev, float& max_abs, unsigned long long& over, unsigned long long& calls);

}  // namespace strata::ds4::hgemm
