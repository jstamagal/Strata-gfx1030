#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::core {

// Keep host row packing out of HIP's rectangular-copy staging path. Only the final linear span crosses the bus;
// in particular, a packed pad-0 matrix uses the original cudaMemcpy path. Device-only scratch copies stay pitched.
inline cudaError_t hc_upload_rows(void* dst, size_t pitch, const void* src, size_t row_bytes, size_t rows,
                                  uint8_t gap = 0) {
    if (pitch == row_bytes) return cudaMemcpy(dst, src, row_bytes * rows, cudaMemcpyHostToDevice);
    std::vector<uint8_t> image(pitch * rows, gap);
    for (size_t r = 0; r < rows; ++r)
        std::memcpy(image.data() + r * pitch, (const uint8_t*) src + r * row_bytes, row_bytes);
    return cudaMemcpy(dst, image.data(), image.size(), cudaMemcpyHostToDevice);
}

inline cudaError_t hc_download_rows(void* dst, const void* src, size_t row_bytes, size_t rows, size_t pitch) {
    if (pitch == row_bytes) return cudaMemcpy(dst, src, row_bytes * rows, cudaMemcpyDeviceToHost);
    std::vector<uint8_t> image(pitch * rows);
    const cudaError_t e = cudaMemcpy(image.data(), src, image.size(), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) return e;
    for (size_t r = 0; r < rows; ++r)
        std::memcpy((uint8_t*) dst + r * row_bytes, image.data() + r * pitch, row_bytes);
    return cudaSuccess;
}

}  // namespace strata::core
