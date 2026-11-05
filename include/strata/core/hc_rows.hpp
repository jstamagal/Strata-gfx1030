#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>

namespace strata::core {

// One allocation per host thread/device, alive across all HC fixtures and weight uploads. Pageable input/output
// is touched only by memcpy on the CPU. The sole HIP host endpoint is owned hipHostMalloc storage, never an SVM
// registration of a vector. Every <=1 MiB chunk completes on its stream before the storage is read/reused/freed.
class HcHostStaging {
public:
    static constexpr size_t chunk_bytes = 1u << 20;
    static constexpr size_t guard_bytes = 256;
    explicit HcHostStaging(int device) : device_(device) {}
    HcHostStaging(const HcHostStaging&) = delete;
    HcHostStaging& operator=(const HcHostStaging&) = delete;
    ~HcHostStaging() {
        if (!allocation_) return;
        int old = 0;
        if (cudaGetDevice(&old) != cudaSuccess || cudaSetDevice(device_) != cudaSuccess) return;
        // A failed synchronization must not turn into reuse/free of an in-flight DMA endpoint.
        if (!pending_ || cudaDeviceSynchronize() == cudaSuccess) (void) cudaFreeHost(allocation_);
        (void) cudaSetDevice(old);
    }

    cudaError_t copy(void* device, void* host, size_t row_bytes, size_t rows, size_t pitch,
                     bool upload, uint8_t gap, cudaStream_t stream) {
        if (pitch < row_bytes || (rows && pitch > std::numeric_limits<size_t>::max() / rows))
            return cudaErrorInvalidValue;
        if (!rows || !row_bytes) return cudaSuccess;
        if (!device || !host || pending_) return cudaErrorInvalidValue;
        cudaError_t e = init();
        if (e != cudaSuccess) return e;
        const size_t total = pitch * rows;
        for (size_t off = 0; off < total;) {
            const size_t n = std::min(chunk_bytes, total - off);
            if (checked() && (e = validate(n)) != cudaSuccess) return e;
            if (upload) {
                if (pitch == row_bytes) std::memcpy(pinned_, (const uint8_t*) host + off, n);
                else {
                    std::memset(pinned_, gap, n);
                    rows_in_chunk(host, row_bytes, pitch, off, n, true);
                }
            }
            // No ordinary host pointer is passed to either call, including pad 0 and short tail chunks.
            e = upload ? cudaMemcpyAsync((uint8_t*) device + off, pinned_, n, cudaMemcpyHostToDevice, stream)
                       : cudaMemcpyAsync(pinned_, (const uint8_t*) device + off, n, cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess) return e;
            pending_ = true;
            e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) return e;
            pending_ = false;
            if (checked() && (e = validate(n)) != cudaSuccess) return e;
            if (!upload) {
                if (pitch == row_bytes) std::memcpy((uint8_t*) host + off, pinned_, n);
                else rows_in_chunk(host, row_bytes, pitch, off, n, false);
            }
            off += n;
        }
        return cudaSuccess;
    }

private:
    int device_;
    uint8_t* allocation_ = nullptr;
    uint8_t* pinned_ = nullptr;
    bool pending_ = false;
    cudaError_t init_status_ = cudaSuccess;
    static bool checked() {
        const char* v = std::getenv("STRATA_HC_PIN_CHECK");
        return v && v[0] == '1';
    }
    cudaError_t pointer_is_pinned(const void* p) const {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
        hipPointerAttribute_t a{};
        const cudaError_t e = hipPointerGetAttributes(&a, p);
        const bool host = e == cudaSuccess && a.type == hipMemoryTypeHost && !a.isManaged;
#else
        cudaPointerAttributes a{};
        const cudaError_t e = cudaPointerGetAttributes(&a, p);
        const bool host = e == cudaSuccess && a.type == cudaMemoryTypeHost;
#endif
        if (!host) {
            std::fprintf(stderr, "HC_PIN_CHECK FAIL CUDA%d: HIP host endpoint %p is not pinned host memory\n", device_, p);
            return e == cudaSuccess ? cudaErrorInvalidValue : e;
        }
        return cudaSuccess;
    }
    cudaError_t validate(size_t n) const {
        cudaError_t e = pointer_is_pinned(pinned_);
        if (e != cudaSuccess) return e;
        e = pointer_is_pinned(pinned_ + n - 1);
        if (e != cudaSuccess) return e;
        for (size_t i = 0; i < guard_bytes; ++i) {
            if (allocation_[i] != 0x6d || pinned_[chunk_bytes + i] != 0x6d) {
                std::fprintf(stderr, "HC_PIN_CHECK FAIL CUDA%d: pinned staging canary damaged\n", device_);
                return cudaErrorInvalidValue;
            }
        }
        return cudaSuccess;
    }
    cudaError_t init() {
        if (allocation_) return init_status_;
        cudaError_t e = cudaHostAlloc((void**) &allocation_, chunk_bytes + 2 * guard_bytes, cudaHostAllocPortable);
        if (e != cudaSuccess) return e;   // no pageable fallback
        pinned_ = allocation_ + guard_bytes;
        std::memset(allocation_, 0x6d, guard_bytes);
        std::memset(pinned_ + chunk_bytes, 0x6d, guard_bytes);
        e = validate(chunk_bytes);
        init_status_ = e;
        if (e != cudaSuccess) return e;
        std::fprintf(stderr, "HC_PINNED_TRANSFERS CUDA%d: pinned_host_bytes=%zu max_copy_bytes=%zu check=%d stream_completed_before_reuse\n",
                     device_, chunk_bytes + 2 * guard_bytes, chunk_bytes, (int) checked());
        return cudaSuccess;
    }
    void rows_in_chunk(void* host, size_t row_bytes, size_t pitch, size_t off, size_t n, bool upload) {
        for (size_t i = 0; i < n;) {
            const size_t r = (off + i) / pitch, col = (off + i) % pitch;
            const size_t count = std::min(n - i, (col < row_bytes ? row_bytes : pitch) - col);
            if (col < row_bytes) {
                auto* h = (uint8_t*) host + r * row_bytes + col;
                if (upload) std::memcpy(pinned_ + i, h, count);
                else std::memcpy(h, pinned_ + i, count);
            }
            i += count;
        }
    }
};

inline cudaError_t hc_staged_copy(void* device, void* host, size_t row_bytes, size_t rows, size_t pitch,
                                  bool upload, uint8_t gap, cudaStream_t stream) {
    int dev = 0;
    const cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    static thread_local std::map<int, std::unique_ptr<HcHostStaging>> stages;
    auto& stage = stages[dev];
    if (!stage) stage = std::make_unique<HcHostStaging>(dev);
    return stage->copy(device, host, row_bytes, rows, pitch, upload, gap, stream);
}
inline cudaError_t hc_host_upload(void* device, const void* host, size_t bytes, cudaStream_t stream = nullptr) {
    return hc_staged_copy(device, const_cast<void*>(host), bytes, 1, bytes, true, 0, stream);
}
inline cudaError_t hc_host_download(void* host, const void* device, size_t bytes, cudaStream_t stream = nullptr) {
    return hc_staged_copy(const_cast<void*>(device), host, bytes, 1, bytes, false, 0, stream);
}
inline cudaError_t hc_upload_rows(void* dst, size_t pitch, const void* src, size_t row_bytes, size_t rows,
                                  uint8_t gap = 0, cudaStream_t stream = nullptr) {
    return hc_staged_copy(dst, const_cast<void*>(src), row_bytes, rows, pitch, true, gap, stream);
}
inline cudaError_t hc_download_rows(void* dst, const void* src, size_t row_bytes, size_t rows, size_t pitch,
                                    cudaStream_t stream = nullptr) {
    return hc_staged_copy(const_cast<void*>(src), dst, row_bytes, rows, pitch, false, 0, stream);
}

}  // namespace strata::core
