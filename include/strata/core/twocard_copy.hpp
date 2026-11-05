#pragma once
// Only known same-device, disjoint FP32 residual buffers use this helper. No peer, host, or GDN-state copies.
#include <cuda_runtime.h>
#include "strata/kernels/elementwise.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace strata::core {
enum class LocalCopySite { MtpSource, VerifySource, DraftKv };
inline bool twocard_audit() {
    static const bool on = [] { const char* e = std::getenv("STRATA_TWOCARD_AUDIT"); return e && std::atoi(e) != 0; }();
    return on;
}
template<LocalCopySite Site> const char* local_copy_flag() {
    if constexpr (Site == LocalCopySite::MtpSource) return "STRATA_MTP_SOURCE_COPY_KERNEL";
    if constexpr (Site == LocalCopySite::VerifySource) return "STRATA_VERIFY_SOURCE_COPY_KERNEL";
    return "STRATA_DRAFT_KV_COPY_KERNEL";
}
template<LocalCopySite Site> bool local_copy_enabled() {
    static const bool on = [] { const char* e = std::getenv(local_copy_flag<Site>()); return e && std::atoi(e) != 0; }();
    return on;
}
template<LocalCopySite Site>
inline cudaError_t copy_local_f32(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    const bool kernel = local_copy_enabled<Site>() && n > 0 && (n & 3) == 0 &&
                        ((uintptr_t) dst & 15) == 0 && ((uintptr_t) src & 15) == 0;
    if (twocard_audit()) {
        static std::mutex mu;
        static std::set<std::pair<int64_t, bool>> seen;
        std::lock_guard<std::mutex> lock(mu);
        if (seen.emplace(n, kernel).second)
            std::fprintf(stderr, "twocard copy: flag=%s floats=%lld kernel=%d\n", local_copy_flag<Site>(), (long long) n, (int) kernel);
    }
    if (!kernel) return cudaMemcpyAsync(dst, src, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    // Existing vector copy: a load and store, with no conversion or arithmetic. Its stream is unchanged.
    strata::kernels::copy_from_mapped(dst, src, n, stream);
    return cudaSuccess;   // copy_from_mapped checks its launch and throws on failure, as its other callers do
}
// Optional correlated CPU/GPU trace for Phase 2. No rendezvous or device spin is introduced without that evidence.
inline void twocard_mark(const char* event, int seq = 0, int a = 0, int b = 0) {
#if defined(__linux__)
    using Mark = void (*)(const char*);
    static Mark mark = []() -> Mark {
        const char* e = std::getenv("STRATA_TWOCARD_ROCTX");
        if (!e || std::atoi(e) == 0) return nullptr;
        void* lib = dlopen("librocprofiler-sdk-roctx.so", RTLD_NOW | RTLD_LOCAL);
        Mark fn = lib ? reinterpret_cast<Mark>(dlsym(lib, "roctxMarkA")) : nullptr;
        if (!fn) {
            const char* why = dlerror();
            std::fprintf(stderr, "twocard trace: ROCTX markers unavailable: %s\n", why ? why : "no marker symbol");
        }
        return fn;   // the library and its profiler hooks stay live until process exit
    }();
    if (!mark) return;
    char text[96];
    std::snprintf(text, sizeof text, "twocard:%s:%d:%d:%d", event, seq, a, b);
    mark(text);
#else
    (void) event; (void) seq; (void) a; (void) b;
#endif
}
inline void twocard_graph_miss(const void* owner, const char* kind, int shape, int variant = 0) {
    if (twocard_audit())
        std::fprintf(stderr, "twocard graph: capture owner=%p kind=%s shape=%d variant=%d\n", owner, kind, shape, variant);
}
}  // namespace strata::core
