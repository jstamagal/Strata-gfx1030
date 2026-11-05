#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(STRATA_USE_HIP) && defined(__linux__)
#include <cerrno>
#include <unistd.h>
#endif

namespace strata::platform {

// Experimental Linux HIP policy, verified against ROCm 10.3.0a20261023.
// "Immune" means no SVM/USERPTR invalidation for these host buffers. KFD GTT
// BOs still have a TTM eviction fence; this is not a guarantee against TTM,
// GPU resets, or another library explicitly registering ordinary host memory.
inline bool host_immune() {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    static const bool on = [] {
        const char* e = std::getenv("STRATA_HOST_IMMUNE");
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
#else
    return false;
#endif
}

// Allocator switches do not disable SVM registration: hsakmt_fmm_register_memory
// tries the SVM API independently. Disable that API as well. Start a fresh image
// with the policy in its environment, rather than trusting that no DSO / HIP
// registration constructor has cached settings before main. No GPU calls here.
inline bool host_immune_bootstrap(char* const argv[]) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (!host_immune()) return true;
    char threshold[32];
    // ROCclr's threshold is a size_t in MiB. XFER_SIZE=0 is clamped upward,
    // not a request to disable registration of pageable transfer buffers.
    std::snprintf(threshold, sizeof threshold, "%llu",
                  (unsigned long long) (std::numeric_limits<size_t>::max() >> 20));
    const char* keys[] = {"HSA_USE_SVM", "HSA_USERPTR_FOR_PAGED_MEM", "HSA_SVM_FOR_PAGED_MEM",
                          "GPU_PINNED_MIN_XFER_SIZE"};
    const char* values[] = {"0", "0", "0", threshold};
    bool restart = false;
    for (size_t i = 0; i < 4; ++i) {
        const char* old = std::getenv(keys[i]);
        if (old && std::strcmp(old, values[i]) == 0) continue;
        if (setenv(keys[i], values[i], 1) != 0) {
            std::fprintf(stderr, "strata: STRATA_HOST_IMMUNE: cannot set %s\n", keys[i]);
            return false;
        }
        restart = true;
    }
    if (restart) {
        std::fprintf(stderr, "strata: STRATA_HOST_IMMUNE: re-exec with GTT policy before HIP/DSO initialization\n");
        execv("/proc/self/exe", argv);
        std::fprintf(stderr, "strata: STRATA_HOST_IMMUNE: re-exec failed: %s\n", std::strerror(errno));
        return false;
    }
    std::fprintf(stderr, "strata: STRATA_HOST_IMMUNE=1: host allocations use GTT; SVM API disabled; "
                         "pageable conversation buffers use explicit GTT staging; other linear copies use "
                         "ROCclr staging; explicit host registration disabled; TTM eviction remains possible\n");
#else
    (void) argv;
#endif
    return true;
}
} // namespace strata::platform
