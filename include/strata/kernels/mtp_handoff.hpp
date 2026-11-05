#pragma once
#include <cstdint>

namespace strata::kernels {
constexpr int kMtpTailRows = 16;
enum MtpTailError : uint32_t { MtpTailTimeout=1, MtpTailAbort=2, MtpTailInvalid=4 };
struct alignas(64) MtpTailStatus {
    uint32_t ready=0, verify_ready=0, copy_ready=0, abort=0, error=0;
    int32_t row=0;
};
struct MtpTailParams {
    int T=0, max_t=0, heads=0, vocab=0;
    int64_t position=0;
    int32_t proposed[kMtpTailRows] = {};
};
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_TAIL_HD __host__ __device__
#else
#define STRATA_TAIL_HD
#endif
// The host's greedy prefix comparison, integer-for-integer; output0 of the drafter precedes all teacher forcing.
STRATA_TAIL_HD inline int mtp_tail_row(const int32_t* proposed, const int32_t* picks, int T) {
    int a=0;
    while (a<T-1 && proposed[a+1]==picks[a]) ++a;
    return a;
}
#undef STRATA_TAIL_HD
void mtp_tail_prepare(const MtpTailParams& args, const int32_t* picks, int32_t* tokens, int32_t* steps,
                      int32_t* positions, int32_t* row, MtpTailStatus* status, void* stream);
// Transport only: exact bits when ready, zeros after an abort/timeout so failure-path math cannot consume half-written target rows.
void mtp_tail_copy(float* dst, const float* src, int64_t floats, MtpTailStatus* status, void* stream);
enum class MtpTailPoint { Verify, Copy, Round };
void mtp_tail_publish(MtpTailStatus* status, uint32_t generation, MtpTailPoint point, bool drop, void* stream);
void mtp_tail_wait(MtpTailStatus* status, uint32_t generation, MtpTailPoint point, uint64_t timeout_ns, void* stream);
}  // namespace strata::kernels
