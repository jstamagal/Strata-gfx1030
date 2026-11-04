// src/kernels/cuda/mtp_experts.cu - see include/strata/kernels/mtp_experts.hpp.
#include "strata/kernels/mtp_experts.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int kMaxIds = 160;

// one thread does the bookkeeping (n <= 160): groups in first-appearance order, each group's entries in routing order
__global__ void split_plan_kernel(const int32_t* __restrict__ ids, int n, int k_per_tok, const int32_t* __restrict__ map,
                                  const uint8_t* lo_base, long long lo_blob, const uint8_t* hi_base, long long hi_blob,
                                  MtpPlan a, MtpPlan b) {
    if (threadIdx.x != 0) return;
    int gid[kMaxIds];
    int ng = 0;
    for (int j = 0; j < n; ++j) {
        const int e = ids[j];
        bool seen = false;
        for (int g = 0; g < ng; ++g) seen = seen || gid[g] == e;
        if (!seen) gid[ng++] = e;
    }
    int na = 0, nb = 0, ea = 0, eb = 0;
    for (int g = 0; g < ng; ++g) {
        const int e = gid[g];
        const int m = map[e];
        MtpPlan& p = m >= 0 ? a : b;
        int& gi = m >= 0 ? na : nb;
        int& ei = m >= 0 ? ea : eb;
        p.ptr[gi] = m >= 0 ? (unsigned long long) (lo_base + (size_t) m * (size_t) lo_blob)
                           : (unsigned long long) (hi_base + (size_t) (-m - 1) * (size_t) hi_blob);
        p.start[gi] = ei;
        for (int j = 0; j < n; ++j)
            if (ids[j] == e) {
                p.dst[ei] = j;
                p.tok[ei] = j / k_per_tok;
                ++ei;
            }
        ++gi;
    }
    a.start[na] = ea;
    b.start[nb] = eb;
    a.counts[0] = na; a.counts[1] = ea;
    b.counts[0] = nb; b.counts[1] = eb;
}

__global__ void capture_kernel(MtpCaptureSrc s, uint8_t* ring, uint32_t* counter, int slots, unsigned long long rec_bytes) {
    __shared__ uint32_t seq;
    if (threadIdx.x == 0) seq = *(volatile uint32_t*) counter;
    __syncthreads();
    uint8_t* r = ring + (size_t) (seq % (uint32_t) slots) * (size_t) rec_bytes;
    int32_t* hdr = (int32_t*) r;
    const int N = s.n_embd, HC = s.hc, K = s.k;
    if (threadIdx.x == 0) {
        hdr[0] = 0x4d545043;
        hdr[1] = 1;
        hdr[2] = (int32_t) seq;
        hdr[3] = s.step != nullptr ? s.step[0] : -1;
        hdr[4] = s.out_id != nullptr ? s.out_id[0] : -1;
        ((float*) hdr)[5] = s.prob != nullptr ? s.prob[0] : 0.0f;
        hdr[6] = K; hdr[7] = N; hdr[8] = HC;
        for (int i = 9; i < 16; ++i) hdr[i] = 0;
    }
    int32_t* ids = hdr + 16;
    float* w = (float*) (ids + K);
    float* mixed = w + K;
    float* R = mixed + N;
    float* inj = R + (size_t) HC * N;
    float* y = inj + HC;
    float* sample = y + N;
    for (int i = threadIdx.x; i < K; i += blockDim.x) { ids[i] = s.ids[i]; w[i] = s.w[i]; }
    for (int i = threadIdx.x; i < N; i += blockDim.x) { mixed[i] = s.mixed[i]; y[i] = s.y[i]; sample[i] = s.sample[i]; }
    for (int i = threadIdx.x; i < HC * N; i += blockDim.x) R[i] = s.R[i];
    for (int i = threadIdx.x; i < HC; i += blockDim.x) inj[i] = s.inj[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*) counter = seq + 1;
        __threadfence_system();
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void mtp_split_plan(const int32_t* ids, int n, int k_per_tok, const int32_t* map, const uint8_t* lo_base, int64_t lo_blob,
                    const uint8_t* hi_base, int64_t hi_blob, MtpPlan a, MtpPlan b, void* stream) {
    if (n < 1 || n > kMaxIds || k_per_tok < 1) throw std::runtime_error("mtp_split_plan: bad sizes");
    split_plan_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n, k_per_tok, map, lo_base, (long long) lo_blob, hi_base,
                                                           (long long) hi_blob, a, b);
    check("mtp_split_plan");
}

uint64_t mtp_capture_record_bytes(int n_embd, int hc, int k) {
    const uint64_t b = 64 + 8ull * (uint64_t) k + 4ull * ((uint64_t) n_embd * (3 + (uint64_t) hc) + (uint64_t) hc);
    return (b + 255) & ~255ull;
}

void mtp_capture_append(const MtpCaptureSrc& src, uint8_t* ring, uint32_t* counter, int slots, uint64_t rec_bytes,
                        void* stream) {
    capture_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(src, ring, counter, slots, (unsigned long long) rec_bytes);
    check("mtp_capture_append");
}

}  // namespace strata::kernels
