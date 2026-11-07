// join_bench: the cost of one tensor-parallel join (an all-reduce of T rows of N floats) between two AMD cards, the way the split
// engines do it, measured as joins back to back on both cards.
//
//   join_bench [N=5120] [T=1] [iters=2000]
//
// Transports (every one: each card's addend in, the same sum out on both cards, rank order 0 + 1 so the bits agree):
//   host-ll32   one hop: card g stores its row as LL words (fp32 value | tag << 32) into ITS OWN mapped host mailbox, then polls the
//               peer's host mailbox word by word until each word carries this join's tag (sFNX's word format, q36's one-hop shape)
//   host-ll16   the same with two fp16 values a word (sFNX's default ring words: half the bytes, fp16 rounding)
//   host-ring16 sFNX's two-card ring (kernels.cu k_ring, fp16 pairs): reduce-scatter hop then all-gather hop, both through host memory
//   peer-ll32   one hop into the PEER's device memory (fine-grained, or uncached with JOIN_UNCACHED=1): card g stores into card 1-g's
//               mailbox, polls its own (local) one; needs hipDeviceEnablePeerAccess
// A "join" is one kernel launch a card (one block per 256 values), launched back to back on each card's stream, so launch cost is in
// the number as it is in an eager engine (a captured graph hides part of it). Reports us per join (wall, both cards), and an empty-kernel
// baseline on the same streams.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        hipError_t e_ = (x);                                                                               \
        if (e_ != hipSuccess) {                                                                            \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));         \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

typedef unsigned long long u64;

// volatile 64-bit words, as sFNX's rings move them (s27_ring3.cuh r3_put / r3_take); JOIN_ATOMIC=1 builds the system-scope atomic forms
#ifdef JOIN_ATOMIC
__device__ __forceinline__ u64 ld_sys(const u64* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ void st_sys(u64* p, u64 v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
#else
__device__ __forceinline__ u64 ld_sys(const u64* p) { return *(const volatile u64*) p; }
__device__ __forceinline__ void st_sys(u64* p, u64 v) { *(volatile u64*) p = v; }
#endif
// a poll gives up after this many clock64 ticks (and sets err): a join that never completes shows as err, not as a hang
#define JOIN_SPIN 200000000LL

// one hop, fp32 LL words. mine: this card's mailbox (host or the peer's device memory: where the PEER reads), theirs: where this card reads
__global__ void k_ll32(const float* x, float* out, int n, u64* mine, const u64* theirs, unsigned tag, int rank, unsigned* err) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    st_sys(mine + i, (u64) __float_as_uint(v) | ((u64) tag << 32));
    u64 w;
    long long t0 = clock64();
    while ((unsigned) ((w = ld_sys(theirs + i)) >> 32) != tag) {
        if (clock64() - t0 > JOIN_SPIN) { atomicOr(err, 1u); break; }
    }
    const float p = __uint_as_float((unsigned) w);
    out[i] = rank == 0 ? v + p : p + v;
}
// one hop, two fp16 values a word
__global__ void k_ll16(const float* x, float* out, int n2, u64* mine, const u64* theirs, unsigned tag, int rank, unsigned* err) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const float2 v = reinterpret_cast<const float2*>(x)[i];
    const __half2 h = __floats2half2_rn(v.x, v.y);
    st_sys(mine + i, (u64) *reinterpret_cast<const unsigned*>(&h) | ((u64) tag << 32));
    u64 w;
    long long t0 = clock64();
    while ((unsigned) ((w = ld_sys(theirs + i)) >> 32) != tag) {
        if (clock64() - t0 > JOIN_SPIN) { atomicOr(err, 1u); break; }
    }
    const unsigned lo = (unsigned) w;
    const float2 p = __half22float2(*reinterpret_cast<const __half2*>(&lo));
    const float2 hv = __half22float2(h);   // both cards add the two rounded addends
    reinterpret_cast<float2*>(out)[i] = rank == 0 ? make_float2(hv.x + p.x, hv.y + p.y) : make_float2(p.x + hv.x, p.y + hv.y);
}
// the two-card ring of k_ring (fp16 pairs): hop 1 sends my part of chunk g to the peer (who finishes it), hop 2 sends the chunk I finished
// back. in_*: receive slots of the reduce hop, ag_*: gathered rows; mine/theirs as above (the peer's buffers are the ones I store into)
__global__ void k_ring16(const float* x, float* out, int n2, u64* peer_in, const u64* my_in, u64* peer_ag, const u64* my_ag, unsigned tag,
                         int rank, unsigned* err) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int half = n2 / 2;
    if (i >= half) return;
    auto take = [&](const u64* p) {
        u64 w;
        long long t0 = clock64();
        while ((unsigned) ((w = ld_sys(p)) >> 32) != tag) {
            if (clock64() - t0 > JOIN_SPIN) { atomicOr(err, 1u); break; }
        }
        const unsigned lo = (unsigned) w;
        return __half22float2(*reinterpret_cast<const __half2*>(&lo));
    };
    auto put = [&](u64* p, float2 v) {
        const __half2 h = __floats2half2_rn(v.x, v.y);
        st_sys(p, (u64) *reinterpret_cast<const unsigned*>(&h) | ((u64) tag << 32));
    };
    const float2* x2 = reinterpret_cast<const float2*>(x);
    // chunk g = rank (pairs [g half, (g+1) half)): mine goes to the peer, who owns finishing chunk g... in k_ring card g sends chunk g to g+1
    const int send_c = rank, fin_c = 1 - rank;
    put(peer_in + i, x2[send_c * half + i]);
    const float2 a = take(my_in + i), mx = x2[fin_c * half + i];
    const float2 s = make_float2(a.x + mx.x, a.y + mx.y);
    const __half2 hs = __floats2half2_rn(s.x, s.y);
    put(peer_ag + fin_c * half + i, s);
    float2* o2 = reinterpret_cast<float2*>(out);
    o2[fin_c * half + i] = __half22float2(hs);
    o2[send_c * half + i] = take(my_ag + send_c * half + i);
}
__global__ void k_empty() {}

struct Card {
    int dev;
    hipStream_t st;
    float *x, *out;
    unsigned* err;
};

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 5120, T = argc > 2 ? std::atoi(argv[2]) : 1, iters = argc > 3 ? std::atoi(argv[3]) : 2000;
    const int n = N * T;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // a line at a time into a log
    int ndev = 0;
    CK(hipGetDeviceCount(&ndev));
    if (ndev < 2) { std::fprintf(stderr, "join_bench: needs two cards, %d visible\n", ndev); return 2; }
    int can01 = 0, can10 = 0;
    CK(hipDeviceCanAccessPeer(&can01, 0, 1));
    CK(hipDeviceCanAccessPeer(&can10, 1, 0));
    hipDeviceProp_t pr[2];
    for (int d = 0; d < 2; ++d) CK(hipGetDeviceProperties(&pr[d], d));
    std::printf("cards: 0 %s %s, 1 %s %s; peer access 0->1 %d, 1->0 %d; N %d, T %d, %d joins a run\n", pr[0].name, pr[0].gcnArchName, pr[1].name,
                pr[1].gcnArchName, can01, can10, N, T, iters);
    Card c[2];
    for (int d = 0; d < 2; ++d) {
        CK(hipSetDevice(d));
        c[d].dev = d;
        CK(hipStreamCreateWithFlags(&c[d].st, hipStreamNonBlocking));
        CK(hipMalloc(&c[d].x, n * 4));
        CK(hipMalloc(&c[d].out, n * 4));
        CK(hipMalloc(&c[d].err, 4));
        CK(hipMemset(c[d].err, 0, 4));
        std::vector<float> h(n);
        for (int i = 0; i < n; ++i) h[i] = (float) ((i * 7 + d * 3) % 64) / 16.f - 2.f;
        CK(hipMemcpy(c[d].x, h.data(), n * 4, hipMemcpyHostToDevice));
    }
    // host mailboxes: [card][2 sets][n] words, mapped, portable
    u64* hbox[2];
    for (int d = 0; d < 2; ++d) {
        CK(hipHostMalloc(&hbox[d], (size_t) 2 * n * 8, hipHostMallocPortable | hipHostMallocMapped));
        std::memset(hbox[d], 0, (size_t) 2 * n * 8);
    }
    u64* hag[2];
    for (int d = 0; d < 2; ++d) {
        CK(hipHostMalloc(&hag[d], (size_t) 2 * n * 8, hipHostMallocPortable | hipHostMallocMapped));
        std::memset(hag[d], 0, (size_t) 2 * n * 8);
    }
    auto devp = [](void* h) {
        void* p = nullptr;
        CK(hipHostGetDevicePointer(&p, h, 0));
        return (u64*) p;
    };
    // peer mailboxes: on card d, written by the other
    u64* pbox[2] = {nullptr, nullptr};
    const bool peer = can01 && can10;
    const bool uncached = std::getenv("JOIN_UNCACHED") && std::atoi(std::getenv("JOIN_UNCACHED"));
    if (peer) {
        for (int d = 0; d < 2; ++d) {
            CK(hipSetDevice(d));
            const hipError_t pe = hipDeviceEnablePeerAccess(1 - d, 0);
            if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) CK(pe);
            (void) hipGetLastError();
            CK(hipExtMallocWithFlags((void**) &pbox[d], (size_t) 2 * n * 8, uncached ? hipDeviceMallocUncached : hipDeviceMallocFinegrained));
            CK(hipMemset(pbox[d], 0, (size_t) 2 * n * 8));
        }
    }
    for (int d = 0; d < 2; ++d) { CK(hipSetDevice(d)); CK(hipDeviceSynchronize()); }
    unsigned tag = 1;
    auto run = [&](const char* name, auto&& launch) {
        // warm up, then time `iters` joins; both cards' streams launched by one host thread each
        auto go = [&](int count) {
            const unsigned t0 = tag;
            std::thread th[2];
            for (int d = 0; d < 2; ++d)
                th[d] = std::thread([&, d] {
                    CK(hipSetDevice(d));
                    for (int k = 0; k < count; ++k) launch(d, t0 + (unsigned) k);
                    CK(hipStreamSynchronize(c[d].st));
                });
            for (auto& t : th) t.join();
            tag += (unsigned) count;
        };
        go(50);
        {   // the warm-up's joins timed out: the transport does not work here, skip its timed run
            unsigned e0 = 0, e1 = 0;
            CK(hipSetDevice(0)); CK(hipMemcpy(&e0, c[0].err, 4, hipMemcpyDeviceToHost));
            CK(hipSetDevice(1)); CK(hipMemcpy(&e1, c[1].err, 4, hipMemcpyDeviceToHost));
            if (e0 || e1) {
                std::printf("%-12s polls timed out in the warm-up (err %u %u): skipped\n", name, e0, e1);
                for (int d = 0; d < 2; ++d) { CK(hipSetDevice(d)); CK(hipMemset(c[d].err, 0, 4)); }
                return;
            }
        }
        const auto a = std::chrono::steady_clock::now();
        go(iters);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / iters;
        unsigned e[2];
        for (int d = 0; d < 2; ++d) {
            CK(hipSetDevice(d));
            CK(hipMemcpy(&e[d], c[d].err, 4, hipMemcpyDeviceToHost));
        }
        // check: both cards' outputs equal, and equal to x0 + x1 within fp16 rounding where the words are fp16
        std::vector<float> o0(n), o1(n), x0(n), x1(n);
        CK(hipSetDevice(0)); CK(hipMemcpy(o0.data(), c[0].out, n * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(x0.data(), c[0].x, n * 4, hipMemcpyDeviceToHost));
        CK(hipSetDevice(1)); CK(hipMemcpy(o1.data(), c[1].out, n * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(x1.data(), c[1].x, n * 4, hipMemcpyDeviceToHost));
        int diff = 0, bad = 0;
        for (int i = 0; i < n; ++i) {
            diff += o0[i] != o1[i];
            bad += std::fabs(o0[i] - (x0[i] + x1[i])) > 2e-3f * (1.f + std::fabs(x0[i] + x1[i]));
        }
        std::printf("%-12s %8.2f us/join  (%5.1f KB a card each way; err %u %u; cards differ at %d, off the sum at %d of %d)\n", name, us,
                    n * 4 / 1024.0, e[0], e[1], diff, bad, n);
    };
    const int B = 256;
    run("empty", [&](int d, unsigned) { k_empty<<<1, 64, 0, c[d].st>>>(); });
    run("host-ll32", [&](int d, unsigned t) {
        const size_t set = (t & 1) * (size_t) n;
        k_ll32<<<(n + B - 1) / B, B, 0, c[d].st>>>(c[d].x, c[d].out, n, devp(hbox[d]) + set, devp(hbox[1 - d]) + set, t, d, c[d].err);
    });
    run("host-ll16", [&](int d, unsigned t) {
        const size_t set = (t & 1) * (size_t) n;
        k_ll16<<<(n / 2 + B - 1) / B, B, 0, c[d].st>>>(c[d].x, c[d].out, n / 2, devp(hbox[d]) + set, devp(hbox[1 - d]) + set, t, d, c[d].err);
    });
    run("host-ring16", [&](int d, unsigned t) {
        const size_t set = (t & 1) * (size_t) n;
        k_ring16<<<(n / 4 + B - 1) / B, B, 0, c[d].st>>>(c[d].x, c[d].out, n / 2, devp(hbox[1 - d]) + set, devp(hbox[d]) + set,
                                                        devp(hag[1 - d]) + set, devp(hag[d]) + set, t, d, c[d].err);
    });
    if (peer) {
        run(uncached ? "peer-ll32-uc" : "peer-ll32", [&](int d, unsigned t) {
            const size_t set = (t & 1) * (size_t) n;
            k_ll32<<<(n + B - 1) / B, B, 0, c[d].st>>>(c[d].x, c[d].out, n, pbox[1 - d] + set, pbox[d] + set, t, d, c[d].err);
        });
        run(uncached ? "peer-ll16-uc" : "peer-ll16", [&](int d, unsigned t) {
            const size_t set = (t & 1) * (size_t) n;
            k_ll16<<<(n / 2 + B - 1) / B, B, 0, c[d].st>>>(c[d].x, c[d].out, n / 2, pbox[1 - d] + set, pbox[d] + set, t, d, c[d].err);
        });
    } else {
        std::printf("peer: no peer access between the cards, peer transports skipped\n");
    }
    return 0;
}
