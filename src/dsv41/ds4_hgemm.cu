// src/dsv41/ds4_hgemm.cu - see ds4_hgemm.cuh.
#include "ds4_hgemm.cuh"

#if defined(STRATA_USE_HIP) && defined(DS4_ROCBLAS)
#define ROCBLAS_BETA_FEATURES_API
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include "rocblas_tuning.hpp"   // src/prefill: the table file format (DS4_ROCBLAS_TUNING=file overrides the built-in rows)

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

namespace strata::ds4::hgemm {
namespace {

namespace rt = strata::prefill::rocblas_tuning;

struct BuiltIn {
    int n, k, ldy, t;
    int sol;   // INT32_MIN: the default kernel measured best at this bucket
};
constexpr int kDefault = INT32_MIN;
#include "ds4_hgemm_gfx1030.inc"   // kTabArch, kTabVersion, kTabMp, kTab[]: tune_rocblas on a V620 at the pack's shapes

__device__ int g_range_on = 0;
__device__ unsigned int g_max_bits = 0;
__device__ unsigned long long g_over = 0;

// Y's rows, written by the FP16-out GEMM as FP16 at the start of each FP32 row (ldc = 2 ldy halves), widened in place.
// Float c overwrites halves 2c and 2c + 1, so a row is walked from its end in blocks: a block's halves are read into
// registers, the block syncs, then writes its floats - which only cover halves of blocks already read
// (src/prefill/gemm.cu's widen_rows_f16).
__global__ void widen_kernel(float* __restrict__ Y, int n, int ldy) {
    float* y = Y + (size_t) blockIdx.x * ldy;
    const __half* h = reinterpret_cast<const __half*>(y);
    const int nb = (n + (int) blockDim.x - 1) / (int) blockDim.x;
    for (int b = nb - 1; b >= 0; --b) {
        const int c = b * (int) blockDim.x + (int) threadIdx.x;
        const float v = c < n ? __half2float(h[c]) : 0.0f;
        if (g_range_on && c < n) {
            const float a = fabsf(v);
            if (!(a <= 65504.0f)) atomicAdd(&g_over, 1ull);
            else atomicMax(&g_max_bits, __float_as_uint(a));
        }
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}

struct Pick {
    bool tuned = false;
    int sol = 0;
    int refusals = 0;
};
struct Dev {
    int arch = 0;   // 0 unknown, 1 gfx103x, 2 another AMD architecture
    bool table = false;
    bool range_set = false;
    unsigned long long calls = 0;
    std::map<std::tuple<int, int, int, int>, Pick> cache;
};
std::mutex g_mu;
Dev g_dev[64];
std::vector<rt::Row> g_rows;   // the table in use (built-in rows or DS4_ROCBLAS_TUNING's file)
bool g_rows_ok = false, g_rows_tried = false;

int mode() {   // 0 off, 1 gfx103x, 2 every AMD device
    static const int m = [] {
        const char* v = std::getenv("DS4_RDNA2_GEMM");
        if (v == nullptr || !*v) return 1;
        if (!std::strcmp(v, "0") || !std::strcmp(v, "hs") || !std::strcmp(v, "off")) return 0;
        if (!std::strcmp(v, "all")) return 2;
        return 1;
    }();
    return m;
}
bool range_on() {
    static const bool on = std::getenv("DS4_F16_RANGE") != nullptr && std::atoi(std::getenv("DS4_F16_RANGE")) != 0;
    return on;
}

// The rows of this card's architecture and rocBLAS build (solution indices are valid for one pair only).
void load_rows(const std::string& arch, int mp, const char* ver) {
    g_rows_tried = true;
    if (const char* f = std::getenv("DS4_ROCBLAS_TUNING"); f != nullptr && *f) {
        rt::Table t;
        std::string err;
        if (!t.load(f, arch, ver, err)) {
            std::fprintf(stderr, "ds4: DS4_ROCBLAS_TUNING=%s: %s; rocBLAS's default FP16 kernels run\n", f, err.c_str());
            return;
        }
        g_rows = t.rows();
        g_rows_ok = true;
        std::fprintf(stderr, "ds4: prompt GEMMs FP16 in / out (rocBLAS %s), %zu rows of %s\n", ver, g_rows.size(), f);
        return;
    }
    if (arch != kTabArch || std::strcmp(ver, kTabVersion) != 0) {
        std::fprintf(stderr, "ds4: prompt GEMMs FP16 in / out on %s with rocBLAS %s: the built-in solution table is %s / %s's, "
                             "so rocBLAS's default FP16 kernels run (tools/hip/tune_rocblas makes a table: DS4_ROCBLAS_TUNING=file)\n",
                     arch.c_str(), ver, kTabArch, kTabVersion);
        return;
    }
    for (const BuiltIn& b : kTab) {
        rt::Row r;
        r.n = b.n, r.k = b.k, r.ldy = b.ldy, r.t_bucket = b.t;
        r.tuned = b.sol != kDefault;
        r.solution = r.tuned ? b.sol : 0;
        g_rows.push_back(r);
    }
    g_rows_ok = true;
    std::fprintf(stderr, "ds4: prompt GEMMs FP16 in / out (rocBLAS %s, %s mp %d; the built-in table of %zu rows, measured at mp %d)%s",
                 ver, arch.c_str(), mp, g_rows.size(), kTabMp, "\n");
}

const rt::Row* closest(int n, int k, int ldy, int t) {
    const rt::Row* best = nullptr;
    long long bd = 0;
    for (const rt::Row& r : g_rows) {
        if (r.n != n || r.k != k || r.ldy != ldy) continue;
        const long long d = r.t_bucket >= t ? (long long) r.t_bucket - t : (long long) t - r.t_bucket;
        if (best == nullptr || d < bd || (d == bd && r.t_bucket < best->t_bucket)) best = &r, bd = d;
    }
    return best;
}

}  // namespace

bool on(int dev) {
    if (mode() == 0 || dev < 0 || dev >= 64) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    Dev& D = g_dev[dev];
    if (D.arch == 0) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, dev) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        D.arch = std::strncmp(p.gcnArchName, "gfx103", 6) == 0 ? 1 : 2;
    }
    return D.arch == 1 || mode() == 2;
}

bool run(void** slot, int dev, const uint16_t* W, int n, int k, const uint16_t* x, int ldx, int rows, float* y, int ldy,
         cudaStream_t s) {
    if (rows <= 0 || n <= 0 || k <= 0 || ldy < n || ldx < k || !on(dev)) return false;
    rocblas_handle h = static_cast<rocblas_handle>(*slot);
    Pick* pick = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        Dev& D = g_dev[dev];
        if (h == nullptr) {
            if (rocblas_create_handle(&h) != rocblas_status_success) return false;
            *slot = h;
            if (!g_rows_tried) {
                char ver[128] = {0};
                hipDeviceProp_t p{};
                (void) rocblas_get_version_string(ver, sizeof ver);
                (void) hipGetDeviceProperties(&p, dev);
                std::string arch(p.gcnArchName);
                if (const auto c = arch.find(':'); c != std::string::npos) arch.resize(c);
                load_rows(arch, p.multiProcessorCount, ver);
            }
        }
        if (!D.range_set) {
            const int v = range_on() ? 1 : 0;
            (void) hipMemcpyToSymbol(HIP_SYMBOL(g_range_on), &v, sizeof v);
            D.range_set = true;
        }
        auto key = std::make_tuple(rows, n, k, ldy);
        auto it = D.cache.find(key);
        if (it == D.cache.end()) {
            Pick p;
            if (g_rows_ok)
                if (const rt::Row* r = closest(n, k, ldy, rows); r != nullptr && r->tuned) p.tuned = true, p.sol = r->solution;
            if (std::getenv("DS4_ROCBLAS_VERBOSE"))
                std::fprintf(stderr, "ds4: HH GEMM T=%d N=%d K=%d ldy=%d: %s %d\n", rows, n, k, ldy, p.tuned ? "solution" : "default",
                             p.sol);
            it = D.cache.emplace(key, p).first;
        }
        pick = &it->second;
        ++D.calls;
    }
    if (rocblas_set_stream(h, (hipStream_t) s) != rocblas_status_success) return false;
    const float one = 1.0f, zero = 0.0f;
    auto call = [&](rocblas_gemm_algo algo, int sol) {
        return rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, n, rows, k, &one, W, rocblas_datatype_f16_r, k,
                               x, rocblas_datatype_f16_r, ldx, &zero, y, rocblas_datatype_f16_r, 2 * ldy, y, rocblas_datatype_f16_r,
                               2 * ldy, rocblas_datatype_f32_r, algo, sol, 0);
    };
    rocblas_status st = rocblas_status_internal_error;
    if (pick->tuned) {
        st = call(rocblas_gemm_algo_solution_index, pick->sol);
        if (st != rocblas_status_success) {   // (refused: the default kernel this time; three times: for good)
            std::lock_guard<std::mutex> lk(g_mu);
            if (++pick->refusals >= 3) {
                std::fprintf(stderr, "ds4: rocBLAS solution %d refused (status %d) for T=%d N=%d K=%d ldy=%d three times: the default "
                                     "FP16 kernel runs for this shape\n", pick->sol, (int) st, rows, n, k, ldy);
                pick->tuned = false;
            }
        }
    }
    if (st != rocblas_status_success) st = call(rocblas_gemm_algo_standard, 0);
    if (st != rocblas_status_success) return false;
    widen_kernel<<<(unsigned) rows, 256, 0, s>>>(y, n, ldy);
    return true;
}

void release(void*& slot) {
    if (slot != nullptr) (void) rocblas_destroy_handle(static_cast<rocblas_handle>(slot));
    slot = nullptr;
}

bool range(int dev, float& max_abs, unsigned long long& over, unsigned long long& calls) {
    if (!range_on() || dev < 0 || dev >= 64) return false;
    unsigned int bits = 0, zb = 0;
    unsigned long long o = 0, zo = 0;
    if (hipMemcpyFromSymbol(&bits, HIP_SYMBOL(g_max_bits), sizeof bits) != hipSuccess ||
        hipMemcpyFromSymbol(&o, HIP_SYMBOL(g_over), sizeof o) != hipSuccess)
        return false;
    (void) hipMemcpyToSymbol(HIP_SYMBOL(g_max_bits), &zb, sizeof zb);
    (void) hipMemcpyToSymbol(HIP_SYMBOL(g_over), &zo, sizeof zo);
    std::memcpy(&max_abs, &bits, 4);
    over = o;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        calls = g_dev[dev].calls;
        g_dev[dev].calls = 0;
    }
    return true;
}

}  // namespace strata::ds4::hgemm

#else   // CUDA, Metal, or a HIP build without rocBLAS: the library's call stays

namespace strata::ds4::hgemm {
bool on(int) { return false; }
bool run(void**, int, const uint16_t*, int, int, const uint16_t*, int, int, float*, int, cudaStream_t) { return false; }
void release(void*& slot) { slot = nullptr; }
bool range(int, float&, unsigned long long&, unsigned long long&) { return false; }
}  // namespace strata::ds4::hgemm

#endif
