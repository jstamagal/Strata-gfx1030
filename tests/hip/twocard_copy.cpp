// No new kernels: exercise the exact existing copy through each scheduling switch, direct and captured.
#include "strata/core/twocard_copy.hpp"
#include <chrono>
#include <cstring>
#include <random>
#include <vector>
using namespace strata::core;
#define CHECK(call) do { const auto e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(2); } } while (0)

template<LocalCopySite Site> void exercise(cudaStream_t s, int64_t n, int offset) {
    const size_t bytes = (size_t) (n + 8) * 4;
    float *src = nullptr, *dst = nullptr;
    CHECK(cudaMalloc(&src, bytes)); CHECK(cudaMalloc(&dst, bytes));
    std::vector<uint32_t> input((size_t) n + 8), got(input.size());
    std::mt19937 rng(28178);
    for (auto& x : input) x = rng();   // Includes NaNs, infinities, denormals: transport bits, not values.
    input[0] = 0x7f800001; input[1] = 0x80000000; input[2] = 0x7f800000;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    for (int captured = 0; captured < 2; ++captured) {
        CHECK(cudaMemsetAsync(dst, 0xa5, bytes, s));
        CHECK(cudaStreamSynchronize(s));
        if (captured) {
            CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            CHECK(copy_local_f32<Site>(dst + offset, src + offset, n, s));
            CHECK(cudaStreamEndCapture(s, &graph));
            CHECK(cudaGraphInstantiate(&exec, graph, 0));
        }
        for (int rep = 0; rep < 4; ++rep) {
            input[3] ^= 0x80000000u;
            CHECK(cudaMemcpyAsync(src, input.data(), bytes, cudaMemcpyHostToDevice, s));
            if (captured) CHECK(cudaGraphLaunch(exec, s));
            else CHECK(copy_local_f32<Site>(dst + offset, src + offset, n, s));
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaMemcpy(got.data(), dst, bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(got.data() + offset, input.data() + offset, (size_t) n * 4)) {
                std::fprintf(stderr, "MISMATCH %s n=%lld offset=%d captured=%d\n", local_copy_flag<Site>(), (long long) n, offset, captured);
                std::exit(1);
            }
            for (size_t i = 0; i < got.size(); ++i)
                if ((i < (size_t) offset || i >= (size_t) (offset + n)) && got[i] != 0xa5a5a5a5u) std::exit(1);
        }
        if (exec) { CHECK(cudaGraphExecDestroy(exec)); exec = nullptr; }
        if (graph) { CHECK(cudaGraphDestroy(graph)); graph = nullptr; }
    }
    CHECK(cudaFree(src)); CHECK(cudaFree(dst));
}

static void bench(cudaStream_t s, int64_t n, bool kernel) {
    float *a = nullptr, *b = nullptr;
    CHECK(cudaMalloc(&a, (size_t) n * 4)); CHECK(cudaMalloc(&b, (size_t) n * 4));
    CHECK(cudaMemsetAsync(a, 0x5a, (size_t) n * 4, s));
    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin)); CHECK(cudaEventCreate(&end));
    const int reps = n > 1048576 ? 100 : 2000;
    auto submit = [&] {
        if (kernel) strata::kernels::copy_from_mapped(b, a, n, s);
        else CHECK(cudaMemcpyAsync(b, a, (size_t) n * 4, cudaMemcpyDeviceToDevice, s));
    };
    for (int i = 0; i < 20; ++i) submit();
    CHECK(cudaStreamSynchronize(s));
    CHECK(cudaEventRecord(begin, s));
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) submit();
    const double host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / reps;
    CHECK(cudaEventRecord(end, s)); CHECK(cudaEventSynchronize(end));
    float ms = 0; CHECK(cudaEventElapsedTime(&ms, begin, end));
    std::printf("COPY_BENCH bytes=%lld kernel=%d queued_us=%.3f host_us=%.3f\n", (long long) n * 4, (int) kernel, ms * 1000 / reps, host_us);
    CHECK(cudaEventDestroy(begin)); CHECK(cudaEventDestroy(end));
    CHECK(cudaFree(a)); CHECK(cudaFree(b));
}
int main(int argc, char** argv) {
    cudaStream_t s; CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    // Live pack index: 2560 embeddings x 4 HC streams = 10240 floats per residual row.
    for (int64_t n : {1ll, 3ll, 4ll, 10240ll, 20480ll, 30720ll, 655360ll})
        for (int offset : {0, 1}) {
            exercise<LocalCopySite::MtpSource>(s, n, offset);
            exercise<LocalCopySite::VerifySource>(s, n, offset);
            exercise<LocalCopySite::DraftKv>(s, n, offset);
        }
    std::puts("twocard copy PASSED: three sites, direct/captured/reused, bitwise, unaligned/tail fallback, red zones");
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
        for (int64_t n : {10240ll, 20480ll, 30720ll, 655360ll, 5242880ll}) {
            bench(s, n, false); bench(s, n, true);
        }
    CHECK(cudaStreamDestroy(s));
}
