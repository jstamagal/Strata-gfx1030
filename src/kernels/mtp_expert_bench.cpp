// src/kernels/mtp_expert_bench.cpp - what one routed expert costs on the GPU at T = 1..8 rows, per weight format, with
// the engine's own grouped kernels: the S2 path the MTP drafter runs today (Q2_0 BLOBs, moe_grouped_s2, q8_0 + fp32
// scale activations) against native_expert_grouped on GGUF blobs (the main model's path, q8_1 activations) for any
// gate/up / down pair it takes (Q2_0 42, Q4_0 2, Q4_1 3, Q5_0 6, Q8_0 8, IQ3_S 21, IQ4_XS 23, IQ4_NL 20 down, ...).
//
//     build/mtp_expert_bench [--s2 experts.bin|synth|none] [--pairs 42/42,21/20,2/2,2/8,8/8] [--tmax 8] [--reps 200]
//                            [--dev 1] [--shapes same,distinct] [--mixed 9:2/2,8:2/2]
//
// shapes:   same     = 10 experts, every one of the T rows routed to all ten (each expert reads T rows): the per-expert
//                      cost at T rows is all_us / 10
//           distinct = T rows of top-10 over 10 T distinct experts, one row each (the decode window's worst case)
// --mixed n:gu/d   T=1, 10 experts: n of them on the S2 path, 10 - n native gu/d - the cost of a per-expert mixed table
//                  (two kernel families in one MoE step)
// Every call reads its experts from a pool of >= 320 MB of distinct blobs (V620: 128 MB Infinity Cache), so the weights
// come cold from DRAM as the drafter's 10-of-512 do.  Native blobs: random codes with a sane fp16 scale in every block
// (timing only).  S2 blobs: the real MTP experts.bin (its first pool-size experts, repeated if short) or synthetic.
// Times: median of 5 rounds of `reps` back-to-back calls (CUDA events).  The activation quantizers are timed apart.
// Output lines:  arm T shape groups entries all_us per_expert_us gu_us down_us GB/s
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace cpu = strata::kernels::cpu;

namespace {

constexpr int kEmbd = 2560, kFf = 640, kTop = 10, kMaxT = 8;
constexpr size_t kPoolBytes = 320ull << 20;

bool g_err = false;
bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    g_err = true;
    return false;
}

const char* tname(int t) {
    switch (t) {
        case 2: return "Q4_0"; case 3: return "Q4_1"; case 6: return "Q5_0"; case 7: return "Q5_1"; case 8: return "Q8_0";
        case 16: return "IQ2_XXS"; case 17: return "IQ2_XS"; case 18: return "IQ3_XXS"; case 20: return "IQ4_NL";
        case 21: return "IQ3_S"; case 22: return "IQ2_S"; case 23: return "IQ4_XS"; case 42: return "Q2_0"; default: return "?";
    }
}
int qk_of(int t) {
    switch (t) {
        case 2: case 3: case 6: case 7: case 8: case 20: return 32;
        case 42: return 64;
        default: return 256;
    }
}

uint16_t sane_half(std::mt19937& rng) {   // finite fp16, magnitude ~2^-10 .. 2^-6
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

// [gate rows | up rows | down rows]: random bytes, a sane fp16 d at offset 0 of every block (Q4_1 / Q5_1: m too)
void fill_native(uint8_t* b, const K::NativeExpertLayout& L, std::mt19937& rng) {
    for (size_t i = 0; i + 4 <= L.bytes; i += 4) {
        const uint32_t r = rng();
        std::memcpy(b + i, &r, 4);
    }
    auto scales = [&](uint8_t* base, int type, size_t blocks) {
        const size_t bb = K::iq_row_bytes(type, qk_of(type));
        for (size_t k = 0; k < blocks; ++k) {
            uint16_t h = sane_half(rng);
            std::memcpy(base + k * bb, &h, 2);
            if (type == 3 || type == 7) { h = sane_half(rng); std::memcpy(base + k * bb + 2, &h, 2); }
        }
    };
    scales(b, L.gu_type, (size_t) 2 * L.n_ff * (L.n_embd / qk_of(L.gu_type)));
    scales(b + L.down_off, L.d_type, (size_t) L.n_embd * (L.n_ff / qk_of(L.d_type)));
}

// cpu::BLOB: code planes then fp16 scale planes
void fill_s2(uint8_t* b, std::mt19937& rng) {
    for (size_t i = 0; i + 4 <= cpu::O_GU_SCALES; i += 4) {
        const uint32_t r = rng();
        std::memcpy(b + i, &r, 4);
    }
    for (size_t i = cpu::O_GU_SCALES; i + 2 <= cpu::BLOB; i += 2) {
        const uint16_t h = sane_half(rng);
        std::memcpy(b + i, &h, 2);
    }
}

struct Window { int groups = 0, entries = 0; std::vector<int32_t> start, tok, dst; };
Window win(int T, bool same, int G_override = -1) {
    Window w;
    if (same) {
        w.groups = G_override > 0 ? G_override : kTop;
        w.start.push_back(0);
        for (int g = 0; g < w.groups; ++g) {
            for (int t = 0; t < T; ++t) { w.tok.push_back(t); w.dst.push_back((int32_t) w.dst.size()); }
            w.start.push_back((int32_t) w.dst.size());
        }
    } else {
        w.groups = kTop * T;
        w.start.push_back(0);
        for (int g = 0; g < w.groups; ++g) { w.tok.push_back(g / kTop); w.dst.push_back(g); w.start.push_back(g + 1); }
    }
    w.entries = (int) w.dst.size();
    return w;
}

struct Arm {
    std::string name;
    bool s2 = false;
    K::NativeExpertLayout L;
    size_t stride = 0, P = 0;
    uint8_t* pool = nullptr;
};

struct Dev {
    cudaStream_t s = nullptr;
    cudaEvent_t a = nullptr, b = nullptr;
    float* x = nullptr;
    uint8_t* xq0 = nullptr;     // q8_0 blocks (34 B / 32) for S2
    float* xs = nullptr;        // fp32 scales for S2
    void* xq1 = nullptr;        // q8_1 blocks (36 B / 32) for native
    void* scr = nullptr;
    float* out = nullptr;
    unsigned long long* ptr = nullptr;   // [P x maxG] rotations
    int32_t *start = nullptr, *cnt = nullptr, *dst = nullptr, *tok = nullptr;
    int32_t *start2 = nullptr, *cnt2 = nullptr, *dst2 = nullptr, *tok2 = nullptr;
    unsigned long long* ptr2 = nullptr;
};

double median_us(Dev& d, int reps, int rounds, const std::function<void(size_t)>& call) {
    for (size_t i = 0; i < 50; ++i) call(i);
    std::vector<double> rs((size_t) rounds);
    size_t it = 0;
    for (double& r : rs) {
        (void) cudaEventRecord(d.a, d.s);
        for (int i = 0; i < reps; ++i) call(it++);
        (void) cudaEventRecord(d.b, d.s);
        (void) cudaEventSynchronize(d.b);
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, d.a, d.b), "elapsed");
        ck(cudaGetLastError(), "kernel");
        r = 1000.0 * (double) ms / reps;
    }
    std::sort(rs.begin(), rs.end());
    return rs[(size_t) rounds / 2];
}

// one rotation table per window: call i reads groups (i * G + g) % P of the arm's pool
bool upload_window(Dev& d, const Arm& a, const Window& w, unsigned long long* ptr, int32_t* start, int32_t* cnt,
                   int32_t* dst, int32_t* tok, size_t rot) {
    std::vector<unsigned long long> hp(rot * (size_t) w.groups);
    for (size_t i = 0; i < rot; ++i)
        for (int g = 0; g < w.groups; ++g)
            hp[i * (size_t) w.groups + (size_t) g] =
                (unsigned long long) (a.pool + ((i * (size_t) w.groups + (size_t) g) % a.P) * a.stride);
    const int32_t c2[4] = {w.groups, w.entries, 0, 0};
    return ck(cudaMemcpy(ptr, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice), "ptrs") &&
           ck(cudaMemcpy(start, w.start.data(), w.start.size() * 4, cudaMemcpyHostToDevice), "start") &&
           ck(cudaMemcpy(cnt, c2, sizeof(c2), cudaMemcpyHostToDevice), "cnt") &&
           ck(cudaMemcpy(dst, w.dst.data(), w.dst.size() * 4, cudaMemcpyHostToDevice), "dst") &&
           ck(cudaMemcpy(tok, w.tok.data(), w.tok.size() * 4, cudaMemcpyHostToDevice), "tok");
}

void call_arm(Dev& d, const Arm& a, const unsigned long long* ptr, const int32_t* start, const int32_t* cnt,
              const int32_t* dst, const int32_t* tok, int G, int NE, float* out) {
    if (a.s2)
        K::moe_grouped_s2(ptr, start, cnt, dst, tok, G, NE, d.xq0, d.xs, d.scr, out, d.s);
    else
        K::native_expert_grouped(a.L, ptr, start, cnt, dst, tok, G, NE, d.xq1, d.scr, out, d.s, 0);
}

std::vector<std::string> split(const std::string& s, char c) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i <= s.size()) {
        size_t j = s.find(c, i);
        if (j == std::string::npos) j = s.size();
        if (j > i) out.push_back(s.substr(i, j - i));
        i = j + 1;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string s2src = "/home/ronald_rump/Strata-data/mtp/rt/experts.bin", pairs_s = "42/42,21/20,2/2,2/8,8/8,6/6,23/20";
    std::string shapes_s = "same,distinct", mixed_s = "9:2/2,8:2/2,9:8/8";
    int tmax = 8, reps = 200, dev = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--s2") s2src = v;
        else if (k == "--pairs") pairs_s = v;
        else if (k == "--tmax") tmax = std::min(kMaxT, std::max(1, std::atoi(v.c_str())));
        else if (k == "--reps") reps = std::max(20, std::atoi(v.c_str()));
        else if (k == "--dev") dev = std::atoi(v.c_str());
        else if (k == "--shapes") shapes_s = v;
        else if (k == "--mixed") mixed_s = v;
        else { std::printf("unknown option %s\n", k.c_str()); return 2; }
    }
    if (!ck(cudaSetDevice(dev), "set device")) return 1;
    cudaDeviceProp pr{};
    (void) cudaGetDeviceProperties(&pr, dev);
    std::printf("# device %d: %s, %d CUs, L2 %d KB; reps %d x 5 rounds; pool >= %zu MB per arm\n", dev, pr.name,
                pr.multiProcessorCount, pr.l2CacheSize / 1024, reps, kPoolBytes >> 20);
    for (const char* e : {"STRATA_EXP_MODE", "STRATA_EXPERT_DOWN_L", "STRATA_EXP_IQ2S", "STRATA_EXPDEC", "STRATA_OLD_GROUPED",
                          "STRATA_S2_SWIGLU_Q8", "STRATA_GROUPED_V1"})
        if (const char* v = std::getenv(e)) std::printf("# env %s=%s\n", e, v);

    // ---- arms
    std::vector<Arm> arms;
    std::mt19937 rng(20261104u);
    auto make_pool = [&](Arm& a, size_t blob) -> bool {
        a.stride = (blob + 255) / 256 * 256;
        a.P = std::max<size_t>(kPoolBytes / a.stride + 1, (size_t) 2 * kTop * kMaxT);
        return ck(cudaMalloc((void**) &a.pool, a.P * a.stride), "pool");
    };
    if (s2src != "none") {
        Arm a;
        a.s2 = true;
        a.name = "S2/Q2_0";
        if (!make_pool(a, cpu::BLOB)) return 1;
        std::vector<uint8_t> host(a.stride, 0);
        FILE* f = s2src == "synth" ? nullptr : std::fopen(s2src.c_str(), "rb");
        size_t from_file = 0;
        for (size_t i = 0; i < a.P; ++i) {
            bool got = false;
            if (f) {
                if (std::fread(host.data(), 1, cpu::BLOB, f) == cpu::BLOB) { got = true; ++from_file; }
                else { std::rewind(f); got = std::fread(host.data(), 1, cpu::BLOB, f) == cpu::BLOB; if (got) ++from_file; }
            }
            if (!got) fill_s2(host.data(), rng);
            if (!ck(cudaMemcpy(a.pool + i * a.stride, host.data(), a.stride, cudaMemcpyHostToDevice), "s2 pool")) return 1;
        }
        if (f) std::fclose(f);
        std::printf("# arm %s: blob %zu B, pool %zu blobs (%zu from %s)\n", a.name.c_str(), (size_t) cpu::BLOB, a.P, from_file,
                    s2src.c_str());
        arms.push_back(a);
    }
    for (const std::string& p : split(pairs_s, ',')) {
        const auto ab = split(p, '/');
        if (ab.size() != 2) { std::printf("bad pair %s\n", p.c_str()); return 2; }
        const int gu = std::atoi(ab[0].c_str()), dn = std::atoi(ab[1].c_str());
        if (!K::native_expert_supported(gu, dn, kEmbd, kFf)) {
            std::printf("# pair %d/%d: native_expert_supported is false, skipped\n", gu, dn);
            continue;
        }
        Arm a;
        a.L = K::native_expert_layout(gu, dn, kEmbd, kFf);
        a.name = std::string("N/") + tname(gu) + "/" + tname(dn);
        if (!make_pool(a, a.L.bytes)) return 1;
        std::vector<uint8_t> host(a.stride, 0);
        for (size_t i = 0; i < a.P; ++i) {
            fill_native(host.data(), a.L, rng);
            if (!ck(cudaMemcpy(a.pool + i * a.stride, host.data(), a.stride, cudaMemcpyHostToDevice), "pool")) return 1;
        }
        std::printf("# arm %s: blob %zu B (%.3f bpw), pool %zu blobs\n", a.name.c_str(), a.L.bytes,
                    8.0 * (double) a.L.bytes / (3.0 * kEmbd * kFf), a.P);
        arms.push_back(a);
    }

    // ---- shared device buffers
    Dev d;
    const int maxG = kTop * kMaxT, maxE = kTop * kMaxT;
    const size_t rot = 64;
    std::vector<float> xh((size_t) kMaxT * kEmbd);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : xh) v = nd(rng);
    const size_t scr = std::max(K::native_expert_scratch_bytes(maxE, kFf),
                                (size_t) K::moe_hit_grouped_scratch_bytes(maxE, kEmbd, kFf)) + 4096;
    bool ok = ck(cudaStreamCreate(&d.s), "stream") && ck(cudaEventCreate(&d.a), "ev") && ck(cudaEventCreate(&d.b), "ev") &&
              ck(cudaMalloc((void**) &d.x, xh.size() * 4), "x") &&
              ck(cudaMalloc((void**) &d.xq0, (size_t) kMaxT * kEmbd / 32 * 34 + 64), "xq0") &&
              ck(cudaMalloc((void**) &d.xs, (size_t) kMaxT * kEmbd / 32 * 4), "xs") &&
              ck(cudaMalloc(&d.xq1, (size_t) kMaxT * kEmbd / 32 * 36), "xq1") && ck(cudaMalloc(&d.scr, scr), "scratch") &&
              ck(cudaMalloc((void**) &d.out, (size_t) maxE * kEmbd * 4), "out") &&
              ck(cudaMalloc((void**) &d.ptr, rot * maxG * 8), "ptr") && ck(cudaMalloc((void**) &d.start, (maxG + 1) * 4), "start") &&
              ck(cudaMalloc((void**) &d.cnt, 16), "cnt") && ck(cudaMalloc((void**) &d.dst, maxE * 4), "dst") &&
              ck(cudaMalloc((void**) &d.tok, maxE * 4), "tok") && ck(cudaMalloc((void**) &d.ptr2, rot * maxG * 8), "ptr2") &&
              ck(cudaMalloc((void**) &d.start2, (maxG + 1) * 4), "start2") && ck(cudaMalloc((void**) &d.cnt2, 16), "cnt2") &&
              ck(cudaMalloc((void**) &d.dst2, maxE * 4), "dst2") && ck(cudaMalloc((void**) &d.tok2, maxE * 4), "tok2") &&
              ck(cudaMemcpy(d.x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x up");
    if (!ok) return 1;
    for (int T = 1; T <= tmax; ++T) {
        const double q0 = median_us(d, reps, 5, [&](size_t) { K::quantize_q8_0_scaled(d.x, d.xq0, d.xs, (int64_t) T * kEmbd, d.s); });
        const double q1 = median_us(d, reps, 5, [&](size_t) { K::quantize_q8_1_rows(d.x, T, kEmbd, d.xq1, d.s); });
        std::printf("quant T %d q8_0_scaled(S2) %.2f us  q8_1(native) %.2f us\n", T, q0, q1);
    }
    std::printf("# arm T shape groups entries all_us per_expert_us gu_us down_us GB/s\n");
    const auto shapes = split(shapes_s, ',');
    for (const Arm& a : arms) {
        for (const std::string& sh : shapes) {
            for (int T = 1; T <= tmax && ok; ++T) {
                const Window w = win(T, sh == "same");
                if (!(ok = upload_window(d, a, w, d.ptr, d.start, d.cnt, d.dst, d.tok, rot))) break;
                auto call = [&](size_t i) {
                    call_arm(d, a, d.ptr + (i % rot) * (size_t) w.groups, d.start, d.cnt, d.dst, d.tok, w.groups, w.entries, d.out);
                };
                const double all = median_us(d, reps, 5, call);
                double gu = NAN, dn = NAN;
                if (!a.s2) {
                    K::native_expert_set_mode(-1, 1);
                    gu = median_us(d, reps, 3, call);
                    K::native_expert_set_mode(-1, 2);
                    dn = median_us(d, reps, 3, call);
                    K::native_expert_set_mode(-1, 0);
                }
                const double bytes = (double) w.groups * (double) (a.s2 ? cpu::BLOB : a.L.bytes);
                std::printf("%s %d %s %d %d %.2f %.2f %.2f %.2f %.1f\n", a.name.c_str(), T, sh.c_str(), w.groups, w.entries,
                            all, all / w.groups, gu, dn, bytes / (all * 1e-6) / 1e9);
            }
        }
    }
    // ---- mixed table at T=1: n experts on S2 + (10 - n) on a native pair, both launches back to back
    if (!arms.empty() && arms[0].s2) {
        for (const std::string& m : split(mixed_s, ',')) {
            const auto c = split(m, ':');
            if (c.size() != 2) continue;
            const int n = std::atoi(c[0].c_str());
            const Arm* nat = nullptr;
            for (const Arm& a : arms)
                if (!a.s2) {
                    const auto ab = split(c[1], '/');
                    if (ab.size() == 2 && a.L.gu_type == std::atoi(ab[0].c_str()) && a.L.d_type == std::atoi(ab[1].c_str())) nat = &a;
                }
            if (nat == nullptr || n < 1 || n > 9) { std::printf("# mixed %s: no such native arm, skipped\n", m.c_str()); continue; }
            const Window w1 = win(1, true, n), w2 = win(1, true, kTop - n);
            ok = upload_window(d, arms[0], w1, d.ptr, d.start, d.cnt, d.dst, d.tok, rot) &&
                 upload_window(d, *nat, w2, d.ptr2, d.start2, d.cnt2, d.dst2, d.tok2, rot);
            if (!ok) break;
            const double all = median_us(d, reps, 5, [&](size_t i) {
                call_arm(d, arms[0], d.ptr + (i % rot) * (size_t) w1.groups, d.start, d.cnt, d.dst, d.tok, w1.groups, w1.entries, d.out);
                call_arm(d, *nat, d.ptr2 + (i % rot) * (size_t) w2.groups, d.start2, d.cnt2, d.dst2, d.tok2, w2.groups, w2.entries,
                         d.out + (size_t) n * kEmbd);
            });
            std::printf("mixed %d x S2 + %d x %s T 1 all %.2f us\n", n, kTop - n, nat->name.c_str(), all);
        }
    }
    std::printf("mtp_expert_bench: %s\n", ok && !g_err ? "ok" : "FAILED");
    return ok && !g_err ? 0 : 1;
}
