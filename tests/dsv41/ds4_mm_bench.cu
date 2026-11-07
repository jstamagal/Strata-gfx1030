// tests/dsv41/ds4_mm_bench.cu - the decode GEMVs of a dsv41 pack on its real tensors: the dense matrices through gg::mv
// (the activations' int8 rounding included, as the engine calls it) at T = 1..8 columns, and the routed experts through
// iq::gate_up / iq::down (T tokens x 6 picks: all distinct, or all T tokens on the same 6), timed with events; GB/s of
// weights read against the card's bandwidth.  --check: every case's outputs under the old kernels (iq::mv_mode(0)) and the
// new ones, bit for bit.
//   ds4_mm_bench --pack <pack dir> [--reps N] [--T 1,2,...] [--check] [--only dense|experts]
#include "../../src/dsv41/ds4_gguf.cuh"
#include "../../src/dsv41/ds4_iq.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace gg = strata::ds4::gguf;
namespace iq = strata::ds4::gguf::iq;
namespace x3 = strata::dsv41k::exl3;

#define CU(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            std::printf("CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);          \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

struct Tensor {
    std::string type;
    int file = 0;
    size_t off = 0, bytes = 0;
    int rows = 0, cols = 0;
};
struct Pack {
    std::string dir;
    std::vector<std::string> files;
    std::map<std::string, Tensor> t;
};
int type_id(const std::string& s) {
    if (s == "Q5_K") return 13;
    if (s == "Q6_K") return 14;
    if (s == "IQ2_XXS") return 16;
    if (s == "IQ2_XS") return 17;
    if (s == "IQ1_M") return 29;
    if (s == "Q8_0") return 8;
    return -1;
}
Pack load_pack(const std::string& dir) {
    Pack p;
    {   // (the model's folder: ds4.txt's model_dir)
        std::ifstream g(dir + "/ds4.txt");
        std::string l;
        while (std::getline(g, l))
            if (l.rfind("model_dir ", 0) == 0) p.dir = l.substr(10);
    }
    std::ifstream f(dir + "/tensors.txt");
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string k;
        is >> k;
        if (k == "model_dir") is >> p.dir;
        else if (k == "file") {
            int i;
            std::string n;
            is >> i >> n;
            if ((int) p.files.size() <= i) p.files.resize(i + 1);
            p.files[i] = n;
        } else if (k == "t") {
            std::string n;
            Tensor t;
            is >> n >> t.type >> t.file >> t.off >> t.bytes >> t.rows >> t.cols;
            p.t[n] = t;
        }
    }
    return p;
}
std::vector<uint8_t> read_tensor(const Pack& p, const std::string& name) {
    auto it = p.t.find(name);
    if (it == p.t.end()) {
        std::printf("no tensor %s\n", name.c_str());
        std::exit(1);
    }
    const Tensor& t = it->second;
    std::vector<uint8_t> b(t.bytes);
    FILE* f = std::fopen((p.dir + "/" + p.files[t.file]).c_str(), "rb");
    if (!f || fseeko(f, (off_t) t.off, SEEK_SET) != 0 || std::fread(b.data(), 1, b.size(), f) != b.size()) {
        std::printf("cannot read %s (%s at %zu, %zu bytes): %s\n", name.c_str(), (p.dir + "/" + p.files[t.file]).c_str(), t.off, t.bytes,
                    std::strerror(errno));
        std::exit(1);
    }
    std::fclose(f);
    return b;
}
template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    CU(cudaMalloc(&d, h.size() * sizeof(T) + 256));
    CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

std::mt19937 rng(77);
int reps = 200;
double bw_peak = 512.0;
size_t kRot = (size_t) 768 << 20;   // --rot MB: the weights in rotation
bool do_check = false, do_sweep = false;
int fails = 0;

template <class F>
float timed(F&& fn, cudaStream_t s) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) fn();
    CU(cudaStreamSynchronize(s));
    cudaEventRecord(a, s);
    for (int i = 0; i < reps; ++i) fn();
    cudaEventRecord(b, s);
    CU(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / reps;
}

// one dense matrix: gg::mv at T columns
void bench_dense(const Pack& p, const char* label, const std::string& name, const std::vector<int>& Ts, cudaStream_t s) {
    const Tensor& t = p.t.at(name);
    const int ty = type_id(t.type);
    std::vector<uint8_t> raw = read_tensor(p, name);
    // copies of the matrix in rotation, kRot bytes in all: the V620's 128 MB Infinity Cache must not hold the call's weights
    const int copies = (int) std::max<size_t>(1, (kRot + t.bytes - 1) / t.bytes);
    const size_t cstride = (t.bytes + 255) / 256 * 256;
    uint8_t* dw = nullptr;
    CU(cudaMalloc(&dw, cstride * copies));
    for (int i = 0; i < copies; ++i) CU(cudaMemcpy(dw + (size_t) i * cstride, raw.data(), t.bytes, cudaMemcpyHostToDevice));
    int turn = 0;
    x3::Mat m;
    m.fmt = ty == 8 ? gg::kFmtQ8_0 : gg::kFmtGG;
    m.K = ty == 8 ? 0 : ty;
    m.k = t.cols;
    m.n = t.rows;
    m.raw = dw;
    const int maxT = *std::max_element(Ts.begin(), Ts.end());
    std::vector<float> x((size_t) maxT * t.cols);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    float* dx = dev(x);
    float* dy = dev(std::vector<float>((size_t) maxT * t.rows, 0.0f));
    for (int T : Ts) {
        if (T == Ts.front()) {   // one discarded pass: the first case after the host copies ran ~1.5 us slow (Q8_0 T=1, same kernel)
            x3::MvJob j;
            j.m = &m, j.xf = dx, j.xf_cs = (size_t) t.cols, j.y = dy, j.y_cs = (size_t) t.rows, j.ncol = T;
            timed([&] { m.raw = dw + (size_t) (turn++ % copies) * cstride; gg::mv(&j, 1, s); }, s);
        }
        x3::MvJob j;
        j.m = &m;
        j.xf = dx;
        j.xf_cs = (size_t) t.cols;
        j.y = dy;
        j.y_cs = (size_t) t.rows;
        j.ncol = T;
        auto run = [&] {
            m.raw = dw + (size_t) (turn++ % copies) * cstride;
            gg::mv(&j, 1, s);
        };
        iq::mv_mode(-1);
        const float ms = timed(run, s);
        float ms_old = -1;
        if (do_check) {
            std::vector<float> ynew((size_t) T * t.rows), yold((size_t) T * t.rows);
            CU(cudaMemsetAsync(dy, 0, ynew.size() * 4, s));
            turn = 0;
            run();
            CU(cudaStreamSynchronize(s));
            CU(cudaMemcpy(ynew.data(), dy, ynew.size() * 4, cudaMemcpyDeviceToHost));
            iq::mv_mode(0);
            ms_old = timed(run, s);
            CU(cudaMemsetAsync(dy, 0, yold.size() * 4, s));
            turn = 0;
            run();
            CU(cudaStreamSynchronize(s));
            CU(cudaMemcpy(yold.data(), dy, yold.size() * 4, cudaMemcpyDeviceToHost));
            iq::mv_mode(-1);
            size_t diff = 0;
            for (size_t i = 0; i < ynew.size(); ++i) diff += std::memcmp(&ynew[i], &yold[i], 4) != 0;
            if (diff) {
                ++fails;
                std::printf("CHECK FAIL %s T=%d: %zu of %zu outputs differ\n", label, T, diff, ynew.size());
            }
        }
        std::string sw;
        if (do_sweep) {   // the gfx103x GEMV at every schedule (rows a wave x waves a block)
            for (int r : {1, 2, 4})
                for (int w : {4, 8}) {
                    iq::mv_sched(r, w);
                    const float m2 = timed(run, s);
                    char buf[48];
                    std::snprintf(buf, sizeof buf, " %d/%d:%.1f", r, w, m2 * 1e3);
                    sw += buf;
                }
            iq::mv_sched(0, 0);
        }
        const double gbs = (double) t.bytes / (ms * 1e-3) / 1e9;
        if (ms_old > 0)
            std::printf("| %s | %s | %d x %d | %d | %.1f | %.1f | %.0f | %.0f%% | %.1f | %.0f |\n", label, t.type.c_str(), t.rows, t.cols, T,
                        t.bytes / 1e6, ms * 1e3, gbs, 100.0 * gbs / bw_peak, ms_old * 1e3, (double) t.bytes / (ms_old * 1e-3) / 1e9);
        else
            std::printf("| %s | %s | %d x %d | %d | %.1f | %.1f | %.0f | %.0f%% |\n", label, t.type.c_str(), t.rows, t.cols, T, t.bytes / 1e6,
                        ms * 1e3, gbs, 100.0 * gbs / bw_peak);
        if (!sw.empty()) std::printf("  sweep r/w:us%s\n", sw.c_str());
        std::fflush(stdout);
    }
    cudaFree(dw), cudaFree(dx), cudaFree(dy);
}

// one layer's routed experts at T tokens x 6 picks: `share` = every token on the same 6 experts (6 groups of T entries),
// else 6 T distinct experts (one entry each); gate_up then down, as the engine's window path launches them
void bench_experts(const Pack& p, int layer, const std::vector<int>& Ts, cudaStream_t s) {
    const std::string pre = "layers." + std::to_string(layer) + ".ffn.experts.";
    const Tensor& tg = p.t.at(pre + "0.w1.weight");
    const Tensor& td = p.t.at(pre + "0.w2.weight");
    const int D = tg.cols, F = tg.rows;
    const int maxT = *std::max_element(Ts.begin(), Ts.end());
    const int nexp = 6 * maxT;
    const size_t gb = tg.bytes, db = td.bytes, blob = (2 * gb + db + 255) / 256 * 256;
    // the layer's first 6 maxT experts, in copies of kRot bytes in all (the Infinity Cache holds none between calls)
    const int copies = (int) std::max<size_t>(1, (kRot + blob * nexp - 1) / (blob * nexp));
    uint8_t* W = nullptr;
    CU(cudaMalloc(&W, blob * nexp * copies));
    for (int e = 0; e < nexp; ++e) {
        const std::string b = pre + std::to_string(e) + ".";
        std::vector<uint8_t> g = read_tensor(p, b + "w1.weight"), u = read_tensor(p, b + "w3.weight"), d = read_tensor(p, b + "w2.weight");
        for (int c = 0; c < copies; ++c) {
            uint8_t* at = W + ((size_t) c * nexp + e) * blob;
            CU(cudaMemcpy(at, g.data(), gb, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(at + gb, u.data(), gb, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(at + 2 * gb, d.data(), db, cudaMemcpyHostToDevice));
        }
    }
    // int8 activations and scales (as iq_act_quant leaves them: x rows of D, h rows of F by entry)
    std::uniform_int_distribution<int> q(-127, 127);
    std::vector<int8_t> xq((size_t) maxT * D), hq((size_t) maxT * 8 * F);
    for (auto& v : xq) v = (int8_t) q(rng);
    for (auto& v : hq) v = (int8_t) q(rng);
    std::vector<float> xd((size_t) maxT * D / 32, 0.01f), hd((size_t) maxT * 8 * F / 32, 0.01f);
    int8_t *dxq = dev(xq), *dhq = dev(hq);
    float *dxd = dev(xd), *dhd = dev(hd);
    float* dh = dev(std::vector<float>((size_t) maxT * 8 * F, 0.0f));
    float* dpart = dev(std::vector<float>((size_t) maxT * 8 * D, 0.0f));
    for (int share = 0; share < 2; ++share)
        for (int T : Ts) {
            // groups: share -> 6 groups (expert j: entries t*8 + j, t < T); else 6T groups (expert t*6 + j: entry t*8 + j)
            std::vector<unsigned long long> gp;
            std::vector<int> gs{0}, ge;
            const int ng = share ? 6 : 6 * T;
            // the copies' groups side by side: copy c's at gp + c ng (the expert blobs of copy c)
            const int rot = (int) std::max<size_t>(1, std::min<size_t>(copies * (size_t) nexp / ng, 64));
            for (int c = 0; c < rot; ++c)
                for (int g = 0; g < ng; ++g) gp.push_back((unsigned long long) (W + ((size_t) c * ng + g) * blob));
            for (int g = 0; g < ng; ++g) {
                if (share)
                    for (int t = 0; t < T; ++t) ge.push_back(t * 8 + g);
                else
                    ge.push_back((g / 6) * 8 + g % 6);
                gs.push_back((int) ge.size());
            }
            std::vector<int> ngv{ng};
            unsigned long long* dgp = dev(gp);
            int *dgs = dev(gs), *dge = dev(ge), *dng = dev(ngv);
            iq::Args a;
            a.grp_ptr = dgp;
            a.grp_start = dgs;
            a.grp_ent = dge;
            a.n_groups = dng;
            a.tr[0] = 0, a.tr[1] = gb, a.tr[2] = 2 * gb;
            a.n_embd = D;
            a.n_ff = F;
            a.limit = 10.0f;
            a.xq = dxq, a.xd = dxd, a.hq = dhq, a.hd = dhd, a.h = dh, a.part = dpart;
            a.tg = type_id(tg.type), a.td = type_id(td.type);
            const int ne_max = share ? T : 1;
            const double wbytes = (double) ng * (2 * gb + db);
            int turn = 0;
            auto gu = [&] { a.grp_ptr = dgp + (size_t) (turn++ % rot) * ng; iq::gate_up(a, ng, ne_max, s); };
            auto dn = [&] { a.grp_ptr = dgp + (size_t) (turn++ % rot) * ng; iq::down(a, ng, ne_max, s); };
            iq::mv_mode(-1);
            iq::iq1m_fast_force(0);
            const float mg = timed(gu, s);
            const float md = timed(dn, s);
            iq::iq1m_fast_force(1);   // (the IQ1_M code table: the IQ1_M roles only)
            const float fg = timed(gu, s);
            const float fd = timed(dn, s);
            a.grp_ptr = dgp;
            iq::iq1m_fast_force(-1);
            if (do_check) {
                auto outs = [&](std::vector<float>& h, std::vector<float>& pt) {
                    CU(cudaMemsetAsync(dh, 0, (size_t) maxT * 8 * F * 4, s));
                    CU(cudaMemsetAsync(dpart, 0, (size_t) maxT * 8 * D * 4, s));
                    iq::gate_up(a, ng, ne_max, s);
                    iq::down(a, ng, ne_max, s);
                    CU(cudaStreamSynchronize(s));
                    h.resize((size_t) maxT * 8 * F), pt.resize((size_t) maxT * 8 * D);
                    CU(cudaMemcpy(h.data(), dh, h.size() * 4, cudaMemcpyDeviceToHost));
                    CU(cudaMemcpy(pt.data(), dpart, pt.size() * 4, cudaMemcpyDeviceToHost));
                };
                std::vector<float> h1, p1, h0, p0, hp, pp;
                iq::iq1m_fast_force(1);
                outs(h1, p1);
                iq::persist_force(1, 0);   // (the persistent grid, with the code table)
                outs(hp, pp);
                iq::persist_force(-1, 0);
                iq::iq1m_fast_force(0);
                outs(h0, p0);
                iq::iq1m_fast_force(-1);
                if (std::memcmp(h1.data(), h0.data(), h1.size() * 4) || std::memcmp(p1.data(), p0.data(), p1.size() * 4)) {
                    ++fails;
                    std::printf("CHECK FAIL experts layer %d T=%d share %d (code table)\n", layer, T, share);
                }
                if (std::memcmp(hp.data(), h0.data(), hp.size() * 4) || std::memcmp(pp.data(), p0.data(), pp.size() * 4)) {
                    ++fails;
                    std::printf("CHECK FAIL experts layer %d T=%d share %d (persistent grid)\n", layer, T, share);
                }
            }
            std::string sw;
            if (do_sweep) {   // table (t0 / t1) x persistent grid (full, or p<blocks a multiprocessor>, p0 = the occupancy's): gu+dn us
                for (int f = 0; f < 2; ++f)
                    for (int cta : {-1, 0, 1, 2, 4, 8}) {
                        iq::iq1m_fast_force(f);
                        iq::persist_force(cta < 0 ? 0 : 1, cta < 0 ? 0 : cta);
                        const float g2 = timed(gu, s), d2 = timed(dn, s);
                        char buf[64];
                        if (cta < 0) std::snprintf(buf, sizeof buf, " t%d/full:%.1f+%.1f", f, g2 * 1e3, d2 * 1e3);
                        else std::snprintf(buf, sizeof buf, " t%d/p%d:%.1f+%.1f", f, cta, g2 * 1e3, d2 * 1e3);
                        sw += buf;
                    }
                iq::iq1m_fast_force(-1);
                iq::persist_force(-1, 0);
                a.grp_ptr = dgp;
            }
            std::printf("| L%d %s/%s/%s %s | %d | %d | %.1f | %.1f | %.1f | %.0f | %.0f%% | %.1f | %.1f | %.0f |\n", layer, tg.type.c_str(),
                        p.t.at(pre + "0.w3.weight").type.c_str(), td.type.c_str(), share ? "shared 6" : "distinct", T, ng,
                        wbytes / 1e6, mg * 1e3, md * 1e3, wbytes / ((mg + md) * 1e-3) / 1e9,
                        100.0 * wbytes / ((mg + md) * 1e-3) / 1e9 / bw_peak, fg * 1e3, fd * 1e3, wbytes / ((fg + fd) * 1e-3) / 1e9);
            if (!sw.empty()) std::printf("  sweep gu+dn us:%s\n", sw.c_str());
            std::fflush(stdout);
            cudaFree(dgp), cudaFree(dgs), cudaFree(dge), cudaFree(dng);
        }
    cudaFree(W), cudaFree(dxq), cudaFree(dhq), cudaFree(dxd), cudaFree(dhd), cudaFree(dh), cudaFree(dpart);
}

// the prompt path's expert sets: NE experts of R rows each of one layer through gg::set_gate_up / set_down, the int8 tiles
// against the F32 tiles (time, TFLOPS, the int8 outputs' relative L2 error against the F32 ones)
void bench_sets(const Pack& p, int layer, cudaStream_t s) {
    const std::string pre = "layers." + std::to_string(layer) + ".ffn.experts.";
    const Tensor& tg = p.t.at(pre + "0.w1.weight");
    const Tensor& td = p.t.at(pre + "0.w2.weight");
    const int D = tg.cols, F = tg.rows, NE = 32;
    const size_t gb = tg.bytes, db = td.bytes, blob = (2 * gb + db + 255) / 256 * 256;
    uint8_t* W = nullptr;
    CU(cudaMalloc(&W, blob * NE));
    for (int e = 0; e < NE; ++e) {
        const std::string b = pre + std::to_string(e) + ".";
        std::vector<uint8_t> g = read_tensor(p, b + "w1.weight"), u = read_tensor(p, b + "w3.weight"), d = read_tensor(p, b + "w2.weight");
        CU(cudaMemcpy(W + e * blob, g.data(), gb, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(W + e * blob + gb, u.data(), gb, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(W + e * blob + 2 * gb, d.data(), db, cudaMemcpyHostToDevice));
    }
    x3::ExpertLayout lay;
    lay.fmt = gg::kFmtMXFP4;   // (a GGUF's expert layer: lay.K the roles' ggml types, ds4_gguf.cuh)
    lay.K[0] = type_id(tg.type), lay.K[1] = type_id(p.t.at(pre + "0.w3.weight").type), lay.K[2] = type_id(td.type);
    lay.trellis[0] = 0, lay.trellis[1] = gb, lay.trellis[2] = 2 * gb;
    for (int R : {8, 16, 24, 48, 128, 256}) {
        const int rows = NE * R;
        std::vector<int> bounds(NE + 1), idx(rows);
        for (int e = 0; e <= NE; ++e) bounds[e] = e * R;
        for (int i = 0; i < rows; ++i) idx[i] = i;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x((size_t) rows * D);
        for (float& v : x) v = nd(rng);
        int *dbd = dev(bounds), *di = dev(idx);
        float* dx = dev(x);
        uint16_t* h16 = dev(std::vector<uint16_t>((size_t) rows * F));
        float* y = dev(std::vector<float>((size_t) rows * D));
        x3::SetArgs sa;
        sa.wbase = W;
        sa.stride = blob;
        sa.lay = lay;
        sa.n_exp = NE;
        sa.bounds = dbd;
        sa.max_rows = R;
        sa.nrows = rows;
        sa.n_embd = D;
        sa.n_ff = F;
        sa.limit = 10.0f;
        auto one = [&] {
            gg::set_gate_up(sa, dx, D, di, h16, F, s);
            gg::set_down(sa, h16, F, y, D, s);
        };
        std::vector<uint16_t> h_ref((size_t) rows * F), h_new(h_ref.size());
        std::vector<float> y_ref((size_t) rows * D), y_new(y_ref.size());
        iq::q8_tiles_force(0);
        const int r0 = reps;
        reps = std::max(3, reps / 20);
        const float ms0 = timed(one, s);
        one();
        CU(cudaStreamSynchronize(s));
        CU(cudaMemcpy(h_ref.data(), h16, h_ref.size() * 2, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(y_ref.data(), y, y_ref.size() * 4, cudaMemcpyDeviceToHost));
        iq::q8_tiles_force(1);
        if (R <= 16) iq::light_force(0);   // (<= 16 rows: the light kernels against the int8 tiles)
        const float ms1 = timed(one, s);
        one();
        CU(cudaStreamSynchronize(s));
        CU(cudaMemcpy(h_new.data(), h16, h_new.size() * 2, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(y_new.data(), y, y_new.size() * 4, cudaMemcpyDeviceToHost));
        iq::q8_tiles_force(-1);
        iq::light_force(-1);
        reps = r0;
        auto rel = [](const auto& a, const auto& b, auto conv) {
            double d2 = 0, r2 = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double x = conv(a[i]), z = conv(b[i]);
                d2 += (x - z) * (x - z), r2 += x * x;
            }
            return std::sqrt(d2 / std::max(r2, 1e-30));
        };
        auto hf = [](uint16_t v) { return (double) __half2float(__ushort_as_half(v)); };
        auto ff = [](float v) { return (double) v; };
        // the down's error against the F32 tiles' down of the F32 tiles' h: the int8 tiles' h fed it, so this is both stages'
        const double eh = rel(h_ref, h_new, hf), ey = rel(y_ref, y_new, ff);
        const double fl = 2.0 * rows * 3.0 * D * F;
        std::printf("| L%d %s/%s | %d x %d | %.2f | %.1f | %.2f | %.1f | %.2fx | %.2e | %.2e |\n", layer, tg.type.c_str(), td.type.c_str(), NE, R,
                    ms0, fl / (ms0 * 1e-3) / 1e12, ms1, fl / (ms1 * 1e-3) / 1e12, ms0 / ms1, eh, ey);
        std::fflush(stdout);
        cudaFree(dbd), cudaFree(di), cudaFree(dx), cudaFree(h16), cudaFree(y);
    }
    cudaFree(W);
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack, only;
    std::vector<int> Ts{1, 2, 3, 4, 5, 6};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack = argv[++i];
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--check") do_check = true;
        else if (a == "--sweep") do_sweep = true;
        else if (a == "--only" && i + 1 < argc) only = argv[++i];
        else if (a == "--bw" && i + 1 < argc) bw_peak = std::atof(argv[++i]);
        else if (a == "--rot" && i + 1 < argc) kRot = (size_t) std::atoi(argv[++i]) << 20;
        else if (a == "--T" && i + 1 < argc) {
            Ts.clear();
            std::stringstream ss(argv[++i]);
            std::string v;
            while (std::getline(ss, v, ',')) Ts.push_back(std::atoi(v.c_str()));
        }
    }
    if (pack.empty()) {
        std::printf("usage: ds4_mm_bench --pack <dir> [--reps N] [--T 1,2,..] [--check] [--only dense|experts] [--bw GB/s]\n");
        return 2;
    }
    Pack p = load_pack(pack);
    cudaStream_t s;
    CU(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    gg::prepare(s);
    cudaDeviceProp pr;
    CU(cudaGetDeviceProperties(&pr, 0));
    std::printf("# %s, %d reps a case; %% of %.0f GB/s%s\n", pr.name, reps, bw_peak, do_check ? "; old kernels' ms / GB/s beside" : "");
    if (only.empty() || only == "dense") {
        std::printf("| matrix | type | rows x k | T | MB | us | GB/s | of peak |%s\n", do_check ? " old us | old GB/s |" : "");
        std::printf("|---|---|---|---:|---:|---:|---:|---:|%s\n", do_check ? "---:|---:|" : "");
        bench_dense(p, "wq_a", "layers.0.attn.wq_a.weight", Ts, s);
        bench_dense(p, "wkv", "layers.0.attn.wkv.weight", Ts, s);
        bench_dense(p, "wq_b", "layers.0.attn.wq_b.weight", Ts, s);
        bench_dense(p, "wo_a slice", "layers.0.attn.wo_a.slice.0.weight", Ts, s);
        bench_dense(p, "wo_b", "layers.0.attn.wo_b.weight", Ts, s);
        bench_dense(p, "shared w1", "layers.0.ffn.shared_experts.w1.weight", Ts, s);
        bench_dense(p, "shared w2", "layers.0.ffn.shared_experts.w2.weight", Ts, s);
        bench_dense(p, "head", "head.weight", Ts, s);
    }
    if (only.empty() || only == "experts") {
        std::printf("| experts (gate/up/down) | T | groups | MB | gate/up us | down us | GB/s | of peak | IQ1_M table: gate/up us | down us | GB/s |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        bench_experts(p, 0, Ts, s);    // IQ1_M
        bench_experts(p, 39, Ts, s);   // IQ2_XS
        bench_experts(p, 25, Ts, s);   // IQ2_XXS
    }
    if (only.empty() || only == "sets") {
        std::printf("| set (gate/up/down) | experts x rows | F32 tiles ms | TFLOPS | int8 tiles ms | TFLOPS | speedup | h rel L2 | y rel L2 |\n");
        std::printf("|---|---|---:|---:|---:|---:|---:|---:|---:|\n");
        bench_sets(p, 0, s);
        bench_sets(p, 39, s);
        bench_sets(p, 25, s);
    }
    if (do_check) std::printf("check: %d failures\n", fails);
    return fails ? 1 : 0;
}
