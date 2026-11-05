// Slot-only old/new QSA selection parity + timing at live capacity.
#include "strata/kernels/qsa_select.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
namespace k = strata::kernels;
static void ck(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
struct Dev { void* p; explicit Dev(size_t n) { ck(hipMalloc(&p, n)); } ~Dev() { hipFree(p); } };
template<class T> void upload(Dev& d, const std::vector<T>& v) { ck(hipMemcpy(d.p, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice)); }
int main(int argc, char** argv) {
    try {
        const int ctx = argc > 1 ? std::atoi(argv[1]) : 120000;
        const int nq = argc > 2 ? std::atoi(argv[2]) : 256;
        const int mode = argc > 3 ? std::atoi(argv[3]) : 0;
        if (ctx < nq || nq < 1 || nq > 256) return 2;
        auto s = k::qsa_real_shapes();
        const int64_t stride = 524288/4+2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
        std::mt19937 rng(71); std::normal_distribution<float> nd(0, 1);
        std::vector<float> keys((ctx/4+2)*128), q(nq*512), dead(128);
        for (auto& v : keys) v = mode == 1 ? 0.f : nd(rng);
        for (auto& v : q) v = nd(rng);
        for (auto& v : dead) v = nd(rng);
        // Duplicate keys give exact ties. Mode 2 spans exponent fallback.
        if (mode == 0) for (size_t i = 128; i < keys.size(); i += 17*128)
            std::copy_n(keys.data(), 128, keys.data()+i);
        if (mode == 2) { for (auto& v : keys) v *= 0x1p-26f; for (auto& v : q) v *= 0x1p26f; }
        if (mode == 3) { // nonzero, near-tied scores at the cutoff
            for (size_t b = 1; b < keys.size()/128; ++b)
                for (int j = 0; j < 128; ++j) keys[b*128+j] = keys[j] + (b%3 == 0 ? 1e-6f : 0.f);
        }
        std::vector<int32_t> steps(nq*k::kStepCount);
        for (int i = 0; i < nq; ++i) {
            auto* st = steps.data()+i*k::kStepCount; const int nkv = ctx-nq+i+1;
            st[k::kStepNKv] = nkv; st[k::kStepNBid] = nkv/4;
            st[k::kStepWidth] = (int32_t) k::qsa_selection_width(nkv, s); st[k::kStepPos] = nkv-1;
        }
        const int active = steps[(nq-1)*k::kStepCount+k::kStepNBid]+1;
        Dev dk(keys.size()*4), dq(q.size()*4), dd(128*4), ds(steps.size()*4);
        Dev ref(nq*stride*4), test(nq*stride*4), ir(nq*cap*4), it(nq*cap*4);
        const auto bytes = k::qsa_two_pass_scratch_bytes(nq, stride);
        if (!bytes) throw std::runtime_error("set STRATA_SELECT_TWO_PASS=1 for this bench");
        Dev work(bytes); upload(dk, keys); upload(dq, q); upload(dd, dead); upload(ds, steps);
        auto baseline = [&] {
            if (!k::qsa_block_scores_tc((float*)dk.p,(float*)dd.p,(float*)dq.p,(int32_t*)ds.p,nq,stride,s,(float*)ref.p,nullptr,active))
                throw std::runtime_error("baseline SIMT refused");
            k::qsa_block_topk((float*)ref.p,(int32_t*)ds.p,nq,stride,cap,s,(int32_t*)ir.p,nullptr,active);
        };
        auto candidate = [&] {
            if (!k::qsa_block_scores_two_pass((float*)dk.p,(float*)dd.p,(float*)dq.p,(int32_t*)ds.p,nq,stride,s,(float*)test.p,work.p,bytes,nullptr,active))
                throw std::runtime_error("two-pass refused");
            k::qsa_block_topk((float*)test.p,(int32_t*)ds.p,nq,stride,cap,s,(int32_t*)it.p,nullptr,active);
        };
        baseline(); candidate(); ck(hipDeviceSynchronize());
        float kernels[6]{};
        if (!k::qsa_block_scores_two_pass((float*)dk.p,(float*)dd.p,(float*)dq.p,(int32_t*)ds.p,nq,stride,s,(float*)test.p,work.p,bytes,nullptr,active,kernels))
            throw std::runtime_error("two-pass diagnostic refused");
        std::printf("QSA diagnostic kernels ms (event overhead included): quant-keys %.6f quant-queries %.6f int8-screen %.6f exact-tail %.6f cutoff %.6f exact-refine %.6f\n",kernels[0],kernels[1],kernels[2],kernels[3],kernels[4],kernels[5]);
        std::vector<int32_t> a(nq*cap), b(nq*cap);
        ck(hipMemcpy(a.data(), ir.p, a.size()*4, hipMemcpyDeviceToHost));
        ck(hipMemcpy(b.data(), it.p, b.size()*4, hipMemcpyDeviceToHost));
        size_t different = 0;
        for (int i = 0; i < nq; ++i) for (int j = 0; j < steps[i*k::kStepCount+k::kStepWidth]; ++j)
            different += a[i*cap+j] != b[i*cap+j];
        // Scores may differ by design; quantify that separately from the exact IDs.
        std::vector<float> ar(nq*stride), br(nq*stride);
        ck(hipMemcpy(ar.data(),ref.p,ar.size()*4,hipMemcpyDeviceToHost)); ck(hipMemcpy(br.data(),test.p,br.size()*4,hipMemcpyDeviceToHost));
        double err2=0, norm2=0, maxerr=0; size_t changed=0;
        for (int i=0;i<nq;++i) for (int j=0;j<=steps[i*k::kStepCount+k::kStepNBid];++j) {
            const size_t at=i*stride+j; const double d=(double)br[at]-ar[at];
            if (!std::isfinite(d)) throw std::runtime_error("nonfinite score");
            err2+=d*d; norm2+=(double)ar[at]*ar[at]; maxerr=std::max(maxerr,std::abs(d));
            changed += std::memcmp(&ar[at],&br[at],4)!=0;
        }
        if (mode != 0 && changed) throw std::runtime_error("full-refinement scores differ bitwise from baseline SIMT");
        hipEvent_t t0,t1; ck(hipEventCreate(&t0)); ck(hipEventCreate(&t1));
        auto timed=[&](auto f) { ck(hipEventRecord(t0)); for(int r=0;r<10;++r) f(); ck(hipEventRecord(t1)); ck(hipEventSynchronize(t1)); float ms; ck(hipEventElapsedTime(&ms,t0,t1)); return ms/10; };
        const float oldms=timed(baseline), newms=timed(candidate);
        ck(hipEventDestroy(t0)); ck(hipEventDestroy(t1));
        std::printf("%s QSA ctx=%d nq=%d mode=%d capacity=524288 baseline score+topk %.6f ms two-pass+topk %.6f ms speedup %.4f IDs different=%zu score bits changed=%zu max_abs=%.9g relL2=%.9g scratch=%llu\n",
            different?"FAIL":"PASS",ctx,nq,mode,oldms,newms,oldms/newms,different,changed,maxerr,std::sqrt(err2/std::max(norm2,1e-30)),(unsigned long long)bytes);
        return different ? 1 : 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
}
