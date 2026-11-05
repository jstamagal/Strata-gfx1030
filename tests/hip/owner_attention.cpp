// Owner 0eac777b4: numerical parity and live-shape latency, no model needed.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace k = strata::kernels;
static void ck(hipError_t e) { if (e != hipSuccess) { std::fprintf(stderr, "%s\n", hipGetErrorString(e)); std::exit(2); } }
struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(hipMalloc(&p, n)); }
    ~Dev() { if (p) hipFree(p); }
    template<class T> T* as() const { return (T*) p; }
};
template<class T> static void up(Dev& d, const std::vector<T>& h) { ck(hipMemcpy(d.p, h.data(), h.size()*sizeof(T), hipMemcpyHostToDevice)); }
static double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double e=0, v=0;
    for (size_t i=0;i<a.size();++i) { if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        e += double(a[i]-b[i])*(a[i]-b[i]); v += double(b[i])*b[i]; }
    return std::sqrt(e/std::max(v, 1e-30));
}
int main() {
    hipDeviceProp_t prop{}; ck(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName,"gfx103",6)) { std::puts("owner attention requires gfx103x"); return 77; }
    const auto s=k::qsa_real_shapes();
    constexpr int D=256, H=24, KH=2;
    bool all=true;
    std::mt19937 rng(51); std::normal_distribution<float> nd(0,1);
    // 36K / 120K physical pools, sparse target (2051) and drafter window (32768).
    for (int ctx : {36864,122880}) {
        const int pages=(ctx+(int)s.page_size-1)/(int)s.page_size;
        const int rows=pages*(int)s.page_size*KH;
        std::vector<int8_t> codes((size_t)rows*D);
        for (auto& x:codes) x=(int8_t)(int(rng()%255)-127);
        std::vector<uint16_t> scales((size_t)rows*(D/k::KV_Q8_GROUP),0x2000); // 1/128
        std::vector<int32_t> table(pages); for(int i=0;i<pages;++i) table[i]=(i*17)%pages;
        // Use a permutation for these power-of-two/multiple-of-three page counts.
        for(int i=0;i<pages;++i) table[i]=pages-1-i;
        if(pages>4) table[3]=-1;
        Dev dk(codes.size()), dv(codes.size()), ds(scales.size()*2), dt(table.size()*4);
        up(dk,codes); std::reverse(codes.begin(),codes.end()); up(dv,codes); up(ds,scales); up(dt,table);
        k::QsaAttnPools p{}; p.k_q=dk.as<int8_t>();p.v_q=dv.as<int8_t>();p.k_scale=ds.as<uint16_t>();p.v_scale=ds.as<uint16_t>();p.page_table=dt.as<int32_t>();
        for(int cap : {2051,32768}) for(int T : {1,2,3}) {
            const size_t n=(size_t)T*H*D;
            std::vector<float> q(n), qr(n), a(n), b(n), c(n);
            for(auto& x:q) x=nd(rng);
            std::fill(q.begin(),q.begin()+32,0.f); // zero block
            // Independent CPU query quantizer; FP32 attention on its dequantized Q
            // is the numerical oracle for the integer dot, not an error allowance for bad indexing.
            for(size_t at=0;at<n;at+=32) {
                float am=0;for(int j=0;j<32;++j) am=std::max(am,std::fabs(q[at+j]));
                const float id=am>0?127.f/am:0.f, d=am/127.f;
                for(int j=0;j<32;++j) qr[at+j]=std::clamp((int)std::nearbyint(q[at+j]*id),-127,127)*d;
            }
            std::vector<int32_t> ids((size_t)T*cap), steps((size_t)T*k::kStepCount,0);
            for(int t=0;t<T;++t) {
                int width=cap-(t==1?7:0);
                steps[t*k::kStepCount+k::kStepWidth]=width;
                steps[t*k::kStepCount+k::kStepNKv]=ctx;
                for(int j=0;j<cap;++j) ids[(size_t)t*cap+j]=(int)(((long long)j*(ctx-1))/cap);
            }
            Dev dq(n*4), dr(n*4), di(ids.size()*4), dst(steps.size()*4), out(n*4);
            const size_t sf=(size_t)k::qsa_decode_attn_scratch_floats(cap,s)*T;
            Dev scratch(sf*4);
            up(dq,q);up(dr,qr);up(di,ids);up(dst,steps);
            auto run=[&](int variant,const float* qq) {
                k::qsa_decode_attn_chunks_only(qq,p,di.as<int32_t>(),dst.as<int32_t>(),cap,s,scratch.as<float>(),T,variant,nullptr);
                k::qsa_decode_attn_merge_only(dst.as<int32_t>(),cap,s,scratch.as<float>(),out.as<float>(),T,1,nullptr);
            };
            run(1,dr.as<float>());ck(hipMemcpy(b.data(),out.p,n*4,hipMemcpyDeviceToHost));
            run(1,dq.as<float>());ck(hipMemcpy(c.data(),out.p,n*4,hipMemcpyDeviceToHost));
            run(2,dq.as<float>());ck(hipMemcpy(a.data(),out.p,n*4,hipMemcpyDeviceToHost));
            const double ar=rel(a,b), qrerr=rel(a,c);
            bool pass=ar<3e-5 && qrerr<0.03;
            // Graph capture must select and replay the same integer kernel.
            hipStream_t st;ck(hipStreamCreate(&st));
            ck(hipStreamBeginCapture(st,hipStreamCaptureModeGlobal));
            k::qsa_decode_attn_batch(dq.as<float>(),p,di.as<int32_t>(),dst.as<int32_t>(),cap,s,scratch.as<float>(),out.as<float>(),T,st);
            hipGraph_t graph;ck(hipStreamEndCapture(st,&graph));hipGraphExec_t exec;
            ck(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));ck(hipGraphLaunch(exec,st));ck(hipStreamSynchronize(st));
            ck(hipMemcpy(b.data(),out.p,n*4,hipMemcpyDeviceToHost));
            const bool graph_same=std::memcmp(a.data(),b.data(),n*4)==0;
            pass &= graph_same;all &= pass;
            std::printf("PARITY owner QK ctx=%d cap=%d T=%d arithmetic_rel=%.3g Q_round_rel=%.3g graph_bitwise=%d %s\n",ctx,cap,T,ar,qrerr,graph_same,pass?"PASS":"FAIL");
            hipGraphExecDestroy(exec);hipGraphDestroy(graph);hipStreamDestroy(st);
            for(int v : {1,2}) {
                // Seven event batches, median (both include the unchanged merge).
                std::vector<float> us;
                for(int r=0;r<7;++r) {
                    hipEvent_t e0,e1;ck(hipEventCreate(&e0));ck(hipEventCreate(&e1));
                    ck(hipEventRecord(e0));for(int z=0;z<20;++z) run(v,dq.as<float>());
                    ck(hipEventRecord(e1));ck(hipEventSynchronize(e1));float ms=0;ck(hipEventElapsedTime(&ms,e0,e1));
                    us.push_back(ms*50.f);hipEventDestroy(e0);hipEventDestroy(e1);
                }
                std::sort(us.begin(),us.end());
                std::printf("BENCH owner QK ctx=%d selected=%d T=%d variant=%d median_us=%.3f\n",ctx,cap,T,v,us[3]);
            }
        }
    }
    std::puts(all?"owner_attention PASSED":"owner_attention FAILED");return all?0:1;
}
