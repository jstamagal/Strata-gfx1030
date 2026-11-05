// Slot-only parity and event microbench of the three default-off PR ports. No model files needed.
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/head_wide.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace strata::kernels;
static void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
// BEGIN FIXTURE TRANSFERS
static cudaStream_t fixture_stream = nullptr;
// Pageable vectors never reach a HIP async transfer. One pinned allocation survives the whole port;
// every bounded chunk completes before its bytes are reused or copied into an ordinary host vector.
struct PinnedTransfers {
    static constexpr size_t chunk_bytes = 1u << 20;
    cudaStream_t stream;
    unsigned char* pinned = nullptr;
    explicit PinnedTransfers(cudaStream_t s) : stream(s) {
        ck(cudaHostAlloc(reinterpret_cast<void**>(&pinned),chunk_bytes,cudaHostAllocDefault));
    }
    ~PinnedTransfers() {
        if(pinned){(void)cudaStreamSynchronize(stream);(void)cudaFreeHost(pinned);}
    }
    PinnedTransfers(const PinnedTransfers&) = delete;
    PinnedTransfers& operator=(const PinnedTransfers&) = delete;
    void upload(void* device,const void* host,size_t bytes) {
        auto* dst=static_cast<unsigned char*>(device);
        const auto* src=static_cast<const unsigned char*>(host);
        for(size_t off=0;off<bytes;){
            const size_t n=std::min(chunk_bytes,bytes-off);
            std::memcpy(pinned,src+off,n);
            ck(cudaMemcpyAsync(dst+off,pinned,n,cudaMemcpyHostToDevice,stream));
            ck(cudaStreamSynchronize(stream));
            off+=n;
        }
    }
    void download(void* host,const void* device,size_t bytes) {
        auto* dst=static_cast<unsigned char*>(host);
        const auto* src=static_cast<const unsigned char*>(device);
        for(size_t off=0;off<bytes;){
            const size_t n=std::min(chunk_bytes,bytes-off);
            ck(cudaMemcpyAsync(pinned,src+off,n,cudaMemcpyDeviceToHost,stream));
            ck(cudaStreamSynchronize(stream));
            std::memcpy(dst+off,pinned,n);
            off+=n;
        }
    }
};
static PinnedTransfers* fixture_transfers = nullptr;
template<class T> struct D {
    T* p = nullptr; size_t n;
    explicit D(size_t n_) : n(n_) { ck(cudaMalloc((void**)&p, n*sizeof(T))); }
    ~D() { if (p) {(void)cudaStreamSynchronize(fixture_stream);(void)cudaFree(p);} }
    D(const D&) = delete; D& operator=(const D&) = delete;
    void up(const std::vector<T>& x) { if (x.size()!=n) throw std::runtime_error("fixture size"); fixture_transfers->upload(p,x.data(),n*sizeof(T)); }
    std::vector<T> get() { std::vector<T> x(n); fixture_transfers->download(x.data(),p,n*sizeof(T)); return x; }
    void fill(int x=0) { ck(cudaMemsetAsync(p,x,n*sizeof(T),fixture_stream)); }
};
// END FIXTURE TRANSFERS
static int cases=0;
template<class T> static void eq(const std::vector<T>& a,const std::vector<T>& b,const char* what) {
    ++cases;
    if (a.size()!=b.size()) throw std::runtime_error(std::string("MISMATCH size ")+what);
    if (std::memcmp(a.data(),b.data(),a.size()*sizeof(T))) {
        const auto* x=reinterpret_cast<const unsigned char*>(a.data());
        const auto* y=reinterpret_cast<const unsigned char*>(b.data());
        size_t first=0;while(first<a.size()*sizeof(T) && x[first]==y[first])++first;
        std::fprintf(stderr,"MISMATCH %s: first byte=%zu element=%zu expected=0x%02x actual=0x%02x\n",what,first,first/sizeof(T),x[first],y[first]);
        throw std::runtime_error(std::string("MISMATCH ")+what);
    }
}
static void flag(const char* name,int on) { if (setenv(name,on?"1":"0",1)) throw std::runtime_error("setenv"); }
static std::mt19937 rng(3226);
static std::vector<float> randoms(size_t n,float scale=0.1f) {
    std::vector<float> v(n); std::normal_distribution<float> dist(0,scale); for(auto& x:v)x=dist(rng); return v;
}
static std::vector<uint16_t> bf16(size_t n) {
    auto x=randoms(n,0.03f); std::vector<uint16_t> y(n); for(size_t i=0;i<n;++i){uint32_t u; std::memcpy(&u,&x[i],4);y[i]=u>>16;}return y;
}
static void bench(cudaStream_t s,const char* sw,const std::string& label,const std::function<void()>& f,int reps=40) {
    cudaEvent_t a,b; ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));std::vector<double> us[2];
    for(int on=0;on<2;++on){flag(sw,on); for(int i=0;i<4;++i)f();}ck(cudaStreamSynchronize(s));
    for(int pair=0;pair<7;++pair)for(int j=0;j<2;++j){int on=j^(pair&1);flag(sw,on);ck(cudaEventRecord(a,s));
        for(int i=0;i<reps;++i)f();ck(cudaEventRecord(b,s));ck(cudaEventSynchronize(b));float ms=0;ck(cudaEventElapsedTime(&ms,a,b));us[on].push_back(ms*1000/reps);}
    for(auto& v:us)std::sort(v.begin(),v.end());
    std::printf("BENCH %s old %.3f new %.3f us/call delta %+.3f\n",label.c_str(),us[0][3],us[1][3],us[1][3]-us[0][3]);
    ck(cudaEventDestroy(a));ck(cudaEventDestroy(b));flag(sw,0);
}
static void gdn(cudaStream_t s,bool timing) {
    constexpr int S=128,HK=16,HV=48,C=S*(2*HK+HV),V=S*HV,N=2560,MT=8;
    const char* sw="STRATA_GDN_PR3226";
    static_assert(kVerifyNarrowT==8);static_assert(kVerifyMaxT==16);
    D<float> st(S*HV*S), hist(C*3), qkv(MT*C), w(C*4), h(MT*C), gate(MT*HV), beta(MT*HV), z(MT*V), gm(S), y(MT*V), x(MT*N), dt(HV), sa(HV);
    D<uint16_t> wa(HV*N),wb(HV*N);D<uint8_t> xq(MT*(V/32)*36);D<int32_t> keep(1);
    const auto state0=randoms(st.n),hist0=randoms(hist.n);
    st.up(state0);hist.up(hist0);qkv.up(randoms(qkv.n));w.up(randoms(w.n));z.up(randoms(z.n));gm.up(std::vector<float>(S,1));x.up(randoms(x.n));
    wa.up(bf16(wa.n));wb.up(bf16(wb.n));dt.up(std::vector<float>(HV,0.1f));sa.up(std::vector<float>(HV,-1));
    auto reset=[&]{st.up(state0);hist.up(hist0);h.fill(0x5a);gate.fill(0x5a);beta.fill(0x5a);y.fill(0x5a);xq.fill(0x5a);};
    auto conv=[&](int T){gdn_conv_l2_multi(hist.p,qkv.p,w.p,h.p,C,2*HK,1e-6f,T,s);};
    auto convab=[&](int T){gdn_conv_ab_multi(hist.p,qkv.p,w.p,h.p,C,2*HK,1e-6f,T,0,false,x.p,wa.p,wb.p,dt.p,sa.p,gate.p,beta.p,N,HV,s);};
    auto fused=[&](int T,bool q){if(!gdn_fused_step(st.p,hist.p,qkv.p,w.p,h.p,C,1e-6f,x.p,wa.p,wb.p,dt.p,sa.p,gate.p,beta.p,N,z.p,gm.p,1e-6f,y.p,HK,HV,T,s,q?xq.p:nullptr))throw std::runtime_error("fused GDN refused");};
    for(int T=1;T<=MT;++T){
        std::printf("GDN T=%d partial acceptance 0..%d\n",T,T);
        flag(sw,0);reset();convab(T);auto hr=h.get(),gr=gate.get(),br=beta.get();
        flag(sw,1);reset();convab(T);eq(hr,h.get(),"convab h");eq(gr,gate.get(),"convab gate");eq(br,beta.get(),"convab beta");eq(hist0,hist.get(),"convab history untouched");
        for(int on=0;on<2;++on){flag(sw,on);h.fill(0x5a);conv(T);eq(hr,h.get(),"standalone conv vs convab");}
        if(T==1){ // The live one-token window commits its convolution history in the forward launch.
            for(bool ab:{false,true}){
                auto run=[&]{if(ab)gdn_conv_ab_multi(hist.p,qkv.p,w.p,h.p,C,2*HK,1e-6f,1,0,true,x.p,wa.p,wb.p,dt.p,sa.p,gate.p,beta.p,N,HV,s);
                    else gdn_conv_l2_multi(hist.p,qkv.p,w.p,h.p,C,2*HK,1e-6f,1,s,0,true);};
                flag(sw,0);reset();run();auto h0=h.get(),c0=hist.get(),g0=gate.get(),b0=beta.get();
                flag(sw,1);reset();run();eq(h0,h.get(),"self-commit conv output");eq(c0,hist.get(),"self-commit conv history");eq(g0,gate.get(),"self-commit alpha");eq(b0,beta.get(),"self-commit beta");
            }
            reset();flag(sw,0);convab(T);
        }
        // Both QFUSE forms, every acceptance count, including zero and full rejection of the proposals.
        for(int nk=-1;nk<=T;++nk)for(int tb: {0,T/2,T})for(bool q:{false,true}){
            keep.up(std::vector<int32_t>{nk});
            auto run=[&]{gdn_step_norm_multi(st.p,h.p,C,gate.p,beta.p,z.p,gm.p,1e-6f,y.p,HK,HV,T,nk<0?nullptr:keep.p,s,tb,q?xq.p:nullptr);};
            flag(sw,0);st.up(state0);y.fill(0x5a);xq.fill(0x5a);run();auto yr=y.get(),sr=st.get();auto qr=xq.get();
            flag(sw,1);st.up(state0);y.fill(0x5a);xq.fill(0x5a);run();eq(yr,y.get(),"recurrence outputs");eq(sr,st.get(),"committed GDN state");eq(qr,xq.get(),"QFUSE bytes and guards");
            if(nk<=0)eq(state0,st.get(),"verify/zero-accept state untouched");
        }
        for(bool q:{false,true}){flag(sw,0);reset();fused(T,q);auto hr0=h.get(),g0=gate.get(),b0=beta.get(),y0=y.get();auto q0=xq.get();
            flag(sw,1);reset();fused(T,q);eq(hr0,h.get(),"fused h");eq(g0,gate.get(),"fused gates");eq(b0,beta.get(),"fused beta");eq(y0,y.get(),"fused outputs");eq(q0,xq.get(),"fused QFUSE");eq(state0,st.get(),"fused state untouched");}
        for(int nk=0;nk<=T;++nk){keep.up(std::vector<int32_t>{nk});flag(sw,0);hist.up(hist0);gdn_conv_commit(hist.p,qkv.p,C,keep.p,s);auto cr=hist.get();
            flag(sw,1);hist.up(hist0);gdn_conv_commit(hist.p,qkv.p,C,keep.p,s);eq(cr,hist.get(),"conv partial commit");}
        // Group kernel shares the optimized recurrence, including commit and groups with different acceptance.
        for(int ng:{1,2,4})for(bool commit:{false,true}){
            if (ng > T) continue;
            D<float> gs(st.n*ng);std::vector<float> init;for(int i=0;i<ng;++i)init.insert(init.end(),state0.begin(),state0.end());
            GdnGroups g;g.n=ng;D<int32_t> gkeep(ng);std::vector<int32_t> counts(ng);
            const int nt=std::max(1,T/ng);
            for(int i=0;i<ng;++i){counts[i]=i%(nt+1);g.state[i]=gs.p+i*st.n;g.first[i]=i*nt;g.ntok[i]=nt;g.keep[i]=commit?gkeep.p+i:nullptr;}
            gkeep.up(counts);
            auto run=[&]{gdn_step_norm_groups(g,h.p,C,gate.p,beta.p,z.p,gm.p,1e-6f,y.p,HK,HV,commit,s);};
            flag(sw,0);gs.up(init);y.fill(0x5a);run();auto sr=gs.get(),yr=y.get();
            flag(sw,1);gs.up(init);y.fill(0x5a);run();eq(sr,gs.get(),"groups state");eq(yr,y.get(),"groups outputs");
        }
        if(timing && (T<=3 || T==8)){
            reset();flag(sw,0);convab(T);
            bench(s,sw,"conv T="+std::to_string(T),[&]{conv(T);});
            bench(s,sw,"convab T="+std::to_string(T),[&]{convab(T);});
            for(bool q:{false,true})bench(s,sw,"rec Q="+std::to_string(q)+" T="+std::to_string(T),[&]{gdn_step_norm_multi(st.p,h.p,C,gate.p,beta.p,z.p,gm.p,1e-6f,y.p,HK,HV,T,nullptr,s,0,q?xq.p:nullptr);});
            bench(s,sw,"node_fused T="+std::to_string(T),[&]{fused(T,true);});
            keep.up(std::vector<int32_t>{T});bench(s,sw,"commit T="+std::to_string(T),[&]{gdn_step_norm_multi(st.p,h.p,C,gate.p,beta.p,z.p,gm.p,1e-6f,y.p,HK,HV,T,keep.p,s,T);});
            GdnGroups g;g.n=1;g.state[0]=st.p;g.ntok[0]=T;
            bench(s,sw,"groups T="+std::to_string(T),[&]{gdn_step_norm_groups(g,h.p,C,gate.p,beta.p,z.p,gm.p,1e-6f,y.p,HK,HV,false,s);});
        }
    }
    // Actual batched layer commit used by the engine: both state and convolution histories, all partial accepts.
    constexpr int L=19;const int64_t off=st.n,stride=off+hist.n;
    D<float> arena(stride*L),lh(L*MT*C),lq(L*MT*C),lg(L*MT*HV),lb(L*MT*HV);
    auto a0=randoms(arena.n);lh.up(randoms(lh.n));lq.up(randoms(lq.n));lg.up(std::vector<float>(lg.n,-1));lb.up(std::vector<float>(lb.n,0.5f));
    for(int T=1;T<=MT;++T)for(int nk=0;nk<=T;++nk){keep.up(std::vector<int32_t>{nk});
        auto run=[&]{if(!gdn_commit_layers(arena.p,stride,off,lq.p,MT*C,lh.p,MT*C,lg.p,lb.p,MT*HV,C,HK,HV,T,L,keep.p,s))throw std::runtime_error("batched commit refused");};
        const std::string label="batched commit whole state+history T="+std::to_string(T)+" n_keep="+std::to_string(nk);
        std::printf("BATCHED_PARITY T=%d n_keep=%d layers=%d\n",T,nk,L);
        flag(sw,0);arena.up(a0);run();auto ar=arena.get();
        flag(sw,1);arena.up(a0);run();eq(ar,arena.get(),label.c_str());
        // Also compare the unchanged batched path to the original per-layer calls, rather than just comparing
        // two flag values that now deliberately select the same full-barrier batched specialization.
        flag(sw,0);arena.up(a0);
        for(int l=0;l<L;++l){float* state=arena.p+l*stride;
            gdn_conv_commit(state+off,lq.p+l*MT*C,C,keep.p,s);
            gdn_step_norm_multi(state,lh.p+l*MT*C,C,lg.p+l*MT*HV,lb.p+l*MT*HV,z.p,gm.p,1e-6f,y.p,HK,HV,T,keep.p,s,T);
        }
        eq(ar,arena.get(),("batched vs per-layer T="+std::to_string(T)+" n_keep="+std::to_string(nk)).c_str());
        if(timing && nk==T && (T<=3||T==8))for(int layers:{17,19})
            bench(s,sw,"commit_layers L="+std::to_string(layers)+" T="+std::to_string(T),[&]{
                if(!gdn_commit_layers(arena.p,stride,off,lq.p,MT*C,lh.p,MT*C,lg.p,lb.p,MT*HV,C,HK,HV,T,layers,keep.p,s))throw std::runtime_error("batched commit bench refused");});
    }
    flag(sw,0);std::printf("PARITY GDN bitwise T=1..8 partial acceptance, fused, grouped, batched commit PASSED (%d checks)\n",cases);
}
static void head(cudaStream_t s,bool timing) {
    constexpr int NV=248320,N=2560,MT=8;const char* sw="STRATA_HEAD_NT25362";const size_t bytes=(size_t)NV*2100;
    D<uint8_t> weights(bytes+2),xq(native_q8_1_bytes(N,MT)),scratch(head_wide_scratch_bytes());
    D<float> x(MT*N),y(MT*NV);D<int32_t> out(MT);D<uint32_t> nf(MT*kNonfiniteBlocks);
    std::vector<uint8_t> hw(bytes);for(auto& v:hw)v=rng();for(size_t b=0;b<bytes/210;++b){uint16_t d=0x2400+(rng()&1023);std::memcpy(hw.data()+b*210+208,&d,2);}
    x.up(randoms(x.n,1));
    for(int align:{0,2}){fixture_transfers->upload(weights.p+align,hw.data(),bytes);
        for(int variant:{2,3})for(int T=1;T<=MT;++T){head_wide_set_variant(variant);native_quantize_q8_1(x.p,xq.p,N,T,s);
            auto run=[&]{head_wide(weights.p+align,xq.p,y.p,N,NV,T,scratch.p,out.p,nf.p,s);};
            flag(sw,0);y.fill(0x5a);out.fill(0x5a);nf.fill(0x5a);run();auto yr=y.get();auto ir=out.get();auto fr=nf.get();
            flag(sw,1);y.fill(0x5a);out.fill(0x5a);nf.fill(0x5a);run();eq(yr,y.get(),"NT every logit+guards");eq(ir,out.get(),"NT picks");eq(fr,nf.get(),"NT nonfinite flags");
            if(timing && variant==3 && align==0 && (T<=3||T==8))bench(s,sw,"head Q6_K 248320x2560 T="+std::to_string(T),run,12);
        }
    }
    head_wide_set_variant(0);flag(sw,0);std::printf("PARITY head NT bitwise all logits/picks/flags T=1..8 variants=2,3 base alignment=0,2 mod4 PASSED\n");
}
static int host_pick(const std::vector<float>& v,size_t off,int nv) {float best=-INFINITY;int id=0;for(int i=0;i<nv;++i)if(v[off+i]>best){best=v[off+i];id=i;}return id;}
static void argmax(cudaStream_t s,bool timing) {
    const char* sw="STRATA_ARGMAX_PR26812";
    for(int nv:{8191,8192,24576,24577,32767,32768,40525,65537,248320})for(int T:{1,2,3,8}){
        D<float> logits((size_t)nv*T),bias(nv);D<int32_t> out(T),hist(T*64);
        auto base=randoms(logits.n,1);std::vector<int32_t> history(hist.n);for(auto& i:history)i=rng()%nv;hist.up(history);bias.up(randoms(bias.n));
        for(int mode=0;mode<10;++mode){auto v=base;SamplerParams p;p.greedy=true;p.temperature=0;
            if(mode==1)for(auto& z:v)z=-INFINITY;
            if(mode==2)for(auto& z:v)z=std::numeric_limits<float>::quiet_NaN();
            if(mode==3)for(auto& z:v)z=-0.0f;
            if(mode==4)for(int t=0;t<T;++t){v[(size_t)t*nv+9]=INFINITY;v[(size_t)t*nv+nv-1]=INFINITY;}
            if(mode==5)for(int t=0;t<T;++t){v[(size_t)t*nv+1]=100;v[(size_t)t*nv+std::min(8192,nv/2)]=100;v[(size_t)t*nv+nv-1]=100;}
            if(mode==6){p.penalty_last_n=64;p.penalty_repeat=1.1f;p.penalty_freq=0.2f;p.penalty_present=0.3f;
                for(int t=0;t<T;++t){for(int j=0;j<32;++j)history[t*64+j]=42;history[t*64+32]=-1;history[t*64+33]=nv+1;
                    v[(size_t)t*nv+42]=8;v[(size_t)t*nv+7]=7;}
                hist.up(history);
            }
            if(mode==7)p.logit_bias=bias.p;
            if(mode==8)for(auto& z:v)z=std::numeric_limits<float>::lowest();
            if(mode==9){for(auto& z:v)z=-INFINITY;for(int t=0;t<T;++t){v[(size_t)t*nv]=NAN;v[(size_t)t*nv+nv-1]=std::numeric_limits<float>::lowest();}}
            logits.up(v);flag(sw,0);sample_tokens(logits.p,T,nv,mode==6?hist.p:nullptr,mode==6?64:0,p,out.p,s);auto ref=out.get();
            flag(sw,1);sample_tokens(logits.p,T,nv,mode==6?hist.p:nullptr,mode==6?64:0,p,out.p,s);eq(ref,out.get(),"tiled argmax exact incl penalties/bias");
            if(mode<6 || mode>=8){std::vector<int32_t> cpu(T);for(int t=0;t<T;++t)cpu[t]=host_pick(v,(size_t)t*nv,nv);eq(cpu,out.get(),"argmax independent CPU order");}
        }
        logits.up(base);SamplerParams p;p.greedy=true;p.temperature=0;
        // Capture must safely keep the old path, including on a stream that has a warm scratch cache.
        flag(sw,0);sample_tokens(logits.p,T,nv,nullptr,0,p,out.p,s);auto ref=out.get();
        flag(sw,1);cudaGraph_t graph;cudaGraphExec_t exec;ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        sample_tokens(logits.p,T,nv,nullptr,0,p,out.p,s);ck(cudaStreamEndCapture(s,&graph));ck(cudaGraphInstantiate(&exec,graph,0));
        ck(cudaGraphLaunch(exec,s));eq(ref,out.get(),"argmax capture fallback");ck(cudaGraphExecDestroy(exec));ck(cudaGraphDestroy(graph));
        if(timing && (nv==40525||nv==248320))bench(s,sw,"argmax V="+std::to_string(nv)+" T="+std::to_string(T),[&]{sample_tokens(logits.p,T,nv,nullptr,0,p,out.p,s);},200);
    }
    flag(sw,0);std::printf("PARITY tiled argmax bitwise ties/NaN/+inf/-inf/signed-zero/tails/penalties/bias/capture PASSED\n");
}
int main(int argc,char** argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    bool timing=false;std::string selected="all";
    for(int i=1;i<argc;++i){const std::string a=argv[i];
        if(a=="--bench")timing=true;
        else if(a=="--port" && i+1<argc)selected=argv[++i];
        else {std::fprintf(stderr,"usage: hip_prport [--bench] [--port all|gdn|head|argmax]\n");return 2;}
    }
    if(selected!="all" && selected!="gdn" && selected!="head" && selected!="argmax"){
        std::fprintf(stderr,"unknown port: %s\n",selected.c_str());return 2;
    }
    // Each builder invocation selects one port in a fresh process, so even a sticky device fault cannot prevent
    // the other ports from running. Default 'all' also catches and reports each port instead of aborting early.
    setenv("STRATA_GDN_SPLIT","0",1);setenv("STRATA_GDN_COMMIT_SPLIT","1",1);setenv("STRATA_ARGMAX_MULTI","0",1);
    struct Port {const char* name;void(*fn)(cudaStream_t,bool);unsigned seed;};
    const Port ports[]={{"gdn",gdn,3226},{"head",head,25362},{"argmax",argmax,26812}};
    int failures=0,total=0;
    for(const auto& p:ports){
        if(selected!="all" && selected!=p.name)continue;
        cudaStream_t s=nullptr;cases=0;rng.seed(p.seed);
        try {
            flag("STRATA_GDN_PR3226",0);flag("STRATA_HEAD_NT25362",0);flag("STRATA_ARGMAX_PR26812",0);
            head_wide_set_variant(0);head_wide_set_grid(0);
            ck(cudaStreamCreate(&s));fixture_stream=s;
            {
                PinnedTransfers transfers(s);fixture_transfers=&transfers;
                std::printf("FIXTURE_TRANSFERS %s pinned_host_bytes=%zu max_copy_bytes=%zu stream_ordered\n",p.name,PinnedTransfers::chunk_bytes,PinnedTransfers::chunk_bytes);
                p.fn(s,timing);ck(cudaStreamSynchronize(s));
                fixture_transfers=nullptr;
            }
            ck(cudaStreamDestroy(s));s=nullptr;
            std::printf("PORT_RESULT %s PASS checks=%d phase=%s\n",p.name,cases,timing?"bench":"parity");
        }catch(const std::exception& e){
            ++failures;
            std::fprintf(stderr,"PORT_RESULT %s FAIL checks=%d phase=%s: %s\n",p.name,cases,timing?"bench":"parity",e.what());
            if(s)(void)cudaStreamDestroy(s);
        }
        fixture_transfers=nullptr;fixture_stream=nullptr;total+=cases;
    }
    std::printf("PRPORT %s %d bitwise checks, %d failed ports\n",failures?"FAILED":"PASSED",total,failures);
    return failures?1:0;
}
