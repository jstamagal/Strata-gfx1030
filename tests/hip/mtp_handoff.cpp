// Slot-only tests: system-scope progress, lost publication, stale generation, abort, sticky error and metadata.
#include <cuda_runtime.h>
#include "strata/kernels/mtp_handoff.hpp"
#include "strata/kernels/elementwise.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <thread>
#include <vector>
using namespace strata::kernels;
#define CHECK(x) do { const auto _rc=(x); if(_rc!=cudaSuccess) { std::fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(_rc)); std::exit(2); } } while(0)
static void require(bool ok, const char* label) { if(!ok) { std::fprintf(stderr,"handoff FAILED: %s\n",label); std::exit(1); } }
static void bounded_host_join(cudaStream_t s, MtpTailStatus* status) {
    cudaEvent_t e; CHECK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming)); CHECK(cudaEventRecord(e,s));
    const auto begin=std::chrono::steady_clock::now();
    for (;;) {
        const auto q=cudaEventQuery(e);
        if (q==cudaSuccess) break;
        CHECK(q==cudaErrorNotReady ? cudaSuccess : q);
        const auto age=std::chrono::steady_clock::now()-begin;
        if (age>std::chrono::milliseconds(250)) std::atomic_ref<uint32_t>(status->abort).store(1,std::memory_order_seq_cst);
        if (age>std::chrono::seconds(2)) { std::fputs("handoff FAILED: GPU did not honor timeout/abort\n",stderr); std::_Exit(1); }
        std::this_thread::yield();
    }
    CHECK(cudaEventDestroy(e));
}
int main() {
    MtpTailStatus *h=nullptr,*d=nullptr;
    CHECK(cudaHostAlloc((void**)&h,sizeof(*h),cudaHostAllocMapped|cudaHostAllocPortable));
    CHECK(cudaHostGetDevicePointer((void**)&d,h,0)); new(h) MtpTailStatus{};
    cudaStream_t a,b; CHECK(cudaStreamCreateWithFlags(&a,cudaStreamNonBlocking)); CHECK(cudaStreamCreateWithFlags(&b,cudaStreamNonBlocking));
    float *in=nullptr,*out=nullptr;
    CHECK(cudaMalloc(&in,16)); CHECK(cudaMalloc(&out,16)); CHECK(cudaMemset(in,0x3f,16));
    auto progress=[&](MtpTailPoint point,uint32_t gen,uint32_t expected) {
        mtp_tail_wait(d,gen,point,1000000,a);
        copy_from_mapped(out,in,4,a);  // queued AFTER the wait: proves a missing publish did not strand the stream
        bounded_host_join(a,h);
        require(h->error==expected,"timeout/abort status");
        unsigned x[4]; CHECK(cudaMemcpy(x,out,16,cudaMemcpyDeviceToHost));
        require(x[0]==0x3f3f3f3fu,"consumer after wait never ran");
    };
    for (auto point : {MtpTailPoint::Verify,MtpTailPoint::Copy,MtpTailPoint::Round}) {
        *h=MtpTailStatus{}; std::atomic_thread_fence(std::memory_order_seq_cst);
        progress(point,7,MtpTailTimeout);
        *h=MtpTailStatus{}; h->abort=1; std::atomic_thread_fence(std::memory_order_seq_cst);
        progress(point,7,MtpTailAbort);
    }
    *h=MtpTailStatus{}; h->ready=6; std::atomic_thread_fence(std::memory_order_seq_cst);
    progress(MtpTailPoint::Round,7,MtpTailTimeout);
    mtp_tail_publish(d,7,MtpTailPoint::Round,false,b); bounded_host_join(b,h);
    progress(MtpTailPoint::Round,7,MtpTailTimeout);  // late publisher cannot clear a timeout
    for (unsigned gen=8;gen<40;++gen) {
        *h=MtpTailStatus{}; std::atomic_thread_fence(std::memory_order_seq_cst);
        mtp_tail_wait(d,gen,MtpTailPoint::Verify,100000000,a);
        mtp_tail_publish(d,gen,MtpTailPoint::Verify,false,b);
        bounded_host_join(a,h); bounded_host_join(b,h);
        require(h->error==0 && h->verify_ready==gen,"cross-stream release/acquire generation");
    }
    int32_t *pick,*tok,*step,*pos,*row;
    CHECK(cudaMalloc(&pick,16*4)); CHECK(cudaMalloc(&tok,16*4)); CHECK(cudaMalloc(&step,32*4*4));
    CHECK(cudaMalloc(&pos,32*4*4)); CHECK(cudaMalloc(&row,2*4));
    for (int T=1;T<=16;++T) for (int selected=0;selected<T;++selected) {
        MtpTailParams p; p.T=T; p.max_t=16; p.heads=4; p.vocab=1000; p.position=4096;
        std::vector<int32_t> picks(T);
        for (int i=0;i<T;++i) { p.proposed[i]=100+i; picks[i]=101+i; }
        if (selected<T-1) picks[selected]=500;
        CHECK(cudaMemcpy(pick,picks.data(),T*4,cudaMemcpyHostToDevice));
        *h=MtpTailStatus{};
        mtp_tail_prepare(p,pick,tok,step,pos,row,d,a); bounded_host_join(a,h);
        int32_t r[2], st[128], ps[128], tk[16];
        CHECK(cudaMemcpy(r,row,8,cudaMemcpyDeviceToHost)); CHECK(cudaMemcpy(st,step,sizeof st,cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(ps,pos,sizeof ps,cudaMemcpyDeviceToHost)); CHECK(cudaMemcpy(tk,tok,T*4,cudaMemcpyDeviceToHost));
        require(r[0]==selected && r[1]==0 && h->row==selected,"selected row");
        for (int i=0;i<T;++i) require(tk[i]==picks[i],"target token copy");
        require(st[31*4]==4096+selected && ps[31*4]==4096+selected,"round0 selected position");
    }
    for (unsigned gen=40;gen<72;++gen) {
        *h=MtpTailStatus{}; std::atomic_thread_fence(std::memory_order_seq_cst);
        MtpTailParams p; p.T=4; p.max_t=16; p.heads=4; p.vocab=1000;
        int32_t picks[4]={101,102,103,104};
        for (int i=0;i<4;++i) p.proposed[i]=100+i;
        CHECK(cudaMemcpy(pick,picks,sizeof picks,cudaMemcpyHostToDevice));
        mtp_tail_wait(d,gen,MtpTailPoint::Verify,100000000,a);
        copy_i32_from_mapped((int32_t*)out,&d->row,1,a);
        mtp_tail_prepare(p,pick,tok,step,pos,row,d,b);
        mtp_tail_publish(d,gen,MtpTailPoint::Verify,false,b);
        bounded_host_join(a,h); bounded_host_join(b,h);
        int32_t actual=-1; CHECK(cudaMemcpy(&actual,out,4,cudaMemcpyDeviceToHost));
        require(!h->error && actual==3,"published metadata must precede ready at system scope");
    }
    const uint32_t bits[4]={0x7f800001u,0x80000000u,0x7fc00000u,1u};
    CHECK(cudaMemcpy(in,bits,16,cudaMemcpyHostToDevice));
    for (bool failed : {false,true}) {
        *h=MtpTailStatus{}; if (failed) h->error=MtpTailTimeout;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        mtp_tail_copy(out,in,4,d,a); bounded_host_join(a,h);
        uint32_t got[4]; CHECK(cudaMemcpy(got,out,16,cudaMemcpyDeviceToHost));
        for (int i=0;i<4;++i) require(got[i]==(failed ? 0u : bits[i]),"residual transport exact / zeros after error");
    }
    *h=MtpTailStatus{};
    const int32_t invalid=-1; CHECK(cudaMemcpy(pick,&invalid,4,cudaMemcpyHostToDevice));
    MtpTailParams bad; bad.T=1; bad.max_t=16; bad.heads=4; bad.vocab=1000;
    mtp_tail_prepare(bad,pick,tok,step,pos,row,d,a);
    mtp_tail_copy(out,in,4,d,a); bounded_host_join(a,h);
    int32_t token=-1; uint32_t zero=1;
    CHECK(cudaMemcpy(&token,tok,4,cudaMemcpyDeviceToHost)); CHECK(cudaMemcpy(&zero,out,4,cudaMemcpyDeviceToHost));
    require(h->error==MtpTailInvalid && token==0 && zero==0,"invalid metadata fails closed with safe dummy inputs");
    std::puts("MTP handoff PASSED: every ready point loses a publish without wedging; abort, stale generation, sticky errors; cross-stream data publication; all T/row metadata; bitwise residual transport and safe failure inputs");
    for (auto p : {pick,tok,step,pos,row}) CHECK(cudaFree(p));
    CHECK(cudaFree(in)); CHECK(cudaFree(out)); CHECK(cudaStreamDestroy(a)); CHECK(cudaStreamDestroy(b)); CHECK(cudaFreeHost(h));
}
