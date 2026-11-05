// Integer/control-only rendezvous. MTP projections, reductions and sampling remain in their existing graphs.
#include <cuda_runtime.h>
#include "strata/kernels/mtp_handoff.hpp"
#include <stdexcept>
namespace strata::kernels {
namespace {
__device__ uint32_t relaxed(const uint32_t* p) {
#if defined(__HIPCC__)
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return atomicAdd(const_cast<uint32_t*>(p),0u);
#endif
}
__device__ uint32_t acquire_ready(const uint32_t* p) {
#if defined(__HIPCC__)
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    const uint32_t value=atomicAdd(const_cast<uint32_t*>(p),0u); __threadfence_system(); return value;
#endif
}
__device__ void release(uint32_t* p, uint32_t v) {
#if defined(__HIPCC__)
    __hip_atomic_store(p,v,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
#else
    __threadfence_system(); atomicExch(p,v);
#endif
}
__device__ void fail(MtpTailStatus* s, uint32_t bit) {
#if defined(__HIPCC__)
    __hip_atomic_fetch_or(&s->error,bit,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
#else
    atomicOr(&s->error,bit); __threadfence_system();
#endif
}
__device__ uint64_t now_ns() {
#if defined(STRATA_HIP_GFX906)
    return wall_clock64()*40ull;
#elif defined(__HIPCC__)
    return wall_clock64()*10ull;  // same fixed wall clock as verify_kernels.cu's bounded hand-off
#else
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
#endif
}
__global__ void prepare_kernel(MtpTailParams p, const int32_t* picks, int32_t* tok, int32_t* step,
                               int32_t* pos, int32_t* row, MtpTailStatus* status) {
    if (threadIdx.x) return;
    const bool valid=!relaxed(&status->error) && !relaxed(&status->abort);
    const int a=valid ? mtp_tail_row(p.proposed,picks,p.T) : 0;
    row[0]=a; row[1]=0;
    for (int r=0;r<2*p.max_t;++r) {
        const int64_t cell=r==2*p.max_t-1 ? p.position+a : p.position+r;
        step[r*4+0]=(int32_t)cell; step[r*4+1]=(int32_t)(cell+1);
        step[r*4+2]=(int32_t)((cell+1)/4); step[r*4+3]=(int32_t)(cell+1);
        for (int h=0;h<p.heads;++h) pos[r*p.heads+h]=(int32_t)cell;
    }
    for (int r=0;r<p.T;++r) {
        const int32_t t=valid ? picks[r] : 0;
        if (t<0 || t>=p.vocab) { tok[r]=0; fail(status,MtpTailInvalid); }
        else tok[r]=t;
    }
    status->row=a;
    __threadfence_system();   // metadata and the diagnostic selected row precede all later ready publications
}
__global__ void copy_kernel(uint4* dst, const uint4* src, int64_t n, MtpTailStatus* status) {
    const bool valid=!relaxed(&status->error) && !relaxed(&status->abort);
    for (int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(int64_t)gridDim.x*blockDim.x)
        dst[i]=valid ? src[i] : uint4{0,0,0,0};
}
__device__ uint32_t* word(MtpTailStatus* s, MtpTailPoint point) {
    return point==MtpTailPoint::Verify ? &s->verify_ready : point==MtpTailPoint::Copy ? &s->copy_ready : &s->ready;
}
__global__ void publish_kernel(MtpTailStatus* status, uint32_t generation, MtpTailPoint point, bool drop) {
    if (!drop) release(word(status,point),generation);
}
__global__ void wait_kernel(MtpTailStatus* status, uint32_t generation, MtpTailPoint point, uint64_t timeout_ns) {
    const uint64_t start=now_ns();
    // Poll without an acquire fence on EVERY iteration (that repeatedly invalidates GL0/GL1 on gfx1030).
    // The matching generation cannot be recycled until this consumer's stream/event has retired.
    while (relaxed(word(status,point))!=generation) {
        if (relaxed(&status->abort)) { fail(status,MtpTailAbort); return; }
        if (now_ns()-start>=timeout_ns) { fail(status,MtpTailTimeout); return; }
#if defined(__HIPCC__)
        __builtin_amdgcn_s_sleep(1);
#endif
    }
    if (acquire_ready(word(status,point))!=generation) { fail(status,MtpTailInvalid); return; }
    if (relaxed(&status->abort)) fail(status,MtpTailAbort);
}
void check() {
    const auto e=cudaGetLastError();
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
}  // namespace
void mtp_tail_prepare(const MtpTailParams& p, const int32_t* picks, int32_t* tok, int32_t* step,
                      int32_t* pos, int32_t* row, MtpTailStatus* status, void* stream) {
    if (p.T<1 || p.T>kMtpTailRows || p.T>p.max_t || p.max_t>kMtpTailRows || p.heads<1 || p.vocab<1)
        throw std::runtime_error("mtp tail: invalid metadata shape");
    prepare_kernel<<<1,1,0,(cudaStream_t)stream>>>(p,picks,tok,step,pos,row,status); check();
}
void mtp_tail_copy(float* dst, const float* src, int64_t floats, MtpTailStatus* status, void* stream) {
    if (floats<=0 || (floats&3) || ((uintptr_t)dst&15) || ((uintptr_t)src&15))
        throw std::runtime_error("mtp tail: residual copy needs aligned float4 rows");
    const int64_t n=floats/4;
    const unsigned blocks=(unsigned)((n+255)/256<64 ? (n+255)/256 : 64);
    copy_kernel<<<blocks,256,0,(cudaStream_t)stream>>>((uint4*)dst,(const uint4*)src,n,status); check();
}
void mtp_tail_publish(MtpTailStatus* status, uint32_t generation, MtpTailPoint point, bool drop, void* stream) {
    publish_kernel<<<1,1,0,(cudaStream_t)stream>>>(status,generation,point,drop); check();
}
void mtp_tail_wait(MtpTailStatus* status, uint32_t generation, MtpTailPoint point, uint64_t timeout_ns, void* stream) {
    if (!timeout_ns) throw std::runtime_error("mtp tail: an unbounded wait is forbidden");
    wait_kernel<<<1,1,0,(cudaStream_t)stream>>>(status,generation,point,timeout_ns); check();
}
}  // namespace strata::kernels
