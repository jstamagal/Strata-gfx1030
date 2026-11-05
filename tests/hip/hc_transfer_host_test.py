#!/usr/bin/env python3
"""CPU/ASan/UBSan regression of the real HC staging, bench uploads and weight loader. No HIP library/device."""
from pathlib import Path
import argparse
import os
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'scratch' / 'hc-transfer-host-test'
OUT.mkdir(parents=True, exist_ok=True)
p = argparse.ArgumentParser()
p.add_argument('--pack', type=Path)
p.add_argument('--small', action='store_true', help='small header-only host unit test; no HIP or fixture compilation')
args = p.parse_args()
if args.small and args.pack:
    p.error('--small and --pack are separate test sizes')
# Catch new raw host-transfer call sites, including the self-test that the bench runs before its own fixtures.
for name in ('src/kernels/hc_i8_bench.cpp', 'src/kernels/cuda/fused_gr.cu', 'src/core/weights.cpp'):
    text = (ROOT / name).read_text()
    calls = re.findall(r'cudaMemcpy(?:2D)?(?:Async)?\s*\([^;]+;', text)
    assert all('cudaMemcpyDeviceToDevice' in call for call in calls), (name, calls)
native = (ROOT / 'src/core/native_dense.cpp').read_text().split('if (hc_q8_env())', 1)[1]
assert not re.search(r'cudaMemcpy(?:2D)?(?:Async)?\s*\(', native)

STUB = r'''
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using cudaError_t=int; using cudaStream_t=void*; using cudaEvent_t=void*;
constexpr int cudaSuccess=0,cudaErrorInvalidValue=11,cudaHostAllocDefault=0,cudaHostAllocPortable=1,cudaEventDisableTiming=2;
constexpr int cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2,cudaMemcpyDeviceToDevice=3;
constexpr int cudaMemoryTypeHost=1,cudaMemoryTypeDevice=2;
struct cudaPointerAttributes { int type=0; };
struct cudaDeviceProp { char name[256]; };
struct Alloc { unsigned char* raw; unsigned char* p; size_t n; bool pin; int device; };
struct Op { void* dst; const void* src; size_t n; cudaStream_t stream; bool host; };
inline std::vector<Alloc> allocations;
inline std::vector<Op> pending;
inline size_t chunks=0, max_chunk=0, up_bytes=0, down_bytes=0, attrs=0, pin_allocs=0;
inline int current_device=0;
inline bool wrong_attributes=false, damage_canary=false, fail_sync=false;
inline bool contains(const void* ptr,size_t n,bool pin) {
    auto a=(uintptr_t)ptr;
    for(auto x:allocations){auto b=(uintptr_t)x.p;if(x.pin==pin && a>=b && a-b<=x.n && n<=x.n-(a-b))return true;}
    return false;
}
inline int allocate(void** p,size_t n,bool pin) {
    auto* raw=(unsigned char*)std::malloc(n+128);assert(raw);std::memset(raw,0xa5,n+128);
    *p=raw+64;allocations.push_back({raw,raw+64,n,pin,current_device});pin_allocs+=pin;return 0;
}
inline int release(void* p,bool pin) {
    assert(pending.empty());
    auto i=std::find_if(allocations.begin(),allocations.end(),[&](auto x){return x.p==p;});
    assert(i!=allocations.end() && i->pin==pin);
    for(int j=0;j<64;++j)assert(i->raw[j]==0xa5 && i->p[i->n+j]==0xa5);
    std::free(i->raw);allocations.erase(i);return 0;
}
inline int cudaMalloc(void** p,size_t n){return allocate(p,n,false);}
inline int cudaFree(void* p){return release(p,false);}
inline int cudaHostAlloc(void** p,size_t n,unsigned flags){assert(flags==0 || flags==1);return allocate(p,n,true);}
inline int cudaFreeHost(void* p){return release(p,true);}
inline int cudaGetDevice(int* d){*d=current_device;return 0;}
inline int cudaSetDevice(int d){current_device=d;return 0;}
inline int cudaPointerGetAttributes(cudaPointerAttributes* a,const void* p) {
    ++attrs;a->type=(!wrong_attributes && contains(p,1,true))?cudaMemoryTypeHost:cudaMemoryTypeDevice;return 0;
}
inline int cudaMemcpyAsync(void* dst,const void* src,size_t n,int kind,cudaStream_t stream) {
    const bool host=kind!=cudaMemcpyDeviceToDevice;
    if(host){assert(n>0 && n<=1048576);assert(std::none_of(pending.begin(),pending.end(),[](auto p){return p.host;}));
        assert(contains(dst,n,kind==cudaMemcpyDeviceToHost));assert(contains(src,n,kind==cudaMemcpyHostToDevice));
        ++chunks;max_chunk=std::max(max_chunk,n);(kind==cudaMemcpyHostToDevice?up_bytes:down_bytes)+=n;
    } else {assert(contains(dst,n,false));assert(contains(src,n,false));}
    pending.push_back({dst,src,n,stream,host});return 0;
}
inline int cudaStreamSynchronize(cudaStream_t stream) {
    if(fail_sync)return cudaErrorInvalidValue;
    for(auto p:pending){assert(p.stream==stream);std::memcpy(p.dst,p.src,p.n);
        if(p.host && damage_canary){auto* pin=(unsigned char*)(contains(p.src,p.n,true)?const_cast<void*>(p.src):p.dst);pin[-1]^=1;}}
    pending.clear();return 0;
}
inline int cudaDeviceSynchronize(){fail_sync=false;while(!pending.empty())cudaStreamSynchronize(pending.front().stream);return 0;}
inline int cudaMemcpy(void*,const void*,size_t,int){assert(false && "raw synchronous host transfer");return 11;}
inline int cudaMemcpy2DAsync(void* dst,size_t dp,const void* src,size_t sp,size_t w,size_t h,int kind,cudaStream_t stream) {
    assert(kind==cudaMemcpyDeviceToDevice);
    for(size_t r=0;r<h;++r)cudaMemcpyAsync((char*)dst+r*dp,(const char*)src+r*sp,w,kind,stream);return 0;
}
inline int cudaGetLastError(){return 0;}
inline const char* cudaGetErrorString(int){return "CPU mock";}
inline int cudaMemGetInfo(size_t* f,size_t* t){*f=*t=64ull<<30;return 0;}
inline int cudaEventCreateWithFlags(cudaEvent_t* p,unsigned){*p=std::malloc(1);return 0;}
inline int cudaEventDestroy(cudaEvent_t p){std::free(p);return 0;}
inline int cudaEventRecord(cudaEvent_t,cudaStream_t){return 0;}
inline int cudaStreamWaitEvent(cudaStream_t,cudaEvent_t,unsigned){return 0;}
int cudaGetDeviceProperties(cudaDeviceProp*,int);
int cudaMemset(void*,int,size_t);
int cudaStreamCreate(cudaStream_t*);
int cudaEventCreate(cudaEvent_t*);
int cudaEventSynchronize(cudaEvent_t);
int cudaEventElapsedTime(float*,cudaEvent_t,cudaEvent_t);
struct EndCheck { ~EndCheck(){assert(allocations.empty() && pending.empty());std::puts("HC PINNED HOST CLEANUP PASS: no allocations or deferred DMA left");} };
inline EndCheck end_check;
'''
MAIN = r'''
#include "strata/core/hc_rows.hpp"
#ifndef HC_SMALL_TEST
#define main hc_bench_gpu_main
#include "src/kernels/hc_i8_bench.cpp"
#undef main
namespace strata::platform { void advise_willneed(int,uint64_t,uint64_t){} }
#endif
using namespace strata::core;
#ifndef HC_SMALL_TEST
template<class T> void rows_same(const std::vector<T>& h,const T* device,int cols,int pad) {
    const size_t row=(size_t)cols*sizeof(T),pitch=row+pad,rows=h.size()/cols;
    for(size_t r=0;r<rows;++r){assert(std::memcmp((const char*)device+r*pitch,h.data()+r*cols,row)==0);
        for(size_t j=row;j<pitch;++j)assert(((const unsigned char*)device)[r*pitch+j]==0xa5);}
    std::vector<T> got(h.size());assert(hc_download_rows(got.data(),device,row,rows,pitch)==0);assert(got==h);
}
#endif
int main(int argc,char** argv) {
    setenv("STRATA_HC_PIN_CHECK","1",1);
    auto stream=(cudaStream_t)uintptr_t(7);
    size_t exact=0;
    for(size_t n:{size_t(0),size_t(1),size_t(4095),size_t(4096),size_t(1048575),size_t(1048576),size_t(1048577),size_t(62103552)}) {
#ifdef HC_SMALL_TEST
        if(n>2*1048576)continue;
#endif
        unsigned char* device=nullptr;assert(cudaMalloc((void**)&device,n)==0);
        {
            std::vector<unsigned char> src(n);for(size_t i=0;i<n;++i)src[i]=(17*i+31)&255;
            assert(hc_host_upload(device,src.data(),n,stream)==0);assert(pending.empty());
        } // source may die or be reclaimed now, never while HIP is reading it
        std::vector<unsigned char> churn(n,0x42),got(n+128,0x37);
        assert(hc_host_download(got.data()+64,device,n,stream)==0);assert(pending.empty());
        for(size_t i=0;i<n;++i)assert(got[i+64]==((17*i+31)&255));
        for(size_t j=0;j<64;++j)assert(got[j]==0x37 && got[n+64+j]==0x37);
        cudaFree(device);exact+=n;
    }
    assert(up_bytes==exact && down_bytes==exact && max_chunk==1048576);
    // Row boundaries and gaps cross 1 MiB chunks, including the live down/up geometries for BF16 and both int8 forms.
#ifdef HC_SMALL_TEST
    const std::vector<std::pair<size_t,size_t>> shapes={{20480,53},{640,1700},{10240,107},{320,3400},{37,29000}};
#else
    const std::vector<std::pair<size_t,size_t>> shapes={{20480,320},{640,10240},{10240,320},{320,10240},{37,40001}};
#endif
    for(auto shape:shapes)
        for(size_t pad:{size_t(0),size_t(64),size_t(128),size_t(256)}) {
            auto [row,rows]=shape;size_t pitch=row+pad;
            std::vector<unsigned char> host(row*rows),out(host.size());for(size_t i=0;i<host.size();++i)host[i]=(13*i+7)&255;
            void* device=nullptr;cudaMalloc(&device,pitch*rows);
            assert(hc_upload_rows(device,pitch,host.data(),row,rows,0xa5,stream)==0);
            for(size_t r=0;r<rows;++r){assert(std::memcmp((char*)device+r*pitch,host.data()+r*row,row)==0);
                for(size_t c=row;c<pitch;++c)assert(((unsigned char*)device)[r*pitch+c]==0xa5);}
            assert(hc_download_rows(out.data(),device,row,rows,pitch,stream)==0);assert(out==host);cudaFree(device);
        }
    assert(pin_allocs==1); // repeated copies reuse one port/device-lifetime pinned buffer
    current_device=1;
    void* d=nullptr;cudaMalloc(&d,17);unsigned char h[17]={};
    assert(hc_host_upload(d,h,17,stream)==0);assert(hc_host_download(h,d,17,stream)==0);cudaFree(d);
    assert(pin_allocs==2);current_device=0;
    // Attribute mismatch and canary damage fail in release builds; failed sync forbids reuse until shutdown drains it.
    cudaMalloc(&d,17);
    {
        HcHostStaging local(0);wrong_attributes=true;size_t before=chunks;
        assert(local.copy(d,h,17,1,17,true,0,stream)==cudaErrorInvalidValue);assert(chunks==before);
        wrong_attributes=false;assert(local.copy(d,h,17,1,17,true,0,stream)==cudaErrorInvalidValue);
    }
    {
        HcHostStaging local(0);damage_canary=true;
        assert(local.copy(d,h,17,1,17,true,0,stream)==cudaErrorInvalidValue);damage_canary=false;assert(pending.empty());
    }
    {
        HcHostStaging local(0);fail_sync=true;
        assert(local.copy(d,h,17,1,17,true,0,stream)==cudaErrorInvalidValue);size_t before=chunks;
        assert(local.copy(d,h,17,1,17,true,0,stream)==cudaErrorInvalidValue);assert(chunks==before);
    }
    assert(pending.empty());cudaFree(d);
#ifndef HC_SMALL_TEST
    if(argc>1) {
        int uploads=0, checks=0;
        for(int layer:{0,24,25,40,47}) {
            Host host;assert(load_pack(argv[1],layer,host));quantize(host);
            for(int pad:{0,64,128,256}) {
                Dev dev=upload(host,pad);
                rows_same(host.wd,dev.wd,D,pad);rows_same(host.wu,dev.wu,LR,pad);
                rows_same(host.qd,dev.qd,D,pad);rows_same(host.qu,dev.qu,LR,pad);
                rows_same(host.qd16,dev.qd16,D,pad);rows_same(host.qu16,dev.qu16,LR,pad);
                rows_same(host.wi,dev.wi,D,0);rows_same(host.wn,dev.wn,D,0);
                rows_same(host.sd,dev.sd,D/32,0);rows_same(host.su,dev.su,LR/32,0);
                rows_same(host.sd16,dev.sd16,D/16,0);rows_same(host.su16,dev.su16,LR/16,0);
                release(dev);++uploads;
                assert(check_upload(argv[1],layer,pad,stream)==0);checks+=3;
            }
        }
        std::printf("HC REAL FIXTURES PASS: %d bench layer/pad uploads, %d loader/REQ8 combinations, BF16/int8/scales/packed readers bitwise\n",uploads,checks);
    }
#endif
    assert(std::none_of(allocations.begin(),allocations.end(),[](auto x){return !x.pin;}));
    std::printf("HC PINNED HOST TEST PASS: chunks=%zu max_chunk=%zu attribute_checks=%zu; deferred DMA, lifetime, exact tails, row gaps, two devices, rejection tests\n",chunks,max_chunk,attrs);
}
'''
(OUT / 'cuda_runtime.h').write_text(STUB)
source = OUT / 'hc_host.cpp'
source.write_text(MAIN)
binary = OUT / 'hc_host'
env = dict(os.environ, TMPDIR=str(ROOT / 'scratch'), STRATA_HC_PIN_CHECK='1',
           ASAN_OPTIONS='quarantine_size_mb=8:thread_local_quarantine_size_kb=64')
sources = [str(source)] if args.small else [str(source), str(ROOT / 'src/core/weights.cpp')]
defines = ['-DHC_SMALL_TEST=1'] if args.small else []
# One host compiler process, no HIP language/toolchain flags, no HIP library linked.
subprocess.run(['nice', '-n', '19', 'ionice', '-c3', '/opt/rocm/bin/amdclang++', '-std=c++20', '-O1', '-g',
                '-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-ffunction-sections', '-fdata-sections',
                '-Wl,--gc-sections', '-I' + str(OUT), '-I' + str(ROOT / 'include'), '-I' + str(ROOT),
                *defines, *sources, '-o', str(binary)], check=True, env=env)
cmd = ['nice', '-n', '19', 'ionice', '-c3', str(binary)]
if args.pack:
    cmd.append(str(args.pack.resolve()))
subprocess.run(cmd, check=True, env=env)
