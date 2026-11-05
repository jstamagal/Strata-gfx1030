#!/usr/bin/env python3
"""CPU/ASan check of prport.cpp's actual transfer helpers; no HIP runtime or device is linked."""
from pathlib import Path
import os
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'scratch' / 'prport-transfer-host-test'
OUT.mkdir(parents=True, exist_ok=True)
text = (ROOT / 'tests/hip/prport.cpp').read_text()
helpers = text.split('// BEGIN FIXTURE TRANSFERS\n', 1)[1].split('// END FIXTURE TRANSFERS', 1)[0]
PRELUDE = r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
using cudaStream_t = void*;
constexpr unsigned cudaHostAllocDefault=0;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
struct Alloc { unsigned char* raw; unsigned char* p; size_t n; bool pinned; };
static std::vector<Alloc> allocations;
struct Op { void* dst; const void* src; size_t n; int fill; };
static std::vector<Op> pending;
static size_t transfers=0,bytes_up=0,bytes_down=0,max_chunk=0;
static bool contains(const void* p,size_t n,bool pinned) {
    auto a=reinterpret_cast<uintptr_t>(p);
    for(auto x:allocations){auto b=reinterpret_cast<uintptr_t>(x.p);
        if(x.pinned==pinned && a>=b && a-b<=x.n && n<=x.n-(a-b))return true;}
    return false;
}
static int allocate(void** p,size_t n,bool pinned) {
    auto* raw=static_cast<unsigned char*>(std::malloc(n+128));assert(raw);
    std::memset(raw,0xa5,n+128);*p=raw+64;allocations.push_back({raw,raw+64,n,pinned});return 0;
}
static int release(void* p,bool pinned) {
    assert(pending.empty());
    auto i=std::find_if(allocations.begin(),allocations.end(),[&](const Alloc& a){return a.p==p;});
    assert(i!=allocations.end() && i->pinned==pinned);
    for(int j=0;j<64;++j)assert(i->raw[j]==0xa5 && i->p[i->n+j]==0xa5);
    std::free(i->raw);allocations.erase(i);return 0;
}
static int cudaHostAlloc(void** p,size_t n,unsigned){return allocate(p,n,true);}
static int cudaMalloc(void** p,size_t n){return allocate(p,n,false);}
static int cudaFreeHost(void* p){return release(p,true);}
static int cudaFree(void* p){return release(p,false);}
static int cudaMemcpyAsync(void* dst,const void* src,size_t n,cudaMemcpyKind kind,cudaStream_t) {
    assert(n>0 && n<=1048576);
    // Reject a pageable source/destination, out-of-range bytes, or reuse before completion.
    assert(pending.empty());
    assert(contains(dst,n,kind==cudaMemcpyDeviceToHost));
    assert(contains(src,n,kind==cudaMemcpyHostToDevice));
    pending.push_back({dst,src,n,-1});++transfers;max_chunk=std::max(max_chunk,n);
    (kind==cudaMemcpyHostToDevice?bytes_up:bytes_down)+=n;return 0;
}
static int cudaMemsetAsync(void* dst,int v,size_t n,cudaStream_t) {
    assert(contains(dst,n,false));pending.push_back({dst,nullptr,n,v});return 0;
}
static int cudaStreamSynchronize(cudaStream_t) {
    for(auto x:pending){if(x.fill<0)std::memcpy(x.dst,x.src,x.n);else std::memset(x.dst,x.fill,x.n);}
    pending.clear();return 0;
}
static void ck(int e){assert(e==0);}
'''
MAIN = r'''
int main(){
    fixture_stream=reinterpret_cast<void*>(1);
    size_t expected=0;
    {
        PinnedTransfers pinned(fixture_stream);fixture_transfers=&pinned;
        for(size_t n:{size_t(1),size_t(4095),size_t(4096),size_t(1048575),size_t(1048576),size_t(1048577),size_t(62103552)}){
            D<unsigned char> d(n);
            auto input=[&]{std::vector<unsigned char> x(n);for(size_t i=0;i<n;++i)x[i]=(17*i+31)&255;return x;};
            d.up(input()); // the pageable temporary is destroyed immediately after up returns
            assert(pending.empty());
            {std::vector<unsigned char> churn(n,0x42);assert(churn.front()==0x42);}
            auto got=d.get();for(size_t i=0;i<n;++i)assert(got[i]==((17*i+31)&255));
            assert(pending.empty());expected+=n;
            std::printf("HOST_TRANSFER bytes=%zu exact + lifetime + canaries PASS\n",n);
        }
        {
            constexpr size_t n=15525888; // the failed 19-layer state/history arena, in floats
            D<float> d(n);std::vector<float> want(n);for(size_t i=0;i<n;++i)want[i]=int(i%1024)-512;
            d.up(want);auto got=d.get();assert(std::memcmp(want.data(),got.data(),n*sizeof(float))==0);expected+=n*sizeof(float);
        }
        fixture_transfers=nullptr;
    }
    assert(allocations.empty() && pending.empty());
    assert(bytes_up==expected && bytes_down==expected && max_chunk==1048576);
    std::printf("PRPORT HOST TRANSFERS PASSED chunks=%zu exact bytes each direction=%zu max_chunk=%zu\n",transfers,expected,max_chunk);
}
'''
source = OUT / 'transfer_host.cpp'
source.write_text(PRELUDE + helpers + MAIN)
binary = OUT / 'transfer_host'
env = dict(os.environ, TMPDIR=str(ROOT / 'scratch'))
subprocess.run(['nice', '-n', '19', 'ionice', '-c3', '/opt/rocm/bin/amdclang++', '-std=c++20',
                '-O1', '-g', '-fsanitize=address,undefined', '-fno-omit-frame-pointer',
                str(source), '-o', str(binary)], check=True, env=env)
subprocess.run(['nice', '-n', '19', 'ionice', '-c3', str(binary)], check=True, env=env)
