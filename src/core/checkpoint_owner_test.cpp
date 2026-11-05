// Host-only checkpoint storage parity / reuse / resize benchmark.
#include "strata/core/conversation_cache.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace strata::core;
int main() {
    constexpr size_t N=118u<<20;
    // Never read an uninitialized payload, including in the test. Explicit fill
    // values must always be honored; off keeps standard value initialization.
    CheckpointBytes filled(1024,17);
    if(!std::all_of(filled.begin(),filled.end(),[](uint8_t v){return v==17;})) return 1;
    CheckpointBytes x; x.resize(N);
    if(!checkpoint_recycle_on() && !std::all_of(x.begin(),x.end(),[](uint8_t v){return v==0;})) return 2;
    std::memset(x.data(),0x7b,N);
    auto* p=x.data();x.resize(0);x.resize(N);
    const bool reused=p==x.data();
    // Only read payload after the producer has written all bytes.
    std::memset(x.data(),0x31,N);CheckpointBytes y=x;
    if(!reused || x!=y) return 3;
    y[31]=0; if(x[31]!=0x31) return 4;
    double total=0;
    for(int r=0;r<12;++r) {
        auto begin=std::chrono::steady_clock::now();
        CheckpointBytes z;z.resize(N);std::memcpy(z.data(),x.data(),N);
        total+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        if(z!=x) return 5;
    }
    std::printf("PARITY checkpoint recycle=%d overwrite/copy/resize bitwise PASS; pointer reuse=%d\n",checkpoint_recycle_on(),reused);
    std::printf("BENCH checkpoint 118MiB fresh resize+overwrite %.3f ms mean (12 samples)\n",total/12);
}
