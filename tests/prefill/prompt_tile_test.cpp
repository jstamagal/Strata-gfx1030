#include "prompt_tile.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace strata::prefill;
static void require(bool b) { if (!b) { std::fprintf(stderr,"FAIL prompt tile host rules\n"); std::exit(1); } }
int main() {
    const bool compact = std::getenv("STRATA_PF_COMPACT_TILES") && std::getenv("STRATA_PF_COMPACT_TILES")[0]=='1';
    const bool group = std::getenv("STRATA_PF_GROUP_TJ") && std::getenv("STRATA_PF_GROUP_TJ")[0]=='1';
    const bool table = std::getenv("STRATA_PF_TILE_TABLE") && std::getenv("STRATA_PF_TILE_TABLE")[0]=='1';
    for (int tj : {8,12,16,20,24,32,40,48,64}) {
        for (int seed=0;seed<100;++seed) {
            const int n=1+seed%16; std::vector<int32_t> b(n+1,713);
            int total=0, rectangle=0;
            for (int e=0;e<n;++e) { const int rows=(seed*37+e*17)%161; b[e+1]=b[e]+rows; total+=(rows+tj-1)/tj; rectangle=std::max(rectangle,(rows+tj-1)/tj); }
            PromptTiles p{}; const int tiles=prompt_tile_prefix(p,b.data(),n,tj);
            require(tiles==(compact?total:0)); require(total<=rectangle*n);
            if (compact) { require(p.n==n && p.end[0]==0 && p.end[n]==total); for (int e=0;e<n;++e) require(p.end[e+1]-p.end[e]==(b[e+1]-b[e]+tj-1)/tj); }
        }
    }
    require(prompt_group_tile(20,0,16)==20);
    for (int mean : {40,80,160}) require(prompt_group_tile(20,mean*16,16)==20);
    require(prompt_group_tile(20,16*16,16)==(group?16:20));
    require(prompt_group_tile(20,24*16,16)==(group?24:20));
    require(prompt_arch_tile(21,16)==(table?20:16));
    require(prompt_arch_tile(22,32)==(table?20:32));
    require(prompt_arch_tile(14,64)==64 && prompt_arch_tile(8,64)==64);
    // Sorted 512-expert synthetic routing, 32 real groups, after the live
    // resident row-count sort. This is a host tile-count check, not a speed.
    for (int mean : {40,80,160}) {
        std::vector<int> rows(512);
        for (int e=0;e<512;++e) rows[e]=(e*29+e*e*3)%(2*mean+1);
        std::sort(rows.begin(),rows.end()); int rectangular=0, exact=0;
        for (int e=0;e<512;++e) exact+=(rows[e]+19)/20;
        for (int e=0;e<512;e+=16) rectangular+=16*((rows[e+15]+19)/20);
        require(exact<=rectangular);
        std::printf("sorted synthetic mean~%d TJ20 rectangular=%d compact=%d empty=%d (%.3f%%)\n",mean,rectangular,exact,rectangular-exact,100.0*(rectangular-exact)/rectangular);
    }
    std::puts("PASS prompt tile prefixes, actual-group means, native type table, vendor fallback");
}
