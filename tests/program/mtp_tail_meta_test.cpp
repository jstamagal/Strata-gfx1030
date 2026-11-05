#include "strata/kernels/mtp_handoff.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
using namespace strata::kernels;
int main() {
    std::array<int32_t,kMtpTailRows> proposed{}, picks{};
    for (int T=1;T<=kMtpTailRows;++T) for (int a=0;a<T;++a) {
        for (int t=0;t<T;++t) { proposed[t]=100+t; picks[t]=101+t; }
        if (a<T-1) picks[a]=-7;
        int host=0;
        while (host<T-1 && proposed[host+1]==picks[host]) ++host;
        if (host!=a || mtp_tail_row(proposed.data(),picks.data(),T)!=host) std::exit(1);
    }
    static_assert(sizeof(MtpTailStatus)==64);
    std::puts("MTP tail metadata PASSED: every T=1..16 and accepted row matches the original host prefix comparison");
}
