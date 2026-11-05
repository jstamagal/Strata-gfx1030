#include "strata/prefill/group_scratch.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
using namespace strata::prefill;
static void check(bool ok) { if (!ok) { std::fputs("group scratch FAILED\n", stderr); std::exit(1); } }
int main() {
    std::array<std::array<uint8_t, 16>, 16> gate{}, up{}, down{};
    const uint8_t *g[16], *u[16], *d[16];
    for (int i=0; i<16; ++i) { g[i]=gate[i].data(); u[i]=up[i].data(); d[i]=down[i].data(); }
    for (size_t first=0; first<16; ++first) for (int n=1; n<=16-(int)first; ++n) {
        mmq::Product gu, dn; gu.n=dn.n=n;
        // The old path: flush(hold=true) does NOT fill grp_gu, but this Product still names it.
        gu.w=gate.data(); gu.w_split=640;
        check(!group_product_weights_ok(gu, true, g, u, first, 640));
        group_product_weights(gu, true, g, u, first, 640);
        group_product_weights(dn, true, d, d, first, 2560);
        check(group_product_weights_ok(gu, true, g, u, first, 640));
        check(group_product_weights_ok(dn, true, d, d, first, 2560));
        for (int i=0; i<n; ++i) { check(gu.w0[i]==g[first+i] && gu.w1[i]==u[first+i]); check(dn.w0[i]==d[first+i]); }
        gu.w0[0]=nullptr;
        check(!group_product_weights_ok(gu, true, g, u, first, 640));
    }
    check(group_layout_ok(1024, 4096, {{"GU",1024,512},{"Dm",2048,1024},{"Hq",4096,128}}));
    check(!group_layout_ok(1024,4096,{{"GU",1024,1024},{"Dm",1536,1024}}));
    check(!group_layout_ok(1024,4096,{{"GU",1024,512},{"Hq",5000,512}}));
    check(!group_layout_ok(1024,4096,{{"GU",0,512}}));
    std::puts("group scratch PASSED: legacy ungathered-weight read rejected; all direct subranges; overlap/bounds failures");
}
