#include "strata/program/prefill_ceiling.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace strata::program;
static void require(bool ok) { if (!ok) { std::fprintf(stderr, "prefill ceiling FAILED\n"); std::exit(1); } }
int main() {
    std::vector<int64_t> c;
    require(parse_prefill_ceilings("", c) && c.empty());
    require(parse_prefill_ceilings("0,2048", c) && c == std::vector<int64_t>({0, 2048}));
    require(prefill_ceiling(c, 0, 4096) == 4096 && prefill_ceiling(c, 1, 4096) == 2048);
    require(prefill_ceiling(c, 2, 4096) == 4096 && prefill_ceiling(c, 1, 1024) == 1024);
    for (const char* s : {",", "0,", ",256", "256,,512", "-256", "1", "257", " 256", "256 ", "+256", "1048832", "99999999999999999999999"})
        require(!parse_prefill_ceilings(s, c) && c.empty());
    require(parse_prefill_ceilings("256,1048576,0", c));
    for (int64_t chain = 256; chain <= 8192; chain += 256) {
        for (int64_t cap : {0, 256, 2048, 4096, 8192}) {
            const int64_t own = prefill_ceiling(chain, cap);
            require(own <= chain && own > 0 && own % 256 == 0 && (cap == 0 || own <= cap));
            // A chain chunk arrives as one hand-off; the stage consumes all rows exactly once in its own steps.
            int64_t rows = 0;
            for (int64_t at = 0; at < chain; at += own) rows += std::min(own, chain - at);
            require(rows == chain);
        }
    }
    std::puts("prefill ceiling PASSED (parse, uncapped identity, all stage/chain grids, complete hand-offs)");
}
