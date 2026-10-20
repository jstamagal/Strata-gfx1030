#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::prefill {
// Opt-in row tiling for the roughly 40 routed token rows per expert in a
// two-card 2048-token chunk. Existing format switches still gate IQ and NL.
// Unset/0 keeps the existing launches. Only the exact value "1" enables it.
inline bool prompt_tile_rows_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_TILE_ROWS");
        if (!v || std::strcmp(v, "1")) return false;
        std::fprintf(stderr, "strata: prompt row tiles: IQ 14, IQ4_NL 16, Q2_0 down 24 (STRATA_PF_TILE_ROWS=1)\n");
        return true;
    }();
    return on;
}
} // namespace strata::prefill
