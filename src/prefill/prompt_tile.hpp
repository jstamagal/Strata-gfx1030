#pragma once
#include <cstdlib>
#include <cstdint>
#include <array>
#include <cstdio>
#include <mutex>

namespace strata::prefill {
inline bool prompt_reg_stage() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_REG_STAGE"); return v && v[0] == '1'; }();
    return on;
}
inline int prompt_arch_tile(int type, int configured) {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_TILE_TABLE"); return v && v[0] == '1'; }();
    static const std::array<int, 64> table = [] {
        std::array<int, 64> t{};
        // gfx1030 native rows: the existing chunk-mean winner is TJ20.
        // Q6_K (14) and Q8_0 (8) keep vendor dispatch (zero), not an
        // invented SIMT tile for a kernel which this table doesn't control.
        t[18] = t[21] = t[22] = t[20] = 20;
        if (const char* path = on ? std::getenv("STRATA_PF_TILE_TABLE_FILE") : nullptr) {
            if (!*path) return t;
            FILE* f = std::fopen(path, "r");
            if (!f) { std::fprintf(stderr, "prompt tile table: cannot open %s\n", path); std::abort(); }
            int type, tj;
            while (std::fscanf(f, "%d %d", &type, &tj) == 2) {
                const bool valid_tj = tj == 8 || tj == 12 || tj == 16 || tj == 20 || tj == 24 || tj == 32 || tj == 40 || tj == 48 || tj == 64;
                if (type >= 0 && type < 64 && (type == 18 || type == 21 || type == 22 || type == 20) && valid_tj) t[type] = tj;
                else if ((type != 14 && type != 8) || tj != 0) { std::fprintf(stderr, "prompt tile table: invalid entry %d %d\n", type, tj); std::abort(); }
            }
            const bool bad = !std::feof(f); std::fclose(f);
            if (bad) { std::fprintf(stderr, "prompt tile table: malformed input\n"); std::abort(); }
        }
        return t;
    }();
    return on && type >= 0 && type < 64 && table[type] ? table[type] : configured;
}
struct PromptTiles { int n = 0; int end[17] = {}; };
inline int prompt_tile_prefix(PromptTiles& map, const int32_t* bounds, int n, int tj, int weight_tiles = 1) {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_COMPACT_TILES"); return v && v[0] == '1'; }();
    static const bool stats = [] { const char* v = std::getenv("STRATA_PF_TILE_STATS"); return v && v[0] == '1'; }();
    if ((!on && !stats) || !bounds || n <= 0 || n > 16) return 0;
    int total = 0, maxrows = 0;
    for (int e = 0; e < n; ++e) {
        const int rows = bounds[e+1]-bounds[e];
        if (rows > maxrows) maxrows = rows;
        total += (rows+tj-1)/tj;
        if (on) map.end[e+1] = total;
    }
    if (stats) {
        // Exact arithmetic on the REAL host routes, after resident sorting.
        // No GPU sync, readback or planning launch. Diagnostic arm only.
        static std::mutex mu;
        static uint64_t calls = 0, rectangular = 0, compact = 0;
        std::lock_guard<std::mutex> lock(mu);
        rectangular += (uint64_t) n*((maxrows+tj-1)/tj)*weight_tiles;
        compact += (uint64_t) total*weight_tiles;
        const auto count = ++calls;
        if ((count <= 16 && (count & (count-1)) == 0) || count%4096 == 0) {
            const auto r = rectangular, c = compact;
            std::fprintf(stderr, "strata prompt tiles: live-route groups=%llu rectangular_CTA=%llu compact_CTA=%llu empty=%.4f%% (aggregate, after caller's resident sort)\n",
                (unsigned long long) count, (unsigned long long) r, (unsigned long long) c, r ? 100.0*(r-c)/r : 0.0);
        }
    }
    if (on) map.n = n;
    return on ? total : 0;
}
#if defined(__HIPCC__)
__device__ inline void prompt_tile_coords(const PromptTiles& map, int& e, int& tile) {
    if (!map.n) return;
    e = 0;
    while (e+1 < map.n && tile >= map.end[e+1]) ++e;
    tile -= map.end[e];
}
#endif
inline int prompt_group_tile(int configured, int64_t rows, int experts) {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_GROUP_TJ"); return v && v[0] == '1'; }();
    if (!on || rows <= 0 || experts <= 0) return configured;
    const int64_t mean = (rows + experts - 1) / experts;
    // Keep the measured live TJ20 at ordinary 40/80/160-row chunk means.
    // Sparse groups can fit in one shorter tile; don't use the slab stride.
    if (mean <= 8) return 8;
    if (mean <= 12) return 12;
    if (mean <= 16) return 16;
    if (mean <= 20) return 20;
    if (mean <= 24) return 24;
    if (mean <= 32) return 32;
    return configured;
}
} // namespace strata::prefill
