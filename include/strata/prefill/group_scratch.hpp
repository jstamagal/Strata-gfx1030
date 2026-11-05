#pragma once
#include "strata/prefill/moe_mmq.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace strata::prefill {
inline int group_scratch_check() {
    static const int level = [] { const char* e = std::getenv("STRATA_PF_GROUP_CHECK"); return e ? std::atoi(e) : 0; }();
    return level;
}
// Both full-sized and group-sized products must honor the gather's direct-weight decision.
inline void group_product_weights(mmq::Product& p, bool direct, const uint8_t* const* w0,
                                  const uint8_t* const* w1, size_t first, int64_t split) {
    if (!direct) return;
    p.each = true; p.w_split = split;
    for (int i = 0; i < p.n; ++i) { p.w0[i] = w0[first + i]; p.w1[i] = w1[first + i]; }
}
inline bool group_product_weights_ok(const mmq::Product& p, bool direct, const uint8_t* const* w0,
                                     const uint8_t* const* w1, size_t first, int64_t split) {
    if (!direct) return true;
    if (!p.each || p.w_split != split || p.n < 1 || first + p.n > mmq::kGatherGroupMax) return false;
    for (int i = 0; i < p.n; ++i)
        if (!p.w0[i] || !p.w1[i] || p.w0[i] != w0[first+i] || p.w1[i] != w1[first+i]) return false;
    return true;
}
struct GroupSpan { const char* name; uintptr_t begin; uint64_t bytes; };
inline bool group_layout_ok(uintptr_t base, uint64_t bytes, std::initializer_list<GroupSpan> spans) {
    for (const auto& a : spans) {
        if (!a.begin || a.begin < base || a.begin - base > bytes || a.bytes > bytes - (a.begin - base)) return false;
        for (const auto& b : spans)
            if (&a != &b && a.begin < b.begin + b.bytes && b.begin < a.begin + a.bytes) return false;
    }
    return true;
}
}  // namespace strata::prefill
