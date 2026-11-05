#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>
#include <vector>

namespace strata::program {
// PR #3306: zero/absent means no ceiling; every nonzero ceiling is on the prompt's 256-token grid.
inline bool parse_prefill_ceilings(std::string_view text, std::vector<int64_t>& out) {
    out.clear();
    if (text.empty()) return true;
    while (!text.empty()) {
        const size_t comma = text.find(',');
        const auto word = text.substr(0, comma);
        int64_t value = 0;
        const auto parsed = std::from_chars(word.data(), word.data() + word.size(), value);
        if (word.empty() || parsed.ec != std::errc() || parsed.ptr != word.data() + word.size() || value < 0 ||
            value > (1 << 20) || (value != 0 && (value < 256 || value % 256))) {
            out.clear();
            return false;
        }
        out.push_back(value);
        if (comma == std::string_view::npos) return true;
        text.remove_prefix(comma + 1);
        if (text.empty()) { out.clear(); return false; }
    }
    return true;
}
inline int64_t prefill_ceiling(int64_t chain, int64_t cap) { return cap > 0 ? std::min(chain, cap) : chain; }
inline int64_t prefill_ceiling(const std::vector<int64_t>& caps, size_t part, int64_t chain) {
    return prefill_ceiling(chain, part < caps.size() ? caps[part] : 0);
}
}  // namespace strata::program
