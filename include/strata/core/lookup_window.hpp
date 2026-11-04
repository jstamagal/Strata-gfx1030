// Lookup-only wide windows and accepted-prefix catch-up. Header-only, no GPU dependency.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

inline int split_lookup_max_t(int requested, int verify_max_t, int verify_long_t) {
    // Pipelined windows cannot use the two-group long-window layout of an 8-row build.
    return std::max(8, std::min({requested, verify_max_t, verify_long_t}));
}

class LookupCopyRun {
public:
    explicit LookupCopyRun(int min_match = 32) : min_match_(std::max(1, min_match)) {}

    // A saturated COPY window, not merely a fully accepted short neural draft. A bonus
    // disagreeing with a speculative successor does not reject this window's drafts.
    void observe(bool lookup, int rows, int accepted, bool finite = true) {
        saturated_ = finite && lookup && rows >= 8 && accepted == rows - 1
                         ? std::min(2, saturated_ + 1) : 0;
    }
    int cap(int max_rows, int match, bool enabled = true) const {
        return enabled && saturated_ >= 2 && match >= min_match_ ? max_rows : std::min(max_rows, 8);
    }
    int saturated() const { return saturated_; }

private:
    int min_match_, saturated_ = 0;
};

inline int lookup_budget_rows(int rows, int64_t pos, int64_t end) {
    return (int) std::min<int64_t>(rows, std::max<int64_t>(0, end - pos));
}

struct LookupCatchupPlan {
    int prefix = 0;   // prefill these accepted cells, in chunks no wider than the MTP
    int rows = 0;     // the existing narrow round (0: invalid arguments)
    int accepted = 0;
};

inline LookupCatchupPlan lookup_catchup_plan(int rows, int accepted, int mtp_rows, int lookup_rows) {
    if (rows < 1 || rows > lookup_rows || mtp_rows < 1 || accepted < 0 || accepted >= rows) return {};
    if (rows <= mtp_rows) return {0, rows, accepted};   // the original narrow chain, unchanged
    if (accepted < mtp_rows) return {0, accepted + 1, accepted};
    return {accepted, 1, 0};
}

}  // namespace strata::core
