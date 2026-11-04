// Lookup-only wide windows and accepted-prefix catch-up. Header-only, no GPU dependency.
#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>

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

// Available source is only an upper bound, never a promise of future acceptance. In
// particular, propose_after() temporarily appends drafts: count only committed history,
// and respect propose_near()'s older source limit rather than the current history end.
inline int64_t lookup_source_remaining(int64_t history, int64_t source_end, int64_t source_limit) {
    const int64_t limit = std::min(history, source_limit);
    return source_end >= 0 && source_end < limit ? limit - source_end - 1 : 0;
}

inline double lookup_cost_number(const char* text, double fallback, double lo, double hi) {
    if (text == nullptr || *text == '\0') return fallback;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(text, &end);
    return end != text && *end == '\0' && errno == 0 && std::isfinite(v) && v >= lo && v <= hi ? v : fallback;
}

struct LookupPipelineConfig {
    bool enabled = true;
    int min_run = 192;       // source/output runway required when entering wide mode
    int horizon = 512;       // do not extrapolate an arbitrarily long source tail
    double narrow_ms = 18.002, wide_ms = 33.175;
    double entry_ms = 13.414, recovery_ms = 32.707;
    double prior_full = 0.99, prior_bonus = 0.99; // full16 and conditional bonus, not token accuracy
    double history = 16.0, margin_ms = 0.0;

    static LookupPipelineConfig from_env() {
        LookupPipelineConfig c;
        auto n = [](const char* name, double d, double lo, double hi) {
            return lookup_cost_number(std::getenv(name), d, lo, hi);
        };
        c.enabled = n("STRATA_LOOKUP_LONG_POLICY", 1, 0, 1) != 0;
        c.min_run = (int) n("STRATA_LOOKUP_LONG_MIN_RUN", c.min_run, 0, 1048576);
        c.horizon = (int) n("STRATA_LOOKUP_LONG_HORIZON", c.horizon, 16, 1048576);
        c.narrow_ms = n("STRATA_LOOKUP_LONG_NARROW_MS", c.narrow_ms, 0, 1000000);
        c.wide_ms = n("STRATA_LOOKUP_LONG_WIDE_MS", c.wide_ms, 0, 1000000);
        c.entry_ms = n("STRATA_LOOKUP_LONG_ENTRY_MS", c.entry_ms, 0, 1000000);
        c.recovery_ms = n("STRATA_LOOKUP_LONG_RECOVERY_MS", c.recovery_ms, 0, 1000000);
        c.prior_full = n("STRATA_LOOKUP_LONG_PRIOR_FULL", c.prior_full, 0, 1);
        c.prior_bonus = n("STRATA_LOOKUP_LONG_PRIOR_BONUS", c.prior_bonus, 0, 1);
        c.history = n("STRATA_LOOKUP_LONG_HISTORY", c.history, 1, 65536);
        c.margin_ms = n("STRATA_LOOKUP_LONG_MARGIN_MS", c.margin_ms, 0, 1000000);
        return c;
    }
};

class LookupPipelineCost {
public:
    struct Decision {
        bool admit = false;
        int blocks = 0;
        int64_t runway = 0;
        double full = 0, bonus = 0, expected_full = 0;
        double saving_ms = 0, entry_ms = 0, recovery_ms = 0;
        double net_ms() const { return saving_ms - entry_ms - recovery_ms; }
    };

    explicit LookupPipelineCost(LookupPipelineConfig config = {}) : c_(config) {
        for (int t = 1; t <= 16; ++t) {
            full_[t] = std::pow(c_.prior_full, t / 16.0);
            bonus_[t] = c_.prior_bonus;
        }
    }

    // Only committed >=8-row COPY verdicts train the rates. Bonus survival is
    // conditional on full acceptance AND an actual speculative successor: no B is
    // missing evidence, not a mismatch. Doomed B windows never reach this method.
    void observe(bool lookup, int rows, int accepted, bool bonus_known, bool bonus_on, bool finite = true) {
        if (!lookup || rows < 8 || rows > 16 || accepted < 0 || accepted >= rows) return;
        const bool full = finite && accepted == rows - 1;
        const double alpha = 1.0 / c_.history;
        full_[rows] += alpha * ((full ? 1.0 : 0.0) - full_[rows]);
        if (full && bonus_known)
            bonus_[rows] += alpha * ((bonus_on ? 1.0 : 0.0) - bonus_[rows]);
        if (rows == 8) {
            // Otherwise one wide failure could ban wide mode forever: an unused
            // width would never receive another observation. Age stale wide evidence
            // toward the current narrow projection, on committed COPY windows only.
            for (int t = 9; t <= 16; ++t) {
                full_[t] += alpha * (std::pow(full_[8], t / 8.0) - full_[t]);
                bonus_[t] += alpha * (bonus_[8] - bonus_[t]);
            }
        }
    }

    Decision evaluate(int rows, int previous_rows, int64_t available, int64_t budget) const {
        Decision d;
        if (rows <= 8 || rows > 16) return d;
        d.runway = std::max<int64_t>(0, std::min({available, budget, (int64_t) c_.horizon}));
        d.blocks = (int) (d.runway / rows);
        if (!d.blocks) return d;
        // Narrow evidence informs an untried wide size without instantly erasing
        // a recent wide failure. Width-specific full-window rates avoid confusing97% token
        // accuracy with97% pipeline survival. 9..15 costs are linear interpolations.
        d.full = std::clamp(std::min(full_[rows], std::pow(full_[8], rows / 8.0)), 0.0, 1.0);
        d.bonus = std::clamp(std::min(bonus_[rows], bonus_[8]), 0.0, 1.0);
        const double q = d.full * d.bonus;
        const double failure = q >= 1 ? 0.0 : q <= 0 ? 1.0 : -std::expm1(d.blocks * std::log(q));
        const double attempts = q >= 1 ? (double) d.blocks : failure / (1.0 - q);
        d.expected_full = d.full * attempts; // truncated geometric copy-run estimate
        const double wide_ms = c_.narrow_ms + (c_.wide_ms - c_.narrow_ms) * (rows - 8) / 8.0;
        d.saving_ms = (c_.narrow_ms * rows / 8.0 - wide_ms) * d.expected_full;
        d.entry_ms = c_.entry_ms * std::max(0, rows - std::max(8, previous_rows)) / 8.0;
        d.recovery_ms = c_.recovery_ms * rows / 16.0 * failure;
        // Entry-only runway hysteresis: do not abandon a profitable wide run merely
        // because its remaining source has dropped below the entry threshold.
        const bool enough_run = previous_rows > 8 || d.runway >= c_.min_run;
        d.admit = enough_run && std::isfinite(d.net_ms()) && d.net_ms() > c_.margin_ms;
        return d;
    }

    // The caller must apply LookupCopyRun first. POLICY=0 removes ONLY this cost
    // test; LONG_GATE=0 still disables wide rows, with identical storage/captures.
    int cap(int rows, int previous_rows, int64_t available, int64_t budget) {
        if (rows <= 8 || !c_.enabled) return rows;
        ++checks;
        const Decision d = evaluate(rows, previous_rows, available, budget);
        if (d.admit) { ++admitted; return rows; }
        ++declined;
        return 8;
    }

    int64_t checks = 0, admitted = 0, declined = 0;

private:
    LookupPipelineConfig c_;
    std::array<double, 17> full_{}, bonus_{};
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
