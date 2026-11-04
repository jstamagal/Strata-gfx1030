#undef NDEBUG
#include "strata/core/lookup_window.hpp"

#include <array>
#include <cassert>
#include <iostream>
#include <limits>
#include <string>

using namespace strata::core;

int policy_tests() {
    int cases = 0;
    auto check = [&](bool yes) { ++cases; assert(yes); };
    check(lookup_source_remaining(100, 20, 80) == 59);
    check(lookup_source_remaining(100, 20, 200) == 79);
    check(lookup_source_remaining(100, -1, 80) == 0);
    check(lookup_source_remaining(100, 80, 80) == 0);
    check(lookup_source_remaining(100, 20, 0) == 0);
    check(lookup_source_remaining(100, 99, 100) == 0);
    check(lookup_source_remaining(100, 98, 100) == 1);
    // Speculative extras must not inflate available source, nor bypass resync's limit.
    check(lookup_source_remaining(14, 3, 100) == 10);
    check(lookup_source_remaining(15, 4, 10) == 5);
    for (const char* invalid : {"", "nan", "inf", "-1", "1e999", "192junk", "1048577"})
        check(lookup_cost_number(invalid, 192, 0, 1048576) == 192);
    check(lookup_cost_number(nullptr, 192, 0, 1048576) == 192);
    check(lookup_cost_number("256", 192, 0, 1048576) == 256);
    check(lookup_cost_number("0", 192, 0, 1048576) == 0);
    const char* old = std::getenv("STRATA_LOOKUP_LONG_MIN_RUN");
    const bool had_old = old != nullptr;
    const std::string saved = old ? old : "";
    setenv("STRATA_LOOKUP_LONG_MIN_RUN", "256", 1);
    check(LookupPipelineConfig::from_env().min_run == 256);
    setenv("STRATA_LOOKUP_LONG_MIN_RUN", "nan", 1);
    check(LookupPipelineConfig::from_env().min_run == 192);
    if (had_old) setenv("STRATA_LOOKUP_LONG_MIN_RUN", saved.c_str(), 1);
    else unsetenv("STRATA_LOOKUP_LONG_MIN_RUN");

    LookupPipelineConfig c;
    c.prior_full = c.prior_bonus = 1;
    c.min_run = 0;
    LookupPipelineCost perfect(c);
    const auto four = perfect.evaluate(16, 8, 64, 1024);
    const auto five = perfect.evaluate(16, 8, 80, 1024);
    check(!four.admit && five.admit); //4*2.829 <13.414 <5*2.829
    check(std::abs(five.saving_ms - 5 * 2.829) < 1e-9 && five.recovery_ms == 0);
    const auto steady = perfect.evaluate(16, 16, 16, 1024);
    check(steady.admit && steady.entry_ms == 0);
    check(!perfect.evaluate(16, 8, 1024, 15).admit);
    check(!perfect.evaluate(16, 8, 15, 1024).admit);
    check(!perfect.evaluate(17, 8, 1024, 1024).admit);
    check(!perfect.evaluate(8, 8, 1024, 1024).admit);
    check(!perfect.evaluate(16, 8, -1, 1024).admit);
    c.min_run = 192;
    LookupPipelineCost threshold(c);
    check(!threshold.evaluate(16, 8, 191, 1024).admit);
    check(threshold.evaluate(16, 8, 192, 1024).admit);
    check(!threshold.evaluate(16, 8, 1024, 191).admit);
    check(threshold.evaluate(16, 16, 16, 1024).admit); //entry-only hysteresis
    const auto limited = threshold.evaluate(16, 8, 1000000, 1000000);
    check(limited.runway == 512 && limited.blocks == 32);
    c.margin_ms = 1000;
    check(!LookupPipelineCost(c).evaluate(16, 8, 1024, 1024).admit);
    c = LookupPipelineConfig{};
    LookupPipelineCost learned(c), fresh(c);
    check(learned.evaluate(16, 8, 512, 1024).admit);
    const auto initial = learned.evaluate(16, 8, 512, 1024);
    for (int i = 0; i < 128; ++i) learned.observe(false, 8, 0, true, false);
    check(learned.evaluate(16, 8, 512, 1024).full == initial.full);
    learned.observe(true, 16, 15, false, false); //no launched B is not a failed bonus
    check(learned.evaluate(16, 8, 512, 1024).bonus == initial.bonus);
    learned.observe(true, 16, 15, true, false);
    check(learned.evaluate(16, 8, 512, 1024).bonus < initial.bonus);
    check(!learned.evaluate(16, 8, 512, 1024).admit);
    check(fresh.evaluate(16, 8, 512, 1024).admit); //request isolation
    LookupPipelineCost recover_from_narrow;
    recover_from_narrow.observe(true, 16, 14, true, false);
    check(!recover_from_narrow.evaluate(16, 8, 512, 1024).admit);
    for (int i = 0; i < 128; ++i) recover_from_narrow.observe(true, 8, 7, true, true);
    check(recover_from_narrow.evaluate(16, 8, 512, 1024).admit); //no permanent cold-arm lockout
    for (int i = 0; i < 128; ++i) learned.observe(true, 16, 15, true, true);
    check(learned.evaluate(16, 8, 512, 1024).admit);
    learned.observe(true, 16, 14, true, true);
    check(learned.evaluate(16, 8, 512, 1024).full < initial.full);
    for (int i = 0; i < 128; ++i) learned.observe(true, 8, 6, true, true);
    check(!learned.evaluate(16, 8, 512, 1024).admit); //narrow failures inform wide
    check(learned.evaluate(16, 8, 512, 1024).bonus > 0.9); //partial !=bonus observation
    c.prior_bonus = 0;
    check(!LookupPipelineCost(c).evaluate(16, 8, 512, 1024).admit);
    c.prior_full = 0;
    check(LookupPipelineCost(c).evaluate(16, 8, 512, 1024).expected_full == 0);
    c = LookupPipelineConfig{};
    c.wide_ms = 100;
    check(!LookupPipelineCost(c).evaluate(16, 8, 512, 1024).admit);
    c = LookupPipelineConfig{};
    c.entry_ms = std::numeric_limits<double>::quiet_NaN();
    check(!LookupPipelineCost(c).evaluate(16, 8, 512, 1024).admit);
    LookupPipelineCost nonfinite;
    const auto before_nf = nonfinite.evaluate(16, 8, 512, 1024);
    nonfinite.observe(true, 8, 7, true, true, false);
    check(nonfinite.evaluate(16, 8, 512, 1024).full < before_nf.full);
    check(nonfinite.evaluate(16, 8, 512, 1024).bonus == before_nf.bonus);
    c = LookupPipelineConfig{};
    c.enabled = false;
    LookupPipelineCost disabled(c);
    LookupCopyRun safety;
    check(disabled.cap(safety.cap(16, 64), 8, 512, 1024) == 8);
    safety.observe(true, 8, 7); safety.observe(true, 8, 7);
    check(disabled.cap(safety.cap(16, 64), 8, 0, 0) == 16);
    check(disabled.cap(safety.cap(16, 64, false), 8, 512, 1024) == 8);
    check(disabled.cap(safety.cap(16, 31), 8, 512, 1024) == 8);
    check(disabled.checks == 0);
    LookupPipelineCost counted;
    check(counted.cap(16, 8, 512, 1024) == 16);
    check(counted.cap(16, 8, 15, 1024) == 8);
    check(counted.cap(8, 8, 512, 1024) == 8);
    check(counted.checks == 2 && counted.admitted == 1 && counted.declined == 1);
    for (int rows = 9; rows <= 16; ++rows)
        for (int prev : {8, 16})
            for (int available = 0; available <= 640; available += 8)
                for (int budget : {0, 15, 16, 63, 191, 192, 256, 1024}) {
                    const auto d = fresh.evaluate(rows, prev, available, budget);
                    check(d.expected_full >= 0 && d.expected_full <= d.blocks);
                    check(!d.admit || (d.net_ms() > 0 && d.runway >= rows &&
                                      (prev > 8 || d.runway >= 192)));
                }
    return cases;
}

int main() {
    assert(split_lookup_max_t(16, 16, 16) == 16);  // HIP wide build
    assert(split_lookup_max_t(15, 16, 16) == 15);  // HyperQwen's 15-row arm
    assert(split_lookup_max_t(12, 16, 16) == 12);  // old experiment's requested cap
    assert(split_lookup_max_t(99, 16, 16) == 16);
    assert(split_lookup_max_t(16, 8, 16) == 8);    // narrow build: no pipelined two-group window
    assert(split_lookup_max_t(0, 16, 16) == 8);

    LookupCopyRun run;
    assert(run.cap(16, 64) == 8);
    for (int i = 0; i < 4; ++i) run.observe(false, 8, 7); // even perfect neural windows do not warm up lookup
    assert(run.saturated() == 0);
    for (int i = 0; i < 4; ++i) run.observe(true, 5, 4);  // saturated means the full narrow COPY window
    assert(run.cap(16, 64) == 8);
    run.observe(true, 8, 7);
    assert(run.saturated() == 1 && run.cap(16, 64) == 8);
    run.observe(true, 8, 7);                             // no successor-on-path condition
    assert(run.saturated() == 2 && run.cap(16, 32) == 16);
    assert(run.cap(16, 31) == 8);
    assert(run.cap(15, 32) == 15);
    assert(run.cap(8, 64) == 8);
    assert(run.cap(5, 64) == 5);
    assert(run.cap(16, 64, false) == 8);                  // same-allocation A/B control
    run.observe(true, 16, 15);
    assert(run.cap(16, 64) == 16);
    run.observe(true, 16, 14);                           // a single rejected tail resets the run
    assert(run.saturated() == 0 && run.cap(16, 64) == 8);
    run.observe(true, 8, 7); run.observe(true, 8, 7);
    run.observe(false, 3, 2);
    assert(run.cap(16, 64) == 8);
    run.observe(true, 8, 7); run.observe(true, 8, 7);
    run.observe(true, 8, 7, false);
    assert(run.cap(16, 64) == 8);
    LookupCopyRun next_request;
    assert(next_request.cap(16, 64) == 8);                // never inherits the previous request's copy run
    LookupCopyRun lower_threshold(16);
    lower_threshold.observe(true, 8, 7); lower_threshold.observe(true, 8, 7);
    assert(lower_threshold.cap(16, 15) == 8 && lower_threshold.cap(16, 16) == 16);

    assert(lookup_budget_rows(16, 100, 116) == 16);
    assert(lookup_budget_rows(16, 100, 105) == 5);
    assert(lookup_budget_rows(16, 100, 100) == 0);
    assert(lookup_budget_rows(16, 101, 100) == 0);
    assert(lookup_budget_rows(8, 100, 116) == 8);

    int cases = 0;
    // Every acceptance boundary, including row 8 and full 16: prefill then the
    // narrow round must cover each accepted cell, and no chunk may overflow MTP.
    for (int mtp_rows = 2; mtp_rows <= 8; ++mtp_rows)
        for (int rows = 1; rows <= 16; ++rows)
            for (int accepted = 0; accepted < rows; ++accepted) {
                const auto plan = lookup_catchup_plan(rows, accepted, mtp_rows, 16);
                assert(plan.rows >= 1 && plan.rows <= mtp_rows);
                assert(plan.prefix + plan.accepted == accepted);
                std::array<int, 16> written{};
                for (int c = 0; c < plan.prefix; c += mtp_rows) {
                    const int n = std::min(mtp_rows, plan.prefix - c);
                    for (int j = 0; j < n; ++j) ++written[c + j];
                }
                for (int j = 0; j < plan.rows; ++j) ++written[plan.prefix + j];
                for (int j = 0; j <= accepted; ++j) assert(written[j] == 1);
                if (plan.prefix > 0) assert(plan.rows == 1 && plan.accepted == 0);
                if (rows > mtp_rows)
                    for (int j = accepted + 1; j < 16; ++j) assert(written[j] == 0);
                ++cases;
            }
    assert(lookup_catchup_plan(17, 15, 8, 16).rows == 0);
    assert(lookup_catchup_plan(16, 16, 8, 16).rows == 0);
    assert(lookup_catchup_plan(16, -1, 8, 16).rows == 0);
    assert(lookup_catchup_plan(0, 0, 8, 16).rows == 0);
    assert(lookup_catchup_plan(16, 15, 0, 16).rows == 0);
    const int policy_cases = policy_tests();
    std::cout << "lookup_window_test: ok (" << cases << " catch-up plans, " << policy_cases << " cost-policy checks)\n";
}
