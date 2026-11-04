#undef NDEBUG
#include "strata/core/lookup_window.hpp"

#include <array>
#include <cassert>
#include <iostream>

using namespace strata::core;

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
    std::cout << "lookup_window_test: ok (" << cases << " catch-up plans)\n";
}
