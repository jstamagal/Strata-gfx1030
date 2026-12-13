Lookup resync and longer lookup windows, measured on 2026-10-20.

Read report.md for results, validation, failed approaches, and limits.
Final executable checksum: binary-finish.sha256 (build-hip/strata).

Final matched probe configurations:
- finish-base.json: supplied baseline, local executable/cwd/log, port 8096.
- finish8.json: baseline plus STRATA_PL_LOOKUP_RESYNC=1.
- finish12.json: resync plus STRATA_PL_LOOKUP_MAX_T=12.
The same timing/trace instrumentation is enabled in all three.
run-finish.sh records the alternating run order and validates text hashes.
Raw results and exact copy output are in probe/probe-*.json.
python3 cx/summarize.py finish-base finish8 finish12 reproduces pooled rates.
finish-trace-summary.txt records window sizes and resynchronization events.

The prompt suite uses tools/strata_bench.py at temperature 1, top-p .95,
top-k 20, one run. prompt_fixed.py is a separate diagnostic wrapper that
fixes the suite's timestamp tag and sampled seed; its numbers are labeled
separately from the normal suite. run-fixed.sh enables prefill timing.

All builds and GPU commands hold /tmp/strata-gpu.lock and use a timeout
below ten minutes. Lock waiting is outside the timeout. Drivers run in
background tool sessions. No other worker's processes are stopped.

CPU and GPU parity logs are retained beside this file. Build/cache/trace
and private Git metadata are ignored, not checked into the commit.

Source provenance: tested-finish.patch (local) matches the committed implementation;
only documentation/artifacts were edited after that build. Tests can be repeated with
ctest --test-dir build-hip -R '^(suffix_drafter_test|draft_policy_test|gr_parity|mmvf_rows_parity|mmvf_plain_parity|native_multi_parity)$' --output-on-failure
under the same lock. GDN and configured residual checks use build-hip/gdn_parity and
build-hip/fused_gr_bench 2 9 12 0 3. The separately linked MMVQ check is cx/mmvq_multi_parity.
