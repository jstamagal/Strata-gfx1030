# Upstream sync 11-23: old fork build vs merged build (2x Radeon PRO V620, gfx1030)

old = Strata_donttouch build-hip (771fc89c6), new = sync-1123 merge (upstream/main 2165 commits + fork). `strata` direct, prompt long.tok
(4006 tokens), page cache dropped before every run, configs as in the *.args files (the server configs without --vision).

UD31 IQ4_XS (ud31.args), 512 new tokens (runs old-*, new-*, newmmq-b*, new-b*):
| build | prompt tok/s | decode tok/s |
|---|---|---|
| old | 683 / 744 / 647 (median 683) | 61.7 / 59.6 / 52.4 |
| new, upstream int8 prompt experts (its gfx103x default) | 522 / 713 / 609 / 586 / 647 / 517 (median ~597) | 57.5 / 60.9 / 59.7 / 61.6 / 62.2 / 51.0 |
| new, fork MMQ prompt experts (STRATA_EXPERT_I8=0) | 682 / 462 / 744 (median 682) | 49.2 / 62.3 / 58.0 |
Noisy (expert streaming from RAM); medians only.

sc117 abliterated IQ3_S (iq3s.args), 256 new tokens, after the fork default change (MMQ on gfx103x in a STRATA_PREFILL_MMQ build):
| build | prompt tok/s | decode tok/s |
|---|---|---|
| old | 859 / 843 / 845 | 72.2 / 71.8 / 70.7 |
| new default (fork MMQ) | 857 / 857 / 853 | 72.5 / 72.2 / 67.7 |
| new STRATA_EXPERT_I8=1 | 871 / 869 / 869 | 70.7 / 71.2 / 72.4 |

Result: the merged build matches the old one with the fork MMQ path; upstream's int8 prompt kernels lose ~12% on IQ4_XS and win ~1.5% on IQ3_S.
Default in the fork: MMQ (i8_expert_rule.hpp, STRATA_FORK_PREFILL_MMQ); STRATA_EXPERT_I8=1 picks int8.
