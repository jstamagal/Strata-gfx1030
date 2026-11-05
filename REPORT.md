# SVMFIX: GPU faults under host memory reclaim (basalt38/svm-fix c990e459c, from main c00328fce)

Written by the coordinator from the agent's final message (Sol xhigh, 11-05). Left untracked until window SVMFIX
reads.

## Crashes

| load | binary | faulting kernel | address | SVM eviction episodes | restore retries |
|---|---|---|---|---|---|
| tc_v_edit_2, 11:14:59 | two-card branch | gdn_step_commit_layers_kernel | 0x7f991cca3000 | 53 | 129 |
| tc_m_edit_2, 11:23:43 | main | native_mmvq_rowset_kernel<8,true> | 0x7b7f361ff000 | 28 | 75 |

- Both are card-1 TCP page faults.
- GPU cores ~/Strata_donttouch/gpucore.2596570.gpu and gpucore.2602525.gpu are truncated: about 7.3 GB of a declared
  73 GB, with kernargs and faulting pages beyond EOF. The faulting operand can't be identified, and host backing is
  unproven (device allocations share that VA range).
- atop shows reclaim/swap at 08:10-08:20 and 11:00-11:20, the two fault clusters.

## Audit
- GDN commit operands are all hipMalloc device arenas:
  - state (session arena);
  - hbuf, gate, beta (verifier arena);
  - n_keep (device copy of mapped h_commit_).
- Rowset matvec operands are NativeDense hipMalloc plus device buffers. No hipMallocManaged on the live path.
- Host-accessible buffers:
  - mapped verify staging (hipHostMalloc);
  - GDN checkpoints (vectors, staged via a persistent buffer under immune policy);
  - **PLE/indexer checkpoint vectors and parked conversation K/V segments (pageable, handed to HIP copies directly)**;
  - KV RAM tier and MTP host K/V (HIP host allocation);
  - expert mmap (registration refused).
- Under STRATA_HOST_IMMUNE=1, HSA_USERPTR_FOR_PAGED_MEM / HSA_SVM_FOR_PAGED_MEM select backing for new allocations,
  but **HSA_USE_SVM still let hsakmt register ordinary pointers through SVM**, bypassing Strata's own guard.
- On gfx1030 without XNACK, a CPU-page invalidation of an SVM range quiesces the process's queues, remaps, and resumes.
- "Failed restores" are restore-retry SMI events per node (129 ~ 43 worker retries), not proven missing pages. The
  errno isn't available.

## Fix (no flag, no arithmetic change)
- The immune policy also disables HSA_USE_SVM, and re-execs so all three settings are in the initial environment
  before any GPU call.
- Pageable conversation endpoints stage through one persistent 4 MiB mapped/portable GTT buffer per device, chunk by
  chunk; there is no pageable or VRAM fallback.
- Verifier/commit operand ranges (pointer type, managed status) are validated and logged at load, off the hot path.
- GTT is still subject to TTM eviction.
- **Not proven to be the cure.**

## Checks without GPU
- HIP gfx1030 build with zero option differences vs main (nice 19, ionice idle, -j4); build exit 0.
- 4 startup-policy cases (pre-main caching, PID and argument preservation).
- KFD parser tests.
- 8 synthetic window-report cases.

## Window SVMFIX (staging/90-windowsvmfix.sh; insert 56997, next round)
- 16 fresh loads: main/fix x agent/edit24 x pressure/none x 2 passes.
- Pressure is sized from MemAvailable, bounded, trap-cleaned and logged with reclaim/swap counters.
- Per load: journal fault deltas, KFD lines, crashes, tok/s, text identity.
- PASS needs all of:
  - main faults or stalls under pressure;
  - the fix never faults;
  - text is identical;
  - speed is within 2%.

  Otherwise FAIL, or INCONCLUSIVE when main doesn't reproduce.
- Runtime 60-90 min, worst case over 5 h on timeouts.
- The insert redirects to staging/svmfix-insert.out, because the window refuses if windowsvmfix.out exists.
