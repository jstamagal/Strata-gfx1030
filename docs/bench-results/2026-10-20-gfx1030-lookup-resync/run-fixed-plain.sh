#!/usr/bin/env bash
set -eu
ulimit -c 0
cd /home/ronald_rump/inbox/agents/strata-cx-resync
for run in 1 2; do
 for arm in finish-base finish8; do
  flock /tmp/strata-gpu.lock timeout -k 5 585 python3 cx/prompt_fixed.py --config "cx/fixed-plain-$arm.json" --temperature 1.0 --top-p 0.95 --top-k 20 --runs 1 --out "cx/res-fixed-plain-$arm-$run"
 done
done
