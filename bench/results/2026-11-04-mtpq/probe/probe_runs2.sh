#!/bin/bash
# second probe round (after probe_runs.sh): the acceptance-shaped objective (cross-entropy only where the target is in
# the recorded drafter's top 5, KL to the recorded drafter everywhere) and an in-sample capacity bound.
cd /home/ronald_rump/inbox/agents/claude/mtpq
P=/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/tools/mtp_adapt_probe.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
until [ -f logs/probe_runs.done ]; do sleep 30; done
run() { local tag=$1; shift; nice -n 10 venv-rocm/bin/python -I $P "$@" > logs/probe-$tag.log 2>&1; echo "$tag $? $(date +%H:%M)"; }
run fix5-kl1-r64 --train cap/corpus1,cap/corpus2 --eval cap/agentB,cap/edit24 --rank 64 --lr 2e-4 --epochs 4 --max-train 40000 --loss fix --fix-k 5 --kl 1.0
run insample-fix5-mlp1024 --train cap/agentB,cap/edit24 --eval cap/agentB,cap/edit24 --insample --mlp 1024 --lr 5e-4 --epochs 6 --loss fix --fix-k 5 --kl 0.3
echo done > logs/probe_runs2.done
