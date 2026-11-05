#!/bin/bash
# adapter feasibility probes (CPU, one thread, nice 10): MoE-side adapters trained on the corpus capture toward the
# target's emitted tokens, scored on held-out agent B + edit24.  One run at a time.
cd /home/ronald_rump/inbox/agents/claude/mtpq
P=/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/tools/mtp_adapt_probe.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run() { local tag=$1; shift; nice -n 10 venv-rocm/bin/python -I $P --train cap/corpus1,cap/corpus2 --eval cap/agentB,cap/edit24 "$@" > logs/probe-$tag.log 2>&1; echo "$tag $? $(date +%H:%M)"; }
run r64-lr2e-4 --rank 64 --lr 2e-4 --epochs 4 --max-train 40000
run mlp1024-lr2e-4 --mlp 1024 --lr 2e-4 --epochs 4 --max-train 40000
echo done > logs/probe_runs.done
