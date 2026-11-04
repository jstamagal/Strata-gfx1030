#!/bin/bash
# mtpq Tier B: quantization-aware tuning of the S2 drafter's expert scales against the BF16 drafter (KL over the draft
# vocabulary, replayed captured drafter steps).  ONE card (CARD, default 0); no engine may run on either card.
# Base: q38-s2-gptq-c1 (GPTQ on corpus half 1).  Train: corpus half 2 + agent A; every 5th of those requests is the
# validation set that picks the epoch.  Held out: agent B + edit, scored once at the end (never steers anything).
# The tool refuses to run if the training data shares capture dirs or requests with the base's calibration set or
# with the held-out set.  Two learning rates, one after the other.  Expect ~10 GiB VRAM, ~4 GB host RSS, one CPU core,
# ~15-25 min per run.  Writes new rt dirs only (~/Strata-data/mtp/q38-s2-qat-c1-lr*).
Q=/home/ronald_rump/inbox/agents/claude/mtpq
C=$Q/cap
M=/home/ronald_rump/Strata-data/mtp
T=/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/tools
PY=$Q/venv-rocm/bin/python
CARD=${CARD:-0}
pgrep -f '[s]erve/server.py' >/dev/null && { echo "GATE FAIL: an engine server is running"; exit 1; }
pgrep -x strata >/dev/null && { echo "GATE FAIL: a strata process is running"; exit 1; }
[ -f $Q/logs/q38-s2-gptq-c1.done ] && [ -s $M/q38-s2-gptq-c1/experts.bin ] || { echo "GATE FAIL: base q38-s2-gptq-c1 not built"; exit 1; }
for d in corpus2 agentA agentB edit; do [ -s $C/$d/steps.bin ] || { echo "GATE FAIL: $C/$d missing"; exit 1; }; done
for lr in 2e-3 5e-3; do [ -e $M/q38-s2-qat-c1-lr$lr ] && { echo "GATE FAIL: $M/q38-s2-qat-c1-lr$lr exists"; exit 1; }; done
export HIP_VISIBLE_DEVICES=$CARD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCH_BLAS_PREFER_HIPBLASLT=0
echo "mtpq qat start $(date +%H:%M) card $CARD"
/opt/rocm/bin/rocm-smi --showuse --showmemuse 2>/dev/null | grep -E "^(GPU|card)|GPU\[" | head -8
$PY -I -c "
import torch
assert torch.cuda.is_available(), 'no HIP device'
print(torch.__version__, torch.cuda.get_device_name(0))
a = torch.randn(512, 2560); b = torch.randn(2560, 640)
d = float((a.cuda() @ b.cuda()).cpu().sub(a @ b).abs().max())
print('matmul max |gpu - cpu|', d); assert d < 1e-2" || { echo "GATE FAIL: device check"; exit 1; }
for lr in 2e-3 5e-3; do
    O=$M/q38-s2-qat-c1-lr$lr
    $PY -I $T/mtp_qat.py --train $C/corpus2,$C/agentA --base $M/q38-s2-gptq-c1 --test $C/agentB,$C/edit --out $O \
        --device cuda --epochs 8 --batch 256 --lr $lr --wd 1e-2 --val-every 5 > $Q/logs/qat-c1-lr$lr.log 2>&1
    echo "QAT lr $lr status $? $(date +%H:%M)"
    grep -E "^(steps|tuning|teacher|epoch|kept|held-out|peak|wrote)|disjoint|Error|GATE|shares" $Q/logs/qat-c1-lr$lr.log
done
echo "mtpq qat end $(date +%H:%M)"
