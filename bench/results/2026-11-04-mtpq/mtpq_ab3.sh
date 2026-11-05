#!/bin/bash
# mtpq A/B 3: the corpus-calibrated and QAT drafters at <= 675 MiB of experts (KING's no-VRAM-growth rule), on the
# mtp/native-experts binary (main + native/mixed drafter-expert loading only; NTV parity), agent AND edit24, 2 passes
# (the second in reverse arm order).  Controls: live (rt) and the adopted s2gptq-a.
#   s2gptq_c   S2 blob, GPTQ on the full 45-prompt corpus capture (no agent/edit data)
#   qat        S2 blob, scale-only QAT from q38-s2-gptq-c1 (GPTQ on corpus half 1) trained on corpus half 2 + agent A;
#              offline it is NOT better than its base (agent B gated E[L] +1.1% vs c1 +2.3% at 0.7, KL 0.0466 vs 0.0477):
#              this arm checks on the engine that the QAT road is closed at this data scale
#   iq2c       IQ2_XXS gate/up (block GPTQ) + GPTQ'd Q2_0 down, full corpus, 637.5 MiB
# Agent cases 0/2/4 (agent A) are in s2gptq-a's calibration and qat's training; the other four are held out for every
# arm (paired line "held-out cases").  edit24 is held out for every arm.
# Every arm: STRATA_KV_PF_SLOTS=1 (live), pipeline trace on.  Gates per run: CUDA1 11776 expert slots, 100% resident,
# 4 zero-doorbell verify graphs; drafter MiB and CUDA1 free printed.  Text: md5 per case against live.
# Decision line: per-case paired accepted tokens (pass means, |delta| <= 2 tied, sign test) vs live and vs s2gptq.
# ~5 arms x (agent ~1.5 min + edit24 ~2.5 min) x 2 passes: ~40 min.
H=/home/ronald_rump/inbox/agents/claude/strata-ab
E=/home/ronald_rump/inbox/agents/claude/strata-mtp-native/build/strata
AGENT=/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json
EDIT24=/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json
READ=/home/ronald_rump/inbox/agents/claude/mtpq/py/ab_edit_read.py
M=/home/ronald_rump/Strata-data/mtp
QAT=${QAT:-q38-s2-qat-c1-lr2e-3}   # picked 21:51: lr 2e-3 kept epoch 3 (val KL -4%); lr 5e-3 diverged and kept epoch 0 (= its base, c1)
HELD=code_async_batcher,code_typescript_tool_dispatch,json_parallel_tool_plan,json_patch_tool_payload
ARMS=(
    "live|$M/rt"
    "s2gptq|$M/q38-s2-gptq-a"
    "s2gptq_c|$M/q38-s2-gptq-c"
    "qat|$M/$QAT"
    "iq2c|$M/q38-native-iq2xxs-gptq-c"
)
cd "$H" || exit 1
[ -x "$E" ] && [ -f "$EDIT24" ] && [ -f "$READ" ] || { echo "GATE FAIL: binary, edit24 or reader missing"; exit 1; }
grep -q "^build exit 0" $H/staging/mtpnative-build.log 2>/dev/null || { echo "GATE FAIL: mtp/native-experts build not OK"; exit 1; }
sha256sum "$E" "$EDIT24"
for a in "${ARMS[@]}"; do
    d=${a#*|}
    [ -f "$d/experts.bin" ] && [ -f "$d/dense.bin" ] || { echo "GATE FAIL: $d incomplete"; exit 1; }
    for s in agent edit24; do for p in p1 p2; do
        [ -e "$H/ab/mtpq3_${a%%|*}_${s}_$p" ] && { echo "GATE FAIL: $H/ab/mtpq3_${a%%|*}_${s}_$p exists"; exit 1; }
    done; done
done
unset STRATA_MTP_CAPTURE STRATA_DRAFT_TIMING STRATA_MTP_PROFILE STRATA_PIPELINE_TRACE
run() {
    local name=$1 prompts=$2 dir=$3
    env CFG="$H/qwen-iq3s.json" MODEL=qwen3.8-abl-iq3_s PROMPTS="$prompts" "$H/agab2.sh" "$name" "EXE=$E" \
        "STRATA_KV_PF_SLOTS=1" "ARG=--mtp $dir" "STRATA_PIPELINE_DEBUG=1" "STRATA_PIPELINE_TRACE=pipeline.trace"
    echo "HARNESS_STATUS $name $?"
}
echo "mtpq_ab3 start $(date +%H:%M)"
for a in "${ARMS[@]}"; do run "mtpq3_${a%%|*}_agent_p1" "$AGENT" "${a#*|}"; run "mtpq3_${a%%|*}_edit24_p1" "$EDIT24" "${a#*|}"; done
for (( i=${#ARMS[@]}-1; i>=0; i-- )); do a=${ARMS[$i]}
    run "mtpq3_${a%%|*}_edit24_p2" "$EDIT24" "${a#*|}"; run "mtpq3_${a%%|*}_agent_p2" "$AGENT" "${a#*|}"; done
P=s2gptq:live,s2gptq_c:live,qat:live,iq2c:live,s2gptq_c:s2gptq,qat:s2gptq,iq2c:s2gptq
python3 -I "$READ" "$H/ab" mtpq3 agent live,s2gptq,s2gptq_c,qat,iq2c "$P" "$HELD"
echo
python3 -I "$READ" "$H/ab" mtpq3 edit24 live,s2gptq,s2gptq_c,qat,iq2c "$P"
echo "mtpq_ab3 end $(date +%H:%M)"
