#!/bin/bash
# mtpq edit24 A/B: does the adopted drafter (s2gptq-a) cost edits?  The 3-case edit arm can't say: AB2's -0.6% is 7
# accepted tokens over 3 deterministic cases (one draw).  24 edit cases (mtpq/prompts/edit24.json: Python/Rust renames,
# docstrings / doc comments, JSON config edits on llama.cpp and forgecode files, none from Strata, none in any GPTQ
# calibration set), live IQ3_S config, 2 passes (the second in reverse arm order).  Acceptance is deterministic, so the
# second pass is for timing and stalls only; the decision is per-case paired accepted tokens (won / lost / sign test).
# Arms (name|binary|rt dir):
#   live, s2gptq       main's build-hip binary (the adoption question)
#   livebr, iq2g       the strata-q38-mtpq branch binary (main + native/mixed drafter experts + capture hook, capture
#                      off): iq2g (IQ2_XXS gate/up + GPTQ Q2_0 down, 637.5 MiB of experts, 37.5 MiB under live) needs the
#                      native loader; livebr is its same-binary timing control, and live vs livebr acceptance must match
#                      case for case (same S2 drafter on both binaries).
# Every arm: STRATA_KV_PF_SLOTS=1 (live), pipeline trace on.  Gates per run: CUDA1 11776 expert slots, 100% resident,
# 4 zero-doorbell verify graphs; drafter MiB and CUDA1 free VRAM printed.  Text: md5 per case against live.
# ~24 x 1200 tokens at ~350 tok/s + ~35 s load: ~2.5 min per run, 8 runs, ~20 min.
H=/home/ronald_rump/inbox/agents/claude/strata-ab
MAIN=/home/ronald_rump/Strata_donttouch/build-hip/strata
BR=/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/build-hip/strata
EDIT24=/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json
READ=/home/ronald_rump/inbox/agents/claude/mtpq/py/ab_edit_read.py
M=/home/ronald_rump/Strata-data/mtp
ARMS=(
    "live|$MAIN|$M/rt"
    "s2gptq|$MAIN|$M/q38-s2-gptq-a"
    "livebr|$BR|$M/rt"
    "iq2g|$BR|$M/q38-native-iq2xxs-gptq-a"
)
cd "$H" || exit 1
[ -f "$EDIT24" ] && [ -f "$READ" ] || { echo "GATE FAIL: prompts or reader missing"; exit 1; }
sha256sum "$EDIT24"
for a in "${ARMS[@]}"; do
    IFS='|' read -r n e d <<< "$a"
    [ -x "$e" ] || { echo "GATE FAIL: $e missing"; exit 1; }
    [ -f "$d/experts.bin" ] && [ -f "$d/dense.bin" ] || { echo "GATE FAIL: $d incomplete"; exit 1; }
    for p in p1 p2; do [ -e "$H/ab/mtpqe_${n}_edit24_$p" ] && { echo "GATE FAIL: $H/ab/mtpqe_${n}_edit24_$p exists"; exit 1; }; done
done
sha256sum "$MAIN" "$BR"
unset STRATA_MTP_CAPTURE STRATA_DRAFT_TIMING STRATA_MTP_PROFILE STRATA_PIPELINE_TRACE
run() {
    local a=$1 p=$2 n e d
    IFS='|' read -r n e d <<< "$a"
    env CFG="$H/qwen-iq3s.json" MODEL=qwen3.8-abl-iq3_s PROMPTS="$EDIT24" "$H/agab2.sh" "mtpqe_${n}_edit24_$p" "EXE=$e" \
        "STRATA_KV_PF_SLOTS=1" "ARG=--mtp $d" "STRATA_PIPELINE_DEBUG=1" "STRATA_PIPELINE_TRACE=pipeline.trace"
    echo "HARNESS_STATUS mtpqe_${n}_edit24_$p $?"
}
echo "mtpq_ab_edit24 start $(date +%H:%M)"
for a in "${ARMS[@]}"; do run "$a" p1; done
for (( i=${#ARMS[@]}-1; i>=0; i-- )); do run "${ARMS[$i]}" p2; done
python3 -I "$READ" "$H/ab" mtpqe edit24 live,s2gptq,livebr,iq2g s2gptq:live,livebr:live,iq2g:livebr,iq2g:live
echo "mtpq_ab_edit24 end $(date +%H:%M)"
