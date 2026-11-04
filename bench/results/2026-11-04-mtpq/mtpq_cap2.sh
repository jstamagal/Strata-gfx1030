#!/bin/bash
# mtpq capture on Strata's bench/profile_corpus.json (45 prompts over 20 domains, 12 code): calibration data for the
# drafter's GPTQ that is disjoint from the agent/edit A/B prompts.  Live rt, live IQ3_S config, the capture-hardened
# binary (563dbb2f: no file I/O on the decode thread).  ~45 x 1200 tokens: about 7-8 min, ~10 GB of records.
H=/home/ronald_rump/inbox/agents/claude/strata-ab
E=/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/build-hip/strata
P=/home/ronald_rump/inbox/agents/claude/mtpq/prompts/corpus45.json
CAP=/home/ronald_rump/inbox/agents/claude/mtpq/cap/corpus
cd "$H" || exit 1
[ -x "$E" ] && [ -f "$P" ] || { echo "GATE FAIL: binary or prompts missing"; exit 1; }
[ -e "$H/ab/mtpq_cap_corpus" ] && { echo "GATE FAIL: $H/ab/mtpq_cap_corpus exists"; exit 1; }
[ -e "$CAP/steps.bin" ] && { echo "GATE FAIL: $CAP/steps.bin exists"; exit 1; }
mkdir -p "$CAP"
echo "mtpq corpus capture start $(date +%H:%M)"
sha256sum "$E"
env CFG="$H/qwen-iq3s.json" MODEL=qwen3.8-abl-iq3_s PROMPTS="$P" "$H/agab2.sh" mtpq_cap_corpus "EXE=$E" "STRATA_KV_PF_SLOTS=1" \
    "STRATA_MTP_CAPTURE=$CAP" "STRATA_PIPELINE_DEBUG=1" "STRATA_PIPELINE_TRACE=pipeline.trace"
echo "HARNESS_STATUS mtpq_cap_corpus $?"
grep -hE "STRATA_MTP_CAPTURE|records lost|never finished|error" $H/ab/mtpq_cap_corpus/engine.log | sort | uniq -c | head
ls -la "$CAP"
echo "mtpq corpus capture end $(date +%H:%M)"
