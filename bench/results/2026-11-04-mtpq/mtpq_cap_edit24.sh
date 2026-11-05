#!/bin/bash
# mtpq capture on the 24-case edit set (mtpq/prompts/edit24.json: 9 Python renames, 3 Python docstrings, 5 Rust renames,
# 3 Rust doc comments, 4 JSON config edits, all on llama.cpp / forgecode files, none from Strata; prompt lengths
# 3.3-7.2K chars like edit-prompts.json, 1200 max tokens via agab2.sh).  Offline held-out edit E[L] for drafter decisions:
# the 3-case edit capture (959 steps) is too small to see a 7-token loss.  Live rt, live IQ3_S config, the
# capture-hardened binary (no file I/O on the decode thread).  ~24 x 1200 tokens at ~350 tok/s: ~3 min with the load,
# ~550 MB of records (the 3-case capture is 67 MB).
H=/home/ronald_rump/inbox/agents/claude/strata-ab
E=/home/ronald_rump/inbox/agents/claude/strata-q38-mtpq/build-hip/strata
P=/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json
CAP=/home/ronald_rump/inbox/agents/claude/mtpq/cap/edit24
cd "$H" || exit 1
[ -x "$E" ] && [ -f "$P" ] || { echo "GATE FAIL: binary or prompts missing"; exit 1; }
[ -e "$H/ab/mtpq_cap_edit24" ] && { echo "GATE FAIL: $H/ab/mtpq_cap_edit24 exists"; exit 1; }
[ -e "$CAP/steps.bin" ] && { echo "GATE FAIL: $CAP/steps.bin exists"; exit 1; }
mkdir -p "$CAP"
echo "mtpq edit24 capture start $(date +%H:%M)"
sha256sum "$E" "$P"
env CFG="$H/qwen-iq3s.json" MODEL=qwen3.8-abl-iq3_s PROMPTS="$P" "$H/agab2.sh" mtpq_cap_edit24 "EXE=$E" "STRATA_KV_PF_SLOTS=1" \
    "STRATA_MTP_CAPTURE=$CAP" "STRATA_PIPELINE_DEBUG=1" "STRATA_PIPELINE_TRACE=pipeline.trace"
echo "HARNESS_STATUS mtpq_cap_edit24 $?"
grep -hE "STRATA_MTP_CAPTURE|records lost|never finished|error" $H/ab/mtpq_cap_edit24/engine.log | sort | uniq -c | head
ls -la "$CAP"
echo "mtpq edit24 capture end $(date +%H:%M)"
