#!/bin/bash
# Expect name: owner. Prepared only; coordinator starts/queues this builder.
# Main options replay + drift gates; private vendor snapshot with owner 0004..0006;
# isolated mode-2 variants, then parity/microbench in this slot only (attention on both cards).
set -euo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
W=/home/ronald_rump/inbox/agents/claude/strata-q38-owner
export TMPDIR=$W/scratch CCACHE_TEMPDIR=$W/scratch
export PATH=${PATH//\/home\/ronald_rump\/.venv\/bin:/}
mkdir -p "$TMPDIR"
until [ -f "$H/buildslot.open" ] && grep -Eq '(^|[[:space:]])owner([[:space:]]|$)' "$H/buildslot.expect" 2>/dev/null; do sleep 20; done
exec > "$H/staging/owner-build.log" 2>&1
trap 'rc=$?; touch "$H/buildslot.done.owner" || rc=$?; echo "build exit $rc"; exit "$rc"' EXIT
SOURCE_SHA=$(git -C "$W" rev-parse HEAD)
echo "owner build start $(date -Is) $SOURCE_SHA"
git -C "$W" diff --quiet && git -C "$W" diff --cached --quiet || { echo 'GATE FAIL: tracked source changes are not committed'; exit 94; }
sha256sum /home/ronald_rump/Strata_donttouch/build-hip/strata \
    /home/ronald_rump/Strata_donttouch/build-hip/CMakeCache.txt \
    /home/ronald_rump/Strata_donttouch/strata-sc117-IQ3_S-qwen-abliterated.json > "$TMPDIR/owner-main-inputs.sha256"
cp /home/ronald_rump/Strata_donttouch/strata-sc117-IQ3_S-qwen-abliterated.json "$H/staging/owner-build-live.json"
python3 -I "$W/tools/hip/owner_build.py" build
python3 -I "$W/tools/hip/owner_build.py" tests
[ "$SOURCE_SHA" = "$(git -C "$W" rev-parse HEAD)" ] && git -C "$W" diff --quiet || { echo 'GATE FAIL: source changed during build/test'; exit 95; }
sha256sum -c --quiet "$TMPDIR/owner-main-inputs.sha256"
sha256sum /home/ronald_rump/Strata_donttouch/build-hip/strata \
    /home/ronald_rump/Strata_donttouch/build-hip/CMakeCache.txt "$W"/build-owner-*/strata "$W"/build-owner-*/hip_owner_attention \
    "$W"/build-owner-*/hip_owner_prompt_attention \
    "$W"/build-owner-*/hip_prefill_expert_bench "$W"/build-owner-*/hip_prefill_kquant_parity \
    "$W"/build-owner-*/hip_decode_expert_lab "$W"/build-owner-*/hip_head_parity \
    "$W"/build-owner-*/hip_head_lab "$W"/build-owner-*/hip_mmvq_row_parity \
    "$W"/build-owner-*/owner_checkpoint_test "$W"/build-owner-*/owner_expert_fixture_test "$W"/build-owner-*/hip_owner_select_bench \
    "$W"/build-owner-*/hip_owner_topk_parity \
    > "$H/staging/owner-build.sha256"
printf '%s\n' "$SOURCE_SHA" > "$H/staging/owner-build.commit"
echo "owner build end $(date -Is)"
