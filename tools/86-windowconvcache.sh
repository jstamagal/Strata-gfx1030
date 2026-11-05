#!/bin/bash
# Window CONVCACHE: fixed synthesized coding-agent turns, backward edits and compaction at 32K/64K/128K.
# Five arms: main current / branch flag-off / spread / uniform(6, recent=1) / uniform + disk L2.
# Two mirrored passes; each size starts cold and restarts once after forced RAM-cache eviction.
# Per request: actual engine tokens re-read, TTFT, whole latency, output identity. Per arm: peak tree RSS.
# The disk arm is NOT QUALIFIED on the live layer split (session format v1 guard); never silently change geometry.
# Prepared only. Queue owner sets CONVCACHE_RUN_GPU=1 to run it. --prepare-only never starts an engine.
set -euo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
W=/home/ronald_rump/inbox/agents/claude/strata-q38-convcache
PY=$R/.venv/bin/python
DRIVER=$W/tools/replay_convcache.py
export TMPDIR=$W/scratch
mkdir -p "$TMPDIR"
if [ "${1:-}" = --prepare-only ]; then
    exec "$PY" -I "$DRIVER" prepare --config "$R/strata-sc117-IQ3_S-qwen-abliterated.json" \
        --out "$TMPDIR/convcache-corpus.json"
fi
[ "${CONVCACHE_RUN_GPU:-}" = 1 ] || { echo 'GATE FAIL: queue/operator must set CONVCACHE_RUN_GPU=1'; exit 89; }
echo "window CONVCACHE start $(date -Is)"
(
    trap 'rc=$?; echo "WINDOWCONVCACHE exit $rc"' EXIT
    [ "$(tail -1 "$H/staging/convcache-build.log")" = 'build exit 0' ] || { echo 'GATE FAIL: convcache build incomplete'; exit 1; }
    sha256sum -c --quiet "$H/staging/convcache-build.sha256"
    [ "$(cat "$H/staging/convcache-build.commit")" = "$(git -C "$W" rev-parse HEAD)" ] || { echo 'GATE FAIL: branch changed since build'; exit 1; }
    drift=$(git -C "$W" log --oneline "HEAD..$(git -C "$R" rev-parse main)" -- src include CMakeLists.txt serve | head -20)
    [ -z "$drift" ] || { echo 'GATE FAIL: branch lacks main engine/server commits'; echo "$drift"; exit 1; }
    RUN=$H/ab/convcache-$(date +%Y%m%d-%H%M%S)
    [ ! -e "$RUN" ] || { echo 'GATE FAIL: output already exists'; exit 1; }
    CFG=$TMPDIR/convcache-live-$(date +%s).json
    cp "$R/strata-sc117-IQ3_S-qwen-abliterated.json" "$CFG"
    SHA=$TMPDIR/convcache-inputs-$(date +%s).sha256
    sha256sum "$R/build-hip/strata" "$W/build-hip/strata" "$CFG" "$DRIVER" > "$SHA"
    "$PY" -I "$DRIVER" prepare --config "$CFG" --out "$TMPDIR/convcache-corpus.json"
    # A skipped disk arm yields exit 3 and a visible INCOMPLETE summary; a text mismatch yields exit 1.
    status=0
    "$PY" -I "$DRIVER" run --config "$CFG" --corpus "$TMPDIR/convcache-corpus.json" --out "$RUN" \
        --arms "${CONVCACHE_ARMS:-current,off,spread,uniform,disk}" --passes "${CONVCACHE_PASSES:-2}" \
        --port "${CONVCACHE_PORT:-8096}" || status=$?
    sha256sum -c --quiet "$SHA"
    cp "$SHA" "$RUN/inputs.sha256"
    echo "results $RUN/summary.json"
    exit "$status"
) > "$H/windowconvcache.out" 2>&1
