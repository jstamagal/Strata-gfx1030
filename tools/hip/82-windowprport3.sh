#!/bin/bash
# Prepared only. Coordinator queues this after the successful prport3 build slot.
# main / branch off / each of five flags / all; mirrored 2x36K reads + 256 decode.
# main/off/QSA/all also get mirrored 2x120K uncached reads + decode.
set -euo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
W=/home/ronald_rump/inbox/agents/claude/strata-q38-prport3
R=/home/ronald_rump/Strata_donttouch
export TMPDIR=$W/scratch
mkdir -p "$TMPDIR"
exec > "$H/windowprport3.out" 2>&1
trap 'rc=$?; echo "WINDOWPRPORT3 DONE exit $rc"; exit "$rc"' EXIT
echo "window PRPORT3 start $(date -Is)"
"$R/.venv/bin/python" -I "$W/tools/hip/prport3-window.py"
