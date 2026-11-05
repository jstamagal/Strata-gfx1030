#!/bin/bash
# Prepared only. Coordinator queues this after a successful owner build slot.
# Main vs branch off, wide J, mul24, each mode-2 area, vendor mode-2,
# three Q8K layouts, int8 QK, checkpoint recycling, and all on.
# Each load: two fresh 36K reads, or agent/edit24; two mirrored passes.
# Main/off/int8-QK/all also get two fresh 120K reads + 256-token decode per load,
# mirrored, with text identity and T1/T2/T3 stage medians in ab/owner/results.json.
set -euo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
W=/home/ronald_rump/inbox/agents/claude/strata-q38-owner
export TMPDIR=$W/scratch CCACHE_TEMPDIR=$W/scratch
mkdir -p "$TMPDIR"
exec > "$H/windowowner.out" 2>&1
trap 'rc=$?; echo "WINDOWOWNER DONE exit $rc"; exit "$rc"' EXIT
echo "window OWNER start $(date -Is)"
python3 -I "$W/tools/hip/owner_window.py"
