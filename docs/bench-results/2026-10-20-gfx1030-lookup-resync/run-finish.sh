#!/usr/bin/env bash
set -eu
ulimit -c 0
cd /home/ronald_rump/inbox/agents/strata-cx-resync
check_probe() {
  python3 - "$1" <<'PY'
import json,sys
from pathlib import Path
rows=json.loads(Path('cx/probe/probe-'+sys.argv[1]+'.json').read_text())
ref=json.loads(Path('cx/probe/probe-base-2.json').read_text())
assert len(rows)==8 and all(not r.get('err') and r.get('tps',0)>0 for r in rows), rows
assert [(r['arm'],r.get('sha')) for r in rows]==[(r['arm'],r.get('sha')) for r in ref], rows
PY
}
for item in finish-base-1 finish8-1 finish-base-2 finish8-2 finish-base-3 finish12-1 finish-base-4 finish12-2; do
  arm=${item%-*}
  flock /tmp/strata-gpu.lock timeout -k 5 585 python3 tools/decode_probe.py "cx/$arm.json" "$item" --warm --out cx/probe
  check_probe "$item"
done
