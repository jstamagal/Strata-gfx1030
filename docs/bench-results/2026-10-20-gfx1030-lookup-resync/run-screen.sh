#!/usr/bin/env bash
set -eu
ulimit -c 0
cd /home/ronald_rump/inbox/agents/strata-cx-resync
for width in 9 10 11; do
 flock /tmp/strata-gpu.lock timeout -k 5 585 python3 tools/decode_probe.py "cx/screen$width.json" "screen$width-1" --warm --out cx/probe
done
