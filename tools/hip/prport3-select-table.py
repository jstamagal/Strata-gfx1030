#!/usr/bin/env python3
"""Select native gfx1030 TJ cells from slot measurements, preserving vendor cells."""
import json
import math
from pathlib import Path
import re
import sys

root, dest = map(Path, sys.argv[1:])
selected = {}
rows = (40, 80, 160)
for typ in (18, 21, 22, 20):
    shape = 'down' if typ == 20 else 'gate\\+up'
    by_tile = {}
    for tile in (8, 12, 16, 20, 24, 32, 40):
        values = []
        for nr in rows:
            text = (root / f'table-{typ}-{tile}-{nr}.log').read_text()
            found = re.findall(rf'time\s+\S+\s+{shape}\s+16 x {nr} rows, from their own blobs: product ([0-9.]+) ms', text)
            if len(found) != 1 or float(found[0]) <= 0:
                raise ValueError(f'missing/invalid native timing {typ=} {tile=} {nr=}')
            values.append(float(found[0]))
        by_tile[tile] = values
    baseline = by_tile[20]
    ratios = {tj: math.exp(sum(math.log(a/b) for a, b in zip(v, baseline))/len(rows)) for tj, v in by_tile.items()}
    best = min(ratios, key=ratios.get)
    if ratios[best] >= 0.99:
        best = 20
    selected[typ] = best
    print(f'gfx1030 type {typ}: native TJ={best}; old=20; geometric timing ratios {ratios}')
    (root / f'table-type-{typ}.json').write_text(json.dumps({'rows': rows, 'ms': by_tile, 'ratios': ratios, 'selected': best}, indent=2)+'\n')
# Explicit non-native cells: vendor MMQ's existing gfx1030 table is retained.
selected[14] = selected[8] = 0
with dest.open('w') as out:
    for typ, tj in sorted(selected.items()):
        out.write(f'{typ} {tj}\n')
print(f'gfx1030 table {dest}; Q6_K/Q8_0 0=preserve vendor dispatch, not a native-tile speed claim')
