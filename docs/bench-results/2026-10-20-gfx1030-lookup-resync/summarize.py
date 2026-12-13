"""Summarize raw decode_probe rows; each chat rate pools generated tokens/time."""
import json
import statistics
import sys
from pathlib import Path

for prefix in sys.argv[1:]:
    runs = []
    for path in sorted(Path('cx/probe').glob(f'probe-{prefix}-[0-9]*.json')):
        rows = json.loads(path.read_text())
        result = {}
        for arm in ('T0', 'T1', 'C'):
            selected = [r for r in rows if r['arm'] == arm]
            assert selected and all(not r.get('err') and r['tps'] > 0 for r in selected)
            result[arm] = sum(r['gen'] for r in selected) / sum(r['gen'] / r['tps'] for r in selected)
            result[arm + '_kept'] = 100 * sum(r['accepted'] for r in selected) / sum(r['offered'] for r in selected)
            result[arm + '_sha'] = ''.join(r['sha'][:4] for r in selected) if arm != 'C' else selected[0]['sha']
        runs.append(result)
        print(path.stem, json.dumps(result))
    if runs:
        print(prefix, 'means', json.dumps({arm: statistics.mean(r[arm] for r in runs) for arm in ('T0','T1','C')}))
