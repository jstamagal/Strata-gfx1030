#!/usr/bin/env python3
"""Correlate ROCTX pipeline markers with graph replay dispatches; refuse to guess GPU completion from CPU F1."""
import bisect
import collections
import csv
from pathlib import Path
import re
import statistics
import sys


def load(root):
    apis, marks, kernels = [], [], collections.defaultdict(list)
    for file in Path(root).rglob('*.csv'):
        with file.open() as stream:
            for raw in csv.DictReader(stream):
                row = {re.sub('[^a-z0-9]', '', k.lower()): v for k, v in raw.items() if k}
                def integer(*keys):
                    for key in keys:
                        try: return int(row[key])
                        except (KeyError, ValueError, TypeError): pass
                    return None
                start, end = integer('starttimestamp', 'startns'), integer('endtimestamp', 'endns')
                if start is None or end is None: continue
                text = ' '.join(str(v) for v in raw.values())
                corr = integer('correlationid', 'internalcorrelationid')
                marker = re.search(r'twocard:([A-Za-z0-9_]+):(\d+):(-?\d+):(-?\d+)', text)
                if marker: marks.append((start, marker[1], int(marker[2])))
                elif 'hipGraphLaunch' in text: apis.append((start, end, corr))
                elif 'kernel' in file.name.lower() and corr is not None: kernels[corr].append((start, end))
    return sorted(apis), sorted(marks), kernels


def analyze(apis, marks, kernels):
    ends = [row[1] for row in apis]
    # API lists are start-sorted; GraphLaunch calls are on the host loop. Sorting by end avoids any inter-thread assumption.
    by_end = sorted(apis, key=lambda row: row[1]); ends = [row[1] for row in by_end]
    pending, finished, device_begin, queued = {}, {}, {}, {}
    chain_begin = None
    samples = []
    for t, event, seq in marks:
        if event == 'L1':
            at = bisect.bisect_right(ends, t) - 1
            if at >= 0 and t - ends[at] <= 1_000_000:
                pending[seq] = by_end[at]
        elif event == 'F1' and seq in pending:
            _, _, corr = pending.pop(seq)
            dispatches = kernels.get(corr, []) if corr is not None else []
            if dispatches:
                gpu_done = max(end for _, end in dispatches)
                if gpu_done <= t: finished[seq] = (gpu_done, t)
        elif event == 'device_round_begin': device_begin[seq] = t
        elif event == 'device_round_end' and seq in device_begin:
            begin=device_begin.pop(seq)
            candidates=[a for a in apis if begin <= a[0] <= t]
            if len(candidates)==1: queued[seq]=candidates[0]
        elif event == 'chain_begin': chain_begin = t
        elif event == 'CL' and seq in finished and chain_begin is not None:
            gpu_done, f1 = finished.pop(seq)
            first=queued.pop(seq,None)
            if first is None:
                candidates = [a for a in apis if chain_begin <= a[0] <= t]
                if not candidates: continue
                first = candidates[0]
            rows = kernels.get(first[2], []) if first[2] is not None else []
            if not rows or chain_begin < f1: continue
            gpu_start = min(start for start, _ in rows)
            if gpu_start < gpu_done: continue
            samples.append(((f1-gpu_done)/1000, (t-f1)/1000, (gpu_start-gpu_done)/1000))
    return samples


def run(root):
    apis, marks, kernels = load(root)
    values = analyze(apis, marks, kernels)
    print(f'CORRELATED_TRACE {root}: GraphLaunch={len(apis)} markers={len(marks)} replay_correlations={len(kernels)} samples={len(values)}')
    if not values:
        print('PHASE2 NOT PROVEN: no matched graph-replay correlation IDs. Raw trace retained; no device-spin implementation is justified by this reader.')
        return 1
    for col, name in enumerate(('GPU_tail_to_host_F1_us', 'host_F1_to_CL_us', 'GPU_tail_to_next_MTP_round_start_us')):
        x = sorted(row[col] for row in values)
        print(f'PHASE2 {name}: n={len(x)} median={statistics.median(x):.3f} p95={x[int(.95*(len(x)-1))]:.3f}')
    print('PHASE2 TRACE COLLECTED: profiled timings, not unprofiled throughput. Prequeued device rounds are matched to their own graph replay, not to later host-submitted steps.')
    return 0


def selftest():
    apis = [(100, 110, 1), (200, 210, 2)]
    marks = [(120, 'L1', 1), (190, 'F1', 1), (195, 'chain_begin', 0), (215, 'CL', 1)]
    assert analyze(apis, marks, {1: [(130, 180)], 2: [(220, 230)]}) == [(0.01, 0.025, 0.04)]
    assert not analyze(apis, marks, {})
    assert not analyze(apis, marks, {1: [(130, 191)], 2: [(220, 230)]})
    early_apis=[(100,110,1),(150,155,3),(200,210,2)]
    early_marks=[(120,'L1',1),(140,'device_round_begin',1),(160,'device_round_end',1),
                 (190,'F1',1),(195,'chain_begin',0),(215,'CL',1)]
    assert analyze(early_apis,early_marks,{1:[(130,180)],2:[(220,230)],3:[(185,200)]})==[(0.01,0.025,0.005)]
    print('twocard profile reader SELFTEST PASSED (GPU/CPU components, missing correlation, impossible GPU finish)')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']: selftest()
    else: sys.exit(run(sys.argv[1]))
