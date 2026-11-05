#!/usr/bin/env python3
"""PRPORT window reader: exact texts/work counts, per-case speed, T1/T2/T3 stage medians and gates."""
import importlib.util
import json
from pathlib import Path
import re
import statistics as st
import sys

FLAGS = ('STRATA_GDN_PR3226', 'STRATA_HEAD_NT25362', 'STRATA_ARGMAX_PR26812')
WANT = {'m': (0,0,0), 'o': (0,0,0), 'g': (1,0,0), 'n': (0,1,0), 'r': (0,0,1), 'a': (1,1,1)}
MARKERS = ('PRPORT GDN #3226:', 'PRPORT head #25362:', 'PRPORT argmax #26812:')

def load_trace(path):
    spec = importlib.util.spec_from_file_location('trace_t1', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def outputs(d):
    out = {}
    for f in sorted(d.glob('out_*.json')):
        x = json.loads(f.read_text())
        t = x['timings']
        n, rate = t['predicted_n'], t['predicted_per_second']
        if n <= 0 or rate <= 0:
            raise ValueError(f'{f}: invalid timing')
        c = x['choices'][0]
        out[f.stem[4:]] = (c['message']['content'], n, rate, c.get('finish_reason'),
                            t.get('draft_n_accepted'), t.get('draft_n'))
    return out

def inspect(ab, tp, fails, arms, agent, edit):
    ab = Path(ab)
    trace = load_trace(tp)
    bad = [f'{fails} harness/input failures'] if int(fails) else []
    stage, case_rates, pooled = {}, {}, {}
    for kind, prompts in (('agent', agent), ('edit', edit)):
        expected = {c['id'] for c in json.loads(Path(prompts).read_text())['cases']}
        ref = outputs(ab / f'prp_m_{kind}_1')
        if set(ref) != expected:
            bad.append(f'main {kind}: missing/extra cases {set(ref)^expected}')
        for arm in arms:
            total_n = total_s = 0
            for p in (1,2):
                name = f'prp_{arm}_{kind}_{p}'
                d = ab / name
                try:
                    out = outputs(d)
                    if set(out) != expected:
                        bad.append(f'{name}: missing/extra cases {set(out)^expected}')
                    diffs = []
                    for c, x in out.items():
                        if c in ref and (x[0],x[1],x[3],x[4],x[5]) != (ref[c][0],ref[c][1],ref[c][3],ref[c][4],ref[c][5]):
                            diffs.append(c)
                        total_n += x[1]; total_s += x[1]/x[2]
                        case_rates.setdefault((kind,arm,c), []).append(x[2])
                    if diffs:
                        bad.append(f'{name}: text/token/finish/draft work differs vs main pass 1: {diffs}')
                    cfg = json.loads((d/'cfg.json').read_text())
                    got = tuple(int(cfg['env'].get(k, 0)) for k in FLAGS)
                    if got != WANT[arm]:
                        bad.append(f'{name}: configured flags {got}, want {WANT[arm]}')
                    log = (d/'engine.log').read_text(errors='replace')
                    for on, mark in zip(WANT[arm], MARKERS):
                        if bool(on) != (mark in log):
                            bad.append(f'{name}: dispatch evidence {mark} expected={on}')
                    res = re.findall(r'(\d+)% of the experts resident', log)
                    if not res or any(x != '100' for x in res) or log.count('zero-doorbell graph') < 4:
                        bad.append(f'{name}: resident/zero-doorbell gate failed')
                    if re.search(r'KFD.*evict|illegal memory access|PRPORT FAILED', log, re.I):
                        bad.append(f'{name}: runtime fault/eviction marker')
                    summary = trace.summarize(d/'pipeline.trace')
                    if not any(summary.get(f's{s}_T{t}') is not None for s in (0,1) for t in (1,2,3)):
                        bad.append(f'{name}: no usable stage medians')
                    for s in (0,1):
                        for t in (1,2,3):
                            v = summary.get(f's{s}_T{t}')
                            if v is not None:
                                stage.setdefault((arm,s,t), []).append(v)
                    print(f'{name}: texts/work diffs {len(diffs)}/{len(out)} | {trace.line(summary)}')
                except (OSError, ValueError, KeyError, IndexError) as e:
                    bad.append(f'{name}: {e}')
            pooled[kind,arm] = total_n/total_s if total_s else 0
        for base in ('m','o'):
            for arm in arms:
                if arm == base:
                    continue
                ratios = [st.median(case_rates[kind,arm,c])/st.median(case_rates[kind,base,c])-1
                          for c in expected if (kind,arm,c) in case_rates and (kind,base,c) in case_rates]
                if ratios and pooled[kind,base]:
                    print(f'SET {kind} {arm} vs {base}: {pooled[kind,arm]:.2f} vs {pooled[kind,base]:.2f} tok/s; '
                          f'pooled {100*(pooled[kind,arm]/pooled[kind,base]-1):+.3f}%; '
                          f'per-case median {100*st.median(ratios):+.3f}% ({sum(x>0 for x in ratios)} faster)')
    for arm in arms:
        cells = []
        for s in (0,1):
            for t in (1,2,3):
                v, off = stage.get((arm,s,t), []), stage.get(('o',s,t), [])
                if v:
                    delta = f' ({1000*(st.mean(v)-st.mean(off)):+.1f} us vs off)' if off else ''
                    cells.append(f's{s} T{t} {st.mean(v):.4f} ms{delta}')
                else:
                    cells.append(f's{s} T{t} pending/no >=5-window sample')
        print(f'STAGE {arm}: ' + ' | '.join(cells))
    for x in bad:
        print('GATE FAIL:', x)
    print('WINDOWPRPORT ' + ('CHECK FAILED' if bad else 'COLLECTED'))
    return 1 if bad else 0

if __name__ == '__main__':
    ab,tp,fails,arms,agent,edit = sys.argv[1:7]
    sys.exit(inspect(ab,tp,fails,arms.split(','),agent,edit))
