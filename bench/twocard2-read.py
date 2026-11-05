#!/usr/bin/env python3
"""Strict TC2 identity/finite-output gates; speed and stage times are read only after valid responses exist."""
import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import sys

ARMS=('m','o','g','d','b')
FLAGS=('STRATA_PF_GROUP_SCRATCH','STRATA_PL_DEVICE_CHAIN')
ROOT=Path(__file__).resolve().parent.parent

def response(path, request, prompt=False):
    j=json.loads(Path(path).read_text()); req=json.loads(Path(request).read_text())
    c=j['choices'][0]; t=j['timings']; text=c['message']['content']
    if not isinstance(text,str) or not text or t['predicted_n']<=0: raise ValueError('missing/empty output')
    metric='prompt_per_second' if prompt else 'predicted_per_second'
    if not math.isfinite(t[metric]) or t[metric]<=0: raise ValueError('invalid timing')
    if prompt and t['prompt_n']<35000: raise ValueError('36K read was short/cached')
    return (text,req,t['prompt_n'],t['predicted_n'],c.get('finish_reason')),t

def log_gate(log,arm):
    bad=[]
    res=re.findall(r'(\d+)% of the experts resident',log)
    if not res or set(res)!={'100'} or 'zero-doorbell graph' not in log: bad.append('residency/graph gate')
    if re.search(r'ERR |non-finite|NaN logits|window never finished|timed out|device-tail join failed|GPU fault|OVERLAP',log):
        bad.append('error, non-finite output, timeout or overlap')
    group=arm in ('g','b'); device=arm in ('d','b')
    if group and ('STRATA_PF_GROUP_SCRATCH on' not in log or 'group allocation:' not in log or 'group lifetime:' not in log or 'all MoE spans disjoint' not in log):
        bad.append('group fix/check never ran')
    counts=re.findall(r'strata mtp device chain: queued=(\d+) adopted=(\d+)',log)
    if device and (not counts or int(counts[-1][1])==0): bad.append('device handoff never adopted a round')
    if not device and counts: bad.append('device handoff ran with flag off')
    return bad

def read(ab,trace,fails,cfg):
    ab=Path(ab); frozen=json.loads(Path(cfg).read_text()); bad=[f'{fails} harness/test/input checks failed'] if fails else []
    spec=importlib.util.spec_from_file_location('trace_t1',trace); tp=importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)
    stages=collections.defaultdict(list)
    for kind in ('agent','edit','prompt'):
        ref={}; speeds={}
        for arm in ARMS:
            samples=[]
            for pas in (1,2):
                name=f'tc2_{arm}_{kind}_{pas}'; d=ab/name
                try:
                    config=json.loads((d/'cfg.json').read_text()); env=config['env']
                    want={FLAGS[0]:'1'} if arm=='g' else {FLAGS[1]:'1'} if arm=='d' else dict.fromkeys(FLAGS,'1') if arm=='b' else {}
                    for flag in FLAGS:
                        if env.get(flag)!=want.get(flag): bad.append(f'{name}: wrong flag {flag}')
                    if env.get('STRATA_PF_GROUP_CHECK')!='1': bad.append(f'{name}: missing allocation/source checks')
                    if config['args']!=frozen['args'] or config['layer_split']!=frozen['layer_split']: bad.append(f'{name}: args/split drift')
                    exe=frozen['exe'] if arm=='m' else str(ROOT/'build-hip/strata')
                    if config['exe']!=exe: bad.append(f'{name}: wrong executable')
                    for k,v in frozen['env'].items():
                        if k not in (*FLAGS,'STRATA_PF_GROUP_CHECK') and env.get(k)!=v: bad.append(f'{name}: live env drift {k}')
                    log=(d/'engine.log').read_text(errors='replace')
                    bad.extend(f'{name}: {x}' for x in log_gate(log,arm))
                    files=sorted(d.glob('long[12].json' if kind=='prompt' else 'out_*.json'))
                    expected=2 if kind=='prompt' else 6 if kind=='agent' else 24
                    if len(files)!=expected: bad.append(f'{name}: {len(files)}/{expected} outputs')
                    current={}
                    for f in files:
                        req=d/(f'req{f.stem[4:]}.json' if kind=='prompt' else f'req_{f.stem[4:]}.json')
                        current[f.name],t=response(f,req,kind=='prompt')
                        metric='prompt_per_second' if kind=='prompt' else 'predicted_per_second'
                        n=t['prompt_n'] if kind=='prompt' else t['predicted_n']
                        samples.append((n,t[metric]))
                        print(f'ARM {name} {f.name}: {t[metric]:.3f} tok/s prompt_n={t["prompt_n"]} gen_n={t["predicted_n"]} md5={hashlib.md5(current[f.name][0].encode()).hexdigest()}')
                    if arm=='m' and pas==1: ref=current
                    if set(current)!=set(ref): bad.append(f'{name}: cases differ from main')
                    for key in current.keys()&ref.keys():
                        if current[key]!=ref[key]: bad.append(f'{name} {key}: TEXT/request/count/finish differs from main')
                    if kind!='prompt':
                        s=tp.summarize(d/'pipeline.trace')
                        if not s['verdicts']: bad.append(f'{name}: no trace verdicts')
                        print('TRACE',name,tp.line(s))
                        for stage in (0,1):
                            for T in (1,2,3):
                                if s.get(f's{stage}_T{T}') is not None: stages[kind,arm,stage,T].append(s[f's{stage}_T{T}'])
                    for line in log.splitlines():
                        if line.startswith(('group layout:','strata mtp device chain:')): print('ACTIVATION',name,line)
                except Exception as exc: bad.append(f'{name}: {exc}')
            total=sum(n for n,_ in samples); sec=sum(n/rate for n,rate in samples)
            speeds[arm]=total/sec if sec else 0
        for arm in ARMS:
            for base in ('m','o'):
                a,b=speeds[arm],speeds[base]
                print(f'SET {kind} {arm} vs {base}: {a:.3f} vs {b:.3f} tok/s ({100*(a/b-1) if b else float("nan"):+.3f}%)')
    for (kind,arm,stage,T),values in sorted(stages.items()):
        v=statistics.median(values); base=stages.get((kind,'o',stage,T),[])
        delta=(v-statistics.median(base))*1000 if base else float('nan')
        print(f'STAGE {kind} {arm} card{stage} T{T}: median-of-run-medians {v:.4f} ms ({delta:+.3f} us vs o), n={len(values)}')
    for x in bad: print('GATE FAIL:',x)
    print('WINDOWTWOCARD2 '+('CHECK FAILED' if bad else 'COLLECTED'))
    return bool(bad)

def selftest():
    import tempfile
    with tempfile.TemporaryDirectory(dir=ROOT/'scratch',prefix='tc2-reader-') as td:
        td=Path(td); out=td/'out.json'; req=td/'req.json'; req.write_text('{"case":1}')
        good={'choices':[{'message':{'content':'exact'},'finish_reason':'length'}],
              'timings':{'predicted_n':32,'prompt_n':36404,'predicted_per_second':150.,'prompt_per_second':2600.}}
        out.write_text(json.dumps(good)); a,_=response(out,req,True); assert a[0]=='exact'
        for mutation in ('error','empty','cached'):
            j=json.loads(json.dumps(good))
            if mutation=='error': j={'error':{'message':'non-finite (NaN) twice in a row'}}
            elif mutation=='empty': j['choices'][0]['message']['content']=''
            else: j['timings']['prompt_n']=10
            out.write_text(json.dumps(j))
            try: response(out,req,True)
            except (ValueError,KeyError): pass
            else: raise AssertionError(mutation)
        base='100% of the experts resident\nzero-doorbell graph\n'
        group='STRATA_PF_GROUP_SCRATCH on\ngroup allocation: GU\ngroup lifetime: ordered\nall MoE spans disjoint\n'
        device='strata mtp device chain: queued=20 adopted=19\n'
        assert not log_gate(base,'o') and not log_gate(base+group,'g') and not log_gate(base+device,'d')
        assert not log_gate(base+group+device,'b')
        assert log_gate(base+group+'NaN logits','g') and log_gate(base+group+'OVERLAP','g')
        assert log_gate(base,'d') and log_gate(base+device,'o') and log_gate(base,'g')
    print('TC2 reader SELFTEST PASSED: finite/prompt/residency/source/overlap/handoff gates; error/empty/cached responses rejected')

if __name__=='__main__':
    if sys.argv[1:]==['--selftest']: selftest()
    else: sys.exit(read(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]))
