#!/usr/bin/env python3
"""Read the exact two-card matrix, graph reuse, copy reachability, stage medians, and host-visible chain gaps."""
import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import sys

ARMS = ('m', 'o', 's', 'v', 'k', 'c', 'g', 'h', 'a')
FLAGS = ('STRATA_MTP_SOURCE_COPY_KERNEL', 'STRATA_VERIFY_SOURCE_COPY_KERNEL', 'STRATA_DRAFT_KV_COPY_KERNEL',
         'STRATA_PREFILL_MAX', 'STRATA_PF_GROUP_SCRATCH', 'STRATA_PF_HC_REGION')
WANT = {'m': {}, 'o': {}, 's': {FLAGS[0]: '1'}, 'v': {FLAGS[1]: '1'}, 'k': {FLAGS[2]: '1'},
        'c': {FLAGS[3]: '0,2048'}, 'g': {FLAGS[4]: '1'}, 'h': {FLAGS[5]: '1'},
        'a': dict(zip(FLAGS, ('1', '1', '1', '0,2048', '1', '1')))}


def latency(path):
    """F1 is HOST-observed finish, not the GPU completion time. Never label its gap as GPU->host poll latency."""
    reqs, cur = [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith('# request'):
            cur = []; reqs.append(cur); continue
        f = line.split()
        if cur is not None and len(f) >= 3:
            try: cur.append((float(f[0]), f[1], int(f[2])))
            except ValueError: pass
    gaps = []
    for req in reqs[1:] if len(reqs) > 1 else reqs:
        f1 = {}
        for t, event, seq in req:
            if event == 'F1': f1[seq] = t
            elif event == 'CL' and seq in f1: gaps.append((t - f1.pop(seq)) * 1000)
    if not gaps: return None
    gaps.sort()
    return len(gaps), statistics.median(gaps), gaps[int(.95 * (len(gaps) - 1))]


def read(ab, trace_module, fails, cfg_path):
    ab = Path(ab)
    spec = importlib.util.spec_from_file_location('trace_t1', trace_module)
    tp = importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)
    frozen = json.loads(Path(cfg_path).read_text())
    bad = [f'{fails} harness/input check(s) failed'] if fails else []
    stages = collections.defaultdict(list)
    pooled = {}
    for kind in ('agent', 'edit', 'prompt'):
        reference = {}
        for arm in ARMS:
            values = []
            for p in (1, 2):
                name = f'tc_{arm}_{kind}_{p}'; d = ab / name
                try:
                    cfg = json.loads((d / 'cfg.json').read_text()); env = cfg['env']
                    wanted_exe = frozen['exe'] if arm == 'm' else str(Path(__file__).resolve().parent.parent / 'build-hip/strata')
                    if cfg['exe'] != wanted_exe: bad.append(f'{name}: wrong executable')
                    for key, value in frozen['env'].items():
                        if key not in FLAGS and env.get(key) != value: bad.append(f'{name}: live env drift {key}')
                    for flag in FLAGS:
                        if env.get(flag) != WANT[arm].get(flag): bad.append(f'{name}: wrong flag {flag}')
                    if cfg['args'] != frozen['args'] or cfg['layer_split'] != frozen['layer_split']:
                        bad.append(f'{name}: args/split differ from frozen live')
                    if env.get('STRATA_TWOCARD_AUDIT') != '1': bad.append(f'{name}: audit not enabled')
                    log = (d / 'engine.log').read_text(errors='replace')
                    resident = re.findall(r'(\d+)% of the experts resident', log)
                    if not resident or set(resident) != {'100'}: bad.append(f'{name}: not fully resident {resident}')
                    if 'zero-doorbell graph' not in log: bad.append(f'{name}: no resident graph')
                    if re.search(r'ERR |GPU fault|window never finished|timed out|nonfinite_hit', log):
                        bad.append(f'{name}: error/hang in engine log')
                    if arm != 'm' and 'twocard graph: capture' not in log: bad.append(f'{name}: no branch graph audit')
                    cap = re.findall(r'twocard prompt: stage=(\d+) chunk=(\d+) cap=(\d+)', log)
                    if arm in ('c', 'a') and not any(s == '1' and int(c) <= 2048 for s, c, _ in cap):
                        bad.append(f'{name}: stage-local cap never took effect')
                    if arm in ('s', 'a') and not re.search(r'twocard copy: flag=STRATA_MTP_SOURCE_COPY_KERNEL floats=\d+ kernel=1', log):
                        bad.append(f'{name}: MTP source kernel copy never ran')
                    if kind == 'prompt' and arm in ('k', 'a') and not re.search(r'twocard copy: flag=STRATA_DRAFT_KV_COPY_KERNEL floats=\d+ kernel=1', log):
                        bad.append(f'{name}: E-9 kernel copy never ran')
                    if arm in ('h', 'a') and 'STRATA_PF_HC_REGION on' not in log:
                        bad.append(f'{name}: HC region flag never took effect')
                    if kind != 'prompt':
                        summary = tp.summarize(d / 'pipeline.trace')
                        if not summary['verdicts']: bad.append(f'{name}: empty pipeline trace')
                        print('TRACE', name, tp.line(summary))
                        for stage in (0, 1):
                            for width in (1, 2, 3):
                                value = summary.get(f's{stage}_T{width}')
                                if value is not None: stages[kind, arm, stage, width].append(value)
                        lat = latency(d / 'pipeline.trace')
                        if lat:
                            print(f'HOST_HANDOFF {name}: host-observed F1->CL n={lat[0]} median={lat[1]:.3f} us p95={lat[2]:.3f} us; GPU->host polling NOT measured')
                        else: bad.append(f'{name}: no verdict->chain observations')
                    captures = collections.Counter(re.findall(r'twocard graph: capture owner=(\S+) kind=(\S+) shape=(\d+) variant=(\d+)', log))
                    print('GRAPH_REUSE', name, 'capture-attempts', sum(captures.values()), 'unique identity/kind/shape/variant', len(captures),
                          'repeat-attempts', sum(n-1 for n in captures.values()))
                    for line in sorted(set(log.splitlines())):
                        if (line.startswith('twocard copy:') or 'PF_GROUP_SCRATCH=1 is ignored' in line or line.startswith('twocard prompt:')
                                or 'STRATA_PF_GROUP_SCRATCH on' in line or 'STRATA_PF_HC_REGION on' in line):
                            print('REACHED', name, line)
                    files = sorted(d.glob('long[12].json' if kind == 'prompt' else 'out_*.json'))
                    expected = 2 if kind == 'prompt' else (6 if kind == 'agent' else 24)
                    if len(files) != expected: bad.append(f'{name}: expected {expected} outputs, got {len(files)}')
                    current = {}
                    for f in files:
                        j = json.loads(f.read_text()); t = j['timings']; ch = j['choices'][0]
                        txt = ch['message']['content']
                        reqname = f'req{f.stem[4:]}.json' if kind == 'prompt' else f'req_{f.stem[4:]}.json'
                        request = json.loads((d / reqname).read_text())
                        if not isinstance(txt, str) or t['predicted_n'] <= 0: raise ValueError('empty/non-text response')
                        metric = 'prompt_per_second' if kind == 'prompt' else 'predicted_per_second'
                        if not math.isfinite(t[metric]) or t[metric] <= 0: raise ValueError(f'invalid {metric}')
                        if kind == 'prompt' and t['prompt_n'] < 35000: raise ValueError('short or prefix-cached 36K read')
                        current[f.name] = (txt, request, t['prompt_n'], t['predicted_n'], ch.get('finish_reason'))
                        values.append((t['prompt_n'] if kind == 'prompt' else t['predicted_n'], t[metric]))
                        print(f'ARM {name} {f.name}: {metric}={t[metric]:.3f} prompt_n={t["prompt_n"]} gen_n={t["predicted_n"]} md5={hashlib.md5(txt.encode()).hexdigest()}')
                    if arm == 'm' and p == 1: reference = current
                    if set(current) != set(reference): bad.append(f'{name}: cases differ from main pass 1')
                    for case in current.keys() & reference.keys():
                        if current[case] != reference[case]: bad.append(f'{name} {case}: TEXT/request/count/finish differs from main pass 1')
                    if kind == 'prompt':
                        timing = re.findall(r'strata prefill timing: (\d+) tokens, GPU timeline ([\d.]+) ms, wall ([\d.]+) ms', log)
                        if len(timing) < 4: bad.append(f'{name}: missing prompt stage timings')
                        for n, gpu, wall in timing:
                            print('PREFILL_STAGE', name, 'stage0/request' if int(n) >= 35000 else 'stage1/chunk', n, gpu, wall)
                except Exception as exc:
                    bad.append(f'{name}: {exc}')
            tokens = sum(n for n, _ in values)
            seconds = sum(n / rate for n, rate in values)
            pooled[kind, arm] = tokens / seconds if seconds else 0
        for arm in ARMS:
            value = pooled[kind, arm]
            for base in ('m', 'o'):
                b = pooled[kind, base]
                print(f'SET {kind} {arm} vs {base}: {value:.3f} tok/s delta={100*(value/b-1) if b else float("nan"):+.3f}%')
    for kind in ('agent', 'edit'):
        for arm in ARMS:
            for stage in (0, 1):
                for width in (1, 2, 3):
                    cells = stages[kind, arm, stage, width]; base = stages[kind, 'o', stage, width]
                    if cells:
                        med = statistics.median(cells)
                        delta = 1000 * (med - statistics.median(base)) if base else float('nan')
                        print(f'STAGE {kind} {arm} card{stage} T{width}: median-of-run-medians={med:.4f} ms n={len(cells)} delta_vs_off={delta:+.3f} us')
                    else: print(f'STAGE {kind} {arm} card{stage} T{width}: no samples (not zero)')
    # Bigger chunks change GEMM geometry. Their continuations are gated too, not asserted exact by construction.
    for chunk in (6144, 8192):
        for p in (1, 2):
            d = ab / f'tc_capacity_{chunk}_{p}'
            try:
                log = (d / 'engine.log').read_text(errors='replace')
                layouts = re.findall(r'strata prefill:.*', log)
                actual = [int(x) for x in re.findall(r'strata prefill: chunk (\d+) tokens:', log)]
                print('CAPACITY', chunk, p, 'layout-lines:', *layouts, sep='\n  ')
                for r in (1, 2):
                    j = json.loads((d / f'long{r}.json').read_text()); t = j['timings']
                    if t['prompt_n'] < 35000: raise ValueError('cached prompt')
                    ref = json.loads((ab / 'tc_m_prompt_1' / f'long{r}.json').read_text())
                    same = j['choices'][0]['message']['content'] == ref['choices'][0]['message']['content']
                    print(f'CAPACITY_RESULT asked={chunk} pass={p} read={r} prompt_tok_s={t["prompt_per_second"]:.2f} text_same={same}')
                    if not same: bad.append(f'{d.name}: capacity probe text differs')
                # A failed fit is a capacity finding, not proof of a code failure. Never turn it into a speed win.
                stepped = bool(re.search(r'trying a \d+-token chunk|prompt buffers need.*\d+-token chunks', log))
                resident = re.findall(r'(\d+)% of the experts resident', log)
                fit = actual and min(actual) >= chunk and resident and set(resident) == {'100'} and not stepped
                print(f'CAPACITY_FIT asked={chunk} pass={p}: {"FIT WITH RESIDENT EXPERTS" if fit else "NOT A PROVEN FIT / STEPPED DOWN"}; layouts={actual} resident={resident}')
            except Exception as exc:
                print(f'CAPACITY_FIT asked={chunk} pass={p}: NOT PROVEN ({exc})')
    for item in bad: print('GATE FAIL:', item)
    print('WINDOWTWOCARD ' + ('CHECK FAILED' if bad else 'COLLECTED'))
    return bool(bad)


def selftest():
    import contextlib
    import copy
    import io
    import tempfile
    root = Path(__file__).resolve().parent.parent
    tp = '/home/ronald_rump/inbox/agents/claude/strata-ab/staging/trace_t1.py'
    with tempfile.TemporaryDirectory(prefix='twocard-reader-', dir=str(root / 'scratch')) as td:
        td = Path(td); ab = td / 'ab'; ab.mkdir()
        p = td / 'trace'
        p.write_text('# request p0=0\n0 F1 1\n0.013 CL 1\n# request p0=10\n1 F1 2\n1.010 V 2\n1.025 CL 2\n2 F1 3\n2.015 CL 3\n')
        n, med, p95 = latency(p)
        assert n == 2 and abs(med-20) < 1e-7 and abs(p95-15) < 1e-7
        frozen = {'exe': '/synthetic/main', 'args': ['--prefill', '4096'], 'layer_split': '25', 'env': {'STRATA_HOST_IMMUNE': '1'}}
        cfg_path = td / 'cfg.json'; cfg_path.write_text(json.dumps(frozen))
        trace = ['# request p0=10']
        for seq in range(18):
            at = seq * 25; width = seq % 3 + 1
            trace += [f'{at} L0 {seq} {width} 0', f'{at+8} F0 {seq} 1 0', f'{at+8} L1 {seq} {width} 0',
                      f'{at+16} F1 {seq} {width} 0', f'{at+16.002} V {seq} 0 0', f'{at+16.015} CL {seq} 2 0']
        for arm in ARMS:
            for kind, count in (('agent', 6), ('edit', 24), ('prompt', 2)):
                for pas in (1, 2):
                    d = ab / f'tc_{arm}_{kind}_{pas}'; d.mkdir()
                    cfg = copy.deepcopy(frozen); cfg['env'].update(WANT[arm]); cfg['env']['STRATA_TWOCARD_AUDIT'] = '1'
                    if arm != 'm': cfg['exe'] = str(root / 'build-hip/strata')
                    (d / 'cfg.json').write_text(json.dumps(cfg))
                    log = 'CUDA0: 100% of the experts resident\nzero-doorbell graph\n'
                    if arm != 'm': log += 'twocard graph: capture owner=0x1 kind=verify shape=1 variant=0\n'
                    if arm in ('c', 'a'): log += 'twocard prompt: stage=1 chunk=2048 cap=2048\n'
                    if arm in ('s', 'a'): log += f'twocard copy: flag={FLAGS[0]} floats=10240 kernel=1\n'
                    if arm in ('k', 'a'): log += f'twocard copy: flag={FLAGS[2]} floats=655360 kernel=1\n'
                    if arm in ('h', 'a'): log += 'strata prefill: chunk 4096 tokens: STRATA_PF_HC_REGION on\n'
                    log += 'strata prefill timing: 4096 tokens, GPU timeline 1200 ms, wall 1201 ms\n' * 4
                    (d / 'engine.log').write_text(log); (d / 'pipeline.trace').write_text('\n'.join(trace)+'\n')
                    for c in range(1, count+1):
                        f = d / (f'long{c}.json' if kind == 'prompt' else f'out_case{c}.json')
                        j = {'choices': [{'message': {'content': f'case{c}'}, 'finish_reason': 'length'}],
                             'timings': {'predicted_n': 8, 'prompt_n': 36000, 'predicted_per_second': 150., 'prompt_per_second': 2500.}}
                        f.write_text(json.dumps(j))
                        req = d / (f'req{c}.json' if kind == 'prompt' else f'req_case{c}.json'); req.write_text(json.dumps({'case': c}))
        def run(want_bad, needle=''):
            output = io.StringIO()
            with contextlib.redirect_stdout(output): rc = read(ab, tp, 0, cfg_path)
            assert rc == want_bad and needle in output.getvalue(), output.getvalue()[-5000:]
        def mutate(relative, fn, needle):
            f = ab / relative; old = f.read_text(); f.write_text(fn(old)); run(True, needle); f.write_text(old)
        run(False)
        mutate('tc_s_agent_2/out_case1.json', lambda s: s.replace('case1', 'wrong'), 'TEXT/request/count/finish differs')
        mutate('tc_m_edit_2/out_case1.json', lambda s: s.replace('case1', 'wrong'), 'TEXT/request/count/finish differs')
        mutate('tc_s_agent_1/cfg.json', lambda s: s.replace('STRATA_MTP_SOURCE_COPY_KERNEL', 'WRONG'), 'wrong flag')
        mutate('tc_o_agent_1/cfg.json', lambda s: s.replace('/build-hip/strata', '/build-hip/wrong'), 'wrong executable')
        mutate('tc_h_prompt_1/long1.json', lambda s: s.replace('36000', '10'), 'prefix-cached')
        mutate('tc_o_edit_1/engine.log', lambda s: s.replace('100%', '99%'), 'not fully resident')
        mutate('tc_o_agent_1/pipeline.trace', lambda s: '', 'empty pipeline trace')
        mutate('tc_a_edit_1/engine.log', lambda s: s.replace('kernel=1', 'kernel=0'), 'MTP source kernel copy never ran')
        run(False)
    print('twocard reader SELFTEST PASSED (clean nine-arm matrix; branch/main text, flags, binary, cached read, residency, trace, no-op gates; warm-up exclusion)')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']: selftest()
    else: sys.exit(read(*sys.argv[1:3], int(sys.argv[3]), sys.argv[4]))
