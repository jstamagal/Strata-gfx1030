#!/usr/bin/env python3
"""Coordinator-only window: fresh mirrored prompt reads and decode/text gates."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from datetime import datetime

H = Path('/home/ronald_rump/inbox/agents/claude/strata-ab')
R = Path('/home/ronald_rump/Strata_donttouch')
W = Path('/home/ronald_rump/inbox/agents/claude/strata-q38-prport3')
AB = H / 'ab'
D = AB / 'prport3'
FLAGS = ('STRATA_PF_REG_STAGE', 'STRATA_PF_GROUP_TJ', 'STRATA_SELECT_TWO_PASS', 'STRATA_PF_COMPACT_TILES', 'STRATA_PF_TILE_TABLE')
ARMS = ('main', 'off', 'reg', 'group', 'qsa', 'compact', 'table', 'all')
TABLE = H / 'staging/prport3-gfx1030.table'
EXE = {'main': R/'build-hip/strata', **{a: W/'build-hip/strata' for a in ARMS if a != 'main'}}

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def selected(arm):
    if arm == 'all':
        return {f: '1' for f in FLAGS}
    out = {f: '0' for f in FLAGS}
    if arm in ('reg', 'group', 'qsa', 'compact', 'table'):
        out[FLAGS[('reg', 'group', 'qsa', 'compact', 'table').index(arm)]] = '1'
    return out


def make_long_prompt(prompt36):
    sys.path.insert(0, str(W/'tools'))
    import strata_tokenizer as ST
    tpath = R.parent/'Strata-data/packs/sc117-abl-iq3_s/tokenizer'
    vocab = json.loads((tpath/'vocab.json').read_text())
    tokens = [None]*len(vocab)
    for text, i in vocab.items(): tokens[i] = text
    metadata = json.loads((tpath/'tokenizer.json').read_text())
    tok = ST.Tokenizer(tokens, (tpath/'merges.txt').read_text().split('\n'),
                       json.loads((tpath/'token_type.json').read_text()),
                       metadata.get('pre') or 'qwen35', metadata.get('special_ids') or None)
    base = json.loads(prompt36.read_text())
    ids = tok.encode(base['messages'][0]['content'])
    if not ids: raise ValueError('empty prompt')
    suffix = tok.encode('\n\nWrite a detailed 600-word summary of what these documents describe.')
    body = (ids * ((120000+len(ids)-1)//len(ids)))[:120000-len(suffix)] + suffix
    base['messages'][0]['content'] = tok.decode(body)
    actual = len(tok.encode(base['messages'][0]['content']))
    if not 119990 <= actual <= 120010: raise ValueError(f'120K tokenizer round-trip changed length: {actual}')
    return base


def main():
    if (H/'staging/prport3-build.log').read_text().splitlines()[-1] != 'build exit 0':
        raise ValueError('build slot did not pass')
    subprocess.run(['sha256sum', '-c', str(H/'staging/prport3-build.sha256')], check=True)
    rev = subprocess.check_output(['git', '-C', str(W), 'rev-parse', 'HEAD'], text=True).strip()
    if (H/'staging/prport3-build.commit').read_text().strip() != rev:
        raise ValueError('branch binary predates HEAD')
    if D.exists():
        raise ValueError('stale prport3 window directory; coordinator must archive it first')
    D.mkdir(parents=True)
    cfg = D/'live-cfg.json'
    cfg.write_bytes((R/'strata-sc117-IQ3_S-qwen-abliterated.json').read_bytes())
    prompt36 = H/'long-prompt.json'
    # 120000-token body, using the server's actual pack tokenizer on CPU.
    base = make_long_prompt(prompt36)
    prompt120 = D/'prompt-120k.json'
    prompt120.write_text(json.dumps(base))
    inputs = {str(p): digest(p) for p in (EXE['main'], EXE['off'], cfg, TABLE, prompt36, prompt120)}
    (D/'inputs.json').write_text(json.dumps({'time': datetime.now().astimezone().isoformat(), 'revision': rev, 'sha256': inputs}, indent=2))
    print('No DP arm: #5002 does not retain the live residency/performance shape. No K-transpose arm: #22970 has no live K-quant prompt GEMM.', flush=True)
    env = os.environ.copy()
    for f in (*FLAGS, 'STRATA_PF_TILE_TABLE_FILE', 'STRATA_SELECT_TWO_PASS_MIN', 'STRATA_PREFILL_TIMING', 'STRATA_PF_TILE_STATS'):
        env.pop(f, None)
    records, bad = [], []
    for size, prompt, arms in (('36k', prompt36, ARMS), ('120k', prompt120, ('main','off','qsa','all'))):
        passes = {}
        for arm in (*arms, *reversed(arms)):
            p = passes.get(arm, 0)+1
            passes[arm] = p
            name = f'prport3_{size}_{arm}_{p}'
            target = AB/name
            if target.exists():
                raise ValueError(f'stale {target}')
            settings = selected(arm)
            args = [str(H/'pab2.sh'), name, f'EXE={EXE[arm]}', 'CFG.host=127.0.0.1', 'CFG.layer_split=25',
                    'ARG=--prefill 4096', 'STRATA_PREFILL_PIPE=283', 'STRATA_SPLIT_OWN=1',
                    'STRATA_PREFILL_TIMING=', 'STRATA_SELECT_TWO_PASS_MIN=', 'STRATA_PF_TILE_STATS=',
                    f'STRATA_PF_TILE_TABLE_FILE={TABLE}' if arm in ('table','all') else 'STRATA_PF_TILE_TABLE_FILE=',
                    *[f'{f}={v}' for f,v in settings.items()]]
            jobenv = {**env, 'CFG': str(cfg), 'PROMPT': str(prompt), 'MODEL': 'qwen3.8-abl-iq3_s', 'RUNS': '2', 'MAXTOK': '256', 'TMPDIR': str(W/'scratch')}
            print(f'ARM {name} {datetime.now().astimezone().isoformat()} {settings}', flush=True)
            harness = D/f'{name}.out'
            with harness.open('w') as out:
                rc = subprocess.run(args, env=jobenv, stdout=out, stderr=subprocess.STDOUT).returncode
            if rc not in (0, 143):
                bad.append(f'{name}: harness exit {rc}')
            if not target.exists():
                bad.append(f'{name}: no results directory'); continue
            gotcfg = json.loads((target/'cfg.json').read_text())
            if any(gotcfg['env'].get(f) != v for f,v in settings.items()):
                bad.append(f'{name}: arm flags differ')
            if gotcfg['exe'] != str(EXE[arm]) or gotcfg.get('layer_split') != '25':
                bad.append(f'{name}: wrong binary/split')
            engine = (target/'engine.log').read_text(errors='replace')
            read_lines = re.findall(r'strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in', engine)
            qualifying = [tuple(map(int,x)) for x in read_lines if int(x[0]) >= (35000 if size=='36k' else 118000)]
            if len(qualifying) != 2 or any(reuse != 0 or read != count for count,reuse,read in qualifying):
                bad.append(f'{name}: not two uncached complete reads: {qualifying}')
            if '100% of the experts resident' not in engine:
                bad.append(f'{name}: full expert residency was not confirmed')
            if arm in ('qsa','all') and 'two-pass dot4 screen + exact FP32 boundary refinement' not in engine:
                bad.append(f'{name}: two-pass path did not run')
            for r in (1,2):
                try:
                    response = json.loads((target/f'long{r}.json').read_text())
                    request = json.loads((target/f'req{r}.json').read_text())
                    t = response['timings']
                    text = response['choices'][0]['message']['content']
                    if not isinstance(text,str) or not text or t['predicted_n'] < 32:
                        raise ValueError('empty/short decode')
                    for key in ('prompt_per_second','predicted_per_second','prompt_ms'):
                        if not math.isfinite(t[key]) or t[key] <= 0:
                            raise ValueError(f'bad {key}')
                    lo,hi = (35000,38000) if size=='36k' else (118000,122000)
                    if not lo <= t['prompt_n'] <= hi:
                        raise ValueError(f'wrong prompt length {t["prompt_n"]}')
                    rec = dict(size=size,arm=arm,pass_=p,run=r,prompt=t['prompt_n'],prompt_tps=t['prompt_per_second'],decode_tps=t['predicted_per_second'],text_sha256=hashlib.sha256(text.encode()).hexdigest(),request=request)
                    records.append(rec)
                    print('RESULT', {k:v for k,v in rec.items() if k != 'request'}, flush=True)
                except Exception as exc:
                    bad.append(f'{name} run{r}: {exc}')
    # Separate diagnostic load: count actual CTAs after the live resident sort.
    # Never mix this host-instrumented arm into the speed measurements above.
    name = 'prport3_tiles'
    if (AB/name).exists(): raise ValueError('stale live-route diagnostic')
    settings = selected('compact')
    args = [str(H/'pab2.sh'),name,f'EXE={EXE["off"]}','CFG.host=127.0.0.1','CFG.layer_split=25',
            'ARG=--prefill 4096','STRATA_PREFILL_PIPE=283','STRATA_SPLIT_OWN=1',
            'STRATA_PF_TILE_STATS=1','STRATA_PF_TILE_TABLE_FILE=','STRATA_PREFILL_TIMING=',
            *[f'{f}={v}' for f,v in settings.items()]]
    with (D/'tile-diagnostic.out').open('w') as out:
        rc = subprocess.run(args,env={**env,'CFG':str(cfg),'PROMPT':str(prompt36),'MODEL':'qwen3.8-abl-iq3_s','RUNS':'1','MAXTOK':'1'},stdout=out,stderr=subprocess.STDOUT).returncode
    if rc not in (0,143): bad.append(f'live-route diagnostic exit {rc}')
    log = (AB/name/'engine.log').read_text(errors='replace')
    tile_rows = re.findall(r'live-route groups=(\d+) rectangular_CTA=(\d+) compact_CTA=(\d+) empty=([\d.]+)%',log)
    if not tile_rows or int(tile_rows[-1][0]) < 4096: bad.append('missing complete live native route-count sample')
    for row in tile_rows: print('LIVE_NATIVE_TILE_COUNTS groups/rectangular/compact/empty-percent',row)
    (D/'tile-waste.json').write_text(json.dumps(tile_rows,indent=2)+'\n')
    for size, _, arms in (('36k',prompt36,ARMS),('120k',prompt120,('main','off','qsa','all'))):
        base = [x for x in records if x['size']==size and x['arm']=='main']
        if len(base) != 4:
            bad.append(f'{size}: incomplete main reference'); continue
        mean = statistics.mean(x['prompt_tps'] for x in base)
        for arm in arms:
            rows = [x for x in records if x['size']==size and x['arm']==arm]
            if len(rows) != 4:
                bad.append(f'{size}/{arm}: expected 4 reads'); continue
            pp = statistics.mean(x['prompt_tps'] for x in rows)
            tg = statistics.mean(x['decode_tps'] for x in rows)
            print(f'SET {size} {arm}: prefill {pp:.2f} tok/s ({100*(pp/mean-1):+.3f}% vs main), decode after prompt {tg:.2f} tok/s')
            if arm == 'off' and abs(pp/mean-1) > .05:
                bad.append(f'{size}: flags-off prefill differs from main by >5%')
            for row in rows:
                ref = next(x for x in base if x['pass_']==1 and x['run']==row['run'])
                same = row['text_sha256']==ref['text_sha256']
                print(f'TEXT {size} {arm} pass{row["pass_"]} run{row["run"]}: {"same" if same else "DIFFERS"} vs main')
                if not same:
                    bad.append(f'{size}/{arm}: text identity failed')
                if row['request']!=ref['request'] or row['prompt']!=ref['prompt']:
                    bad.append(f'{size}/{arm}: request/count mismatch')
    for path, expected in inputs.items():
        if digest(Path(path)) != expected:
            bad.append(f'input changed during window: {path}')
    (D/'results.json').write_text(json.dumps({'records':records,'failures':bad},indent=2)+'\n')
    for problem in bad:
        print('GATE FAIL:', problem)
    print('WINDOWPRPORT3 '+('CHECK FAILED' if bad else 'COLLECTED'), flush=True)
    return bool(bad)

if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'GATE FAIL: {exc}\nWINDOWPRPORT3 CHECK FAILED', flush=True)
        sys.exit(1)
