#!/usr/bin/env python3
"""Window OWNER: live-config snapshot, mirrored fresh reads and deterministic decode."""
import hashlib, importlib.util, json, os, re, signal, socket, statistics, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
W=Path(__file__).resolve().parents[2]
R=Path('/home/ronald_rump/Strata_donttouch')
H=Path('/home/ronald_rump/inbox/agents/claude/strata-ab')
FLAGS=('STRATA_MMQ_RDNA2_TILES','STRATA_MMQ_Q8K','STRATA_PF_IQ_Q8K','STRATA_NATIVE_Q8K','STRATA_QSA_KQ8','STRATA_CKPT_RECYCLE')
# Each compile variant is built with main's options except exactly its declared option(s).
ARMS={ 'm':('main',{}), 'o':('base',{}), 'tiles':('base',{'STRATA_MMQ_RDNA2_TILES':'1'}),
       'mul24':('mul24',{}), **{a:(a,{}) for a in ('prompt','head','dense','experts','attn','mmqz')},
       'pfq8k':('base',{'STRATA_PF_IQ_Q8K':'1'}), 'mmqq8k':('base',{'STRATA_MMQ_Q8K':'1'}),
       'nativeq8k':('base',{'STRATA_NATIVE_Q8K':'1'}), 'kq8':('base',{'STRATA_QSA_KQ8':'1'}),
       'recycle':('base',{'STRATA_CKPT_RECYCLE':'1'}), 'all':('all',{f:'1' for f in FLAGS}) }
APPROX={'pfq8k','mmqq8k','nativeq8k','kq8','all'}
AGENT=Path('/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json')
EDIT=Path('/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def exe(a):
    b=ARMS[a][0]
    return R/'build-hip/strata' if b=='main' else W/f'build-owner-{b}/strata'
def call(body):
    req=Request('http://127.0.0.1:8091/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urlopen(req,timeout=3600) as r: j=json.load(r)
    if 'timings' not in j or not j.get('choices'): raise RuntimeError('invalid engine response: '+str(j)[:500])
    return j

def arm(root,live,a,kind,pa,cases):
    D=root/f'{a}_{kind}_{pa}'; D.mkdir()
    cfg=json.loads(json.dumps(live));cfg['exe']=str(exe(a));cfg['host']='127.0.0.1';cfg['log']=str(D/'engine.log')
    cfg['env'].update({f:'0' for f in FLAGS});cfg['env'].update(ARMS[a][1])
    cfg['env'].update(STRATA_PIPELINE_DEBUG='1',STRATA_PIPELINE_TRACE=str(D/'pipeline.trace'),STRATA_PREFILL_TIMING='1',STRATA_PARK_TRACE='1')
    (D/'cfg.json').write_text(json.dumps(cfg,indent=2)+'\n')
    proc=None
    try:
        with (D/'server.out').open('w') as log:
            proc=subprocess.Popen([R/'.venv/bin/python',R/'serve/server.py','--engine','strata','--config',D/'cfg.json','--port','8091'],
                                  cwd=R,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+1500
            while 'ready:' not in (D/'server.out').read_text(errors='replace'):
                if proc.poll() is not None: raise RuntimeError('server stopped at load')
                if time.monotonic()>deadline: raise RuntimeError('server startup timeout')
                time.sleep(1)
            if kind in ('agent','edit'):
                call(dict(model=cfg['model_name'],messages=[dict(role='user',content='Say hi.')],max_tokens=16,temperature=0,
                          chat_template_kwargs={'enable_thinking':False}))
            for cid,messages in cases:
                body=dict(model=cfg['model_name'],messages=messages,max_tokens=256 if kind=='read120' else 32 if kind=='read36' else 1200,
                          temperature=0,chat_template_kwargs={'enable_thinking':False})
                (D/f'req_{cid}.json').write_text(json.dumps(body))
                j=call(body);(D/f'out_{cid}.json').write_text(json.dumps(j,indent=1)+'\n')
                t=j['timings'];pn=t['prompt_n']
                if kind=='read36' and not 34000<=pn<=39000: raise RuntimeError(f'36K shape gate: {pn}')
                if kind=='read120' and not 120000<=pn<=124000: raise RuntimeError(f'120K shape gate: {pn}')
                print('RESPONSE',D.name,cid,'prompt',pn,t['prompt_per_second'],'gen',t['predicted_n'],t['predicted_per_second'],flush=True)
    finally:
        if proc is not None:
            # Only our server's own session; cover children left after a parent error.
            try: os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            try: proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                try: os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                proc.wait()
    (D/'status').write_text('0\n')

def fresh_stages(tp,path):
    # These loads have no warmup. trace_t1.summarize normally drops request 0;
    # retain BOTH fresh reads, with its same per-stage FIFO/queue-wait rule.
    durations={(s,t):[] for s in (0,1) for t in (1,2,3)}
    for events in tp.parse(path):
        pending={0:[],1:[]};finish={0:-1e18,1:-1e18}
        for ms,event,seq,a,b in events:
            if event in ('L0','L1'):pending[int(event[1])].append((ms,a,b))
            elif event in ('F0','F1'):
                s=int(event[1])
                if not pending[s]:continue
                start,T,x=pending[s].pop(0);d=ms-max(start,finish[s]);finish[s]=ms
                if T in (1,2,3) and not (s==0 and x>=10):durations[s,T].append(d)
    return {f's{s}_T{t}':statistics.median(values) if len(values)>=5 else None for (s,t),values in durations.items()}

def summarize(root,arms,failures):
    spec=importlib.util.spec_from_file_location('owner_t1',H/'staging/trace_t1.py');tp=importlib.util.module_from_spec(spec);spec.loader.exec_module(tp)
    rows={};bad=list(failures)
    expected=json.loads((root/'cases.json').read_text())
    for kind in ('read36','read120','agent','edit'):
        use=arms if kind!='read120' else [a for a in arms if a in ('m','o','kq8','all')]
        ref={f.stem[4:]:json.loads(f.read_text()) for f in (root/f'm_{kind}_1').glob('out_*.json')}
        if not ref or set(ref)!=set(expected[kind]): bad.append(f'{kind}: incomplete main reference')
        for a in use:
            for pa in (1,2):
                D=root/f'{a}_{kind}_{pa}'
                outputs={f.stem[4:]:json.loads(f.read_text()) for f in D.glob('out_*.json')}
                diffs=[];nt=sec=pn=psec=0
                if set(outputs)!=set(expected[kind]): bad.append(f'{D.name}: missing/extra responses')
                for c,j in outputs.items():
                    t=j['timings'];nt+=t['predicted_n'];sec+=t['predicted_n']/max(t['predicted_per_second'],1e-20)
                    pn+=t['prompt_n'];psec+=t['prompt_ms']/1000
                    if c in ref and j['choices'][0]['message']['content']!=ref[c]['choices'][0]['message']['content']: diffs.append(c)
                if diffs and a not in APPROX: bad.append(f'{D.name}: exact text identity FAILED ({diffs})')
                log=(D/'engine.log').read_text(errors='replace') if (D/'engine.log').exists() else ''
                res=re.findall(r'(\d+)% of the experts resident',log)
                if not res or any(r!='100' for r in res): bad.append(f'{D.name}: not proven fully resident')
                if kind in ('agent','edit') and log.count('zero-doorbell graph')<4: bad.append(f'{D.name}: zero-doorbell gate')
                if a in ('kq8','all') and 'STRATA_QSA_KQ8=1 device=' not in log: bad.append(f'{D.name}: int8 QK never engaged')
                try: stages=fresh_stages(tp,D/'pipeline.trace') if kind.startswith('read') else tp.summarize(D/'pipeline.trace')
                except Exception as e: stages={};bad.append(f'{D.name}: missing/invalid trace: {e}')
                stage={f's{s}_T{t}':stages.get(f's{s}_T{t}') for s in (0,1) for t in (1,2,3)}
                # Missing T=2/3 is reported as not observed, never filled with zero.
                row=dict(arm=a,kind=kind,pass_=pa,text_differences=diffs,approximate=a in APPROX,
                         tokens=nt,seconds=sec,tps=nt/sec if sec else 0,prompt_tokens=pn,prompt_seconds=psec,
                         prompt_tps=pn/psec if psec else 0,stage_medians_ms=stage)
                rows[D.name]=row
                print('RESULT',D.name,json.dumps(row,sort_keys=True),flush=True)
        for a in use:
            r=[rows.get(f'{a}_{kind}_{pa}',{}) for pa in (1,2)]
            print('MEDIANS',kind,a,'decode_tps',statistics.median(x.get('tps',0) for x in r),
                  'prompt_tps',statistics.median(x.get('prompt_tps',0) for x in r),
                  'stage_ms',{key:statistics.median(vals) if vals else None for key in [f's{s}_T{t}' for s in (0,1) for t in (1,2,3)]
                              for vals in [[x.get('stage_medians_ms',{}).get(key) for x in r if x.get('stage_medians_ms',{}).get(key) is not None]]},flush=True)
    (root/'results.json').write_text(json.dumps(dict(rows=rows,failures=bad),indent=2)+'\n')
    for b in bad: print('GATE FAIL:',b,flush=True)
    print('WINDOWOWNER '+('CHECK FAILED' if bad else 'COLLECTED'),flush=True)
    return 1 if bad else 0

def main():
    subprocess.run(['sha256sum','-c','--quiet',H/'staging/owner-build.sha256'],check=True)
    if (H/'staging/owner-build.log').read_text().splitlines()[-1]!='build exit 0': raise RuntimeError('owner build/parity incomplete')
    head=subprocess.check_output(['git','-C',str(W),'rev-parse','HEAD'],text=True).strip()
    if (H/'staging/owner-build.commit').read_text().strip()!=head: raise RuntimeError('owner binaries predate branch head')
    drift=subprocess.check_output(['git','-C',str(W),'log','--oneline','HEAD..'+subprocess.check_output(['git','-C',str(R),'rev-parse','main'],text=True).strip(),
                                   '--','src','include','cmake','CMakeLists.txt','serve','third_party'],text=True)
    if drift: raise RuntimeError('main engine drift: '+drift)
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',8091))==0: raise RuntimeError('8091 in use before window')
    arms=os.environ.get('OWNER_ARMS',' '.join(ARMS)).split()
    if not {'m','o'}.issubset(arms) or set(arms)-ARMS.keys() or len(set(arms))!=len(arms): raise RuntimeError('invalid arms; m and o are mandatory')
    root=H/'ab/owner';root.mkdir(exist_ok=False)
    live=json.loads((R/'strata-sc117-IQ3_S-qwen-abliterated.json').read_text())
    if live!=json.loads((H/'staging/owner-build-live.json').read_text()): raise RuntimeError('live config changed since slot validation')
    (root/'live.json').write_text(json.dumps(live,indent=2)+'\n')
    for f in FLAGS:
        if str(live['env'].get(f,'0')) not in ('0',''): raise RuntimeError('live config already overrides '+f)
    a=live['args'];assert '--resident-experts' in a and a[a.index('--kv')+1]=='int8' and a[a.index('--prefill')+1]=='4096'
    # Build a long-context read using the live tokenizer on the CPU. No weights or alternate packs.
    prompt=json.loads((H/'long-prompt.json').read_text())
    (root/'read36-source.json').write_text(json.dumps(prompt))
    helper='''import importlib.util,json,sys\nfrom pathlib import Path\nspec=importlib.util.spec_from_file_location("owner_tok",sys.argv[4]);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)\nb=Path(sys.argv[2]);v=json.loads((b/"vocab.json").read_text());tokens=[None]*len(v)\nfor token,i in v.items(): tokens[i]=token\ncfg=json.loads((b/"tokenizer.json").read_text());t=mod.Tokenizer(tokens,(b/"merges.txt").read_text().split("\\n"),json.loads((b/"token_type.json").read_text()),cfg.get("pre") or "qwen35",cfg.get("special_ids") or None)\np=json.load(open(sys.argv[1]));s=p["messages"][0]["content"];ids=t.encode(s)\nids=(ids*((122000+len(ids)-1)//len(ids)))[:122000]\np["messages"][0]["content"]=t.decode(ids)\nprint("120K constructed content tokens",len(t.encode(p["messages"][0]["content"])))\njson.dump(p,open(sys.argv[3],"w"))\n'''
    subprocess.run([R/'.venv/bin/python','-I','-c',helper,root/'read36-source.json',live['tokenizer'],root/'read120-source.json',R/'tools/strata_tokenizer.py'],check=True)
    longp=json.loads((root/'read120-source.json').read_text())
    def fresh(p):
        out=[]
        for r in (1,2):
            ms=json.loads(json.dumps(p['messages']));ms[0]['content']=f'Run {r}. '+ms[0]['content'];out.append((f'run{r}',ms))
        return out
    cases={'agent':[(c['id'],c['messages']) for c in json.loads(AGENT.read_text())['cases']],
           'edit':[(c['id'],c['messages']) for c in json.loads(EDIT.read_text())['cases']],
           'read36':fresh(prompt),'read120':fresh(longp)}
    (root/'cases.json').write_text(json.dumps({k:[c for c,_ in v] for k,v in cases.items()},indent=2)+'\n')
    # Hash main options too: a main rebuild in the middle invalidates the experiment.
    inputs=[exe(a) for a in arms]+[R/'build-hip/CMakeCache.txt',AGENT,EDIT,root/'live.json',root/'cases.json',root/'read36-source.json',root/'read120-source.json']
    hashes={str(f):sha(f) for f in inputs};(root/'inputs.json').write_text(json.dumps(hashes,indent=2)+'\n')
    fail=[]
    for pa in (1,2):
        order=arms if pa==1 else list(reversed(arms))
        kinds=('read36','agent','edit','read120') if pa==1 else ('read120','edit','agent','read36')
        for kind in kinds:
            for arm_ in order:
                if kind=='read120' and arm_ not in ('m','o','kq8','all'): continue
                print('ARM',arm_,kind,pa,time.strftime('%Y-%m-%dT%H:%M:%S%z'),flush=True)
                try: arm(root,live,arm_,kind,pa,cases[kind])
                except Exception as e:
                    fail.append(f'{arm_}_{kind}_{pa}: {e}');print('HARNESS_FAIL',fail[-1],flush=True)
                    # Do not continue after an engine/GPU failure and contaminate the next arm.
                    return summarize(root,arms,fail)
    for f,digest in hashes.items():
        if sha(f)!=digest: fail.append('input changed: '+f)
    return summarize(root,arms,fail)
if __name__=='__main__': sys.exit(main())
