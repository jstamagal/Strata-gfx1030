#!/usr/bin/env python3
"""Owner build variants and GPU validation. GPU calls require the coordinator's owner slot."""
import argparse, array, hashlib, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path
W = Path(__file__).resolve().parents[2]
R = Path('/home/ronald_rump/Strata_donttouch')
H = Path('/home/ronald_rump/inbox/agents/claude/strata-ab')
AREAS = ('PROMPT','HEAD','DENSE','EXPERTS','ATTN')
VARIANTS = {'base': {}, 'mul24': {'STRATA_OWNER_MUL24':'ON'},
            **{a.lower(): {f'STRATA_RDNA2_DOT_Z_{a}':'ON','STRATA_RDNA2_DOT_Z_MODE':'2'} for a in AREAS},
            'mmqz': {'STRATA_MMQ_RDNA2_DOT_Z':'ON','STRATA_RDNA2_DOT_Z_MODE':'2'},
            'all': {'STRATA_OWNER_MUL24':'ON','STRATA_MMQ_RDNA2_DOT_Z':'ON','STRATA_RDNA2_DOT_Z_MODE':'2',
                    **{f'STRATA_RDNA2_DOT_Z_{a}':'ON' for a in AREAS}}}

def command(args, **kw):
    print('+', ' '.join(map(str,args)), flush=True)
    return subprocess.run(list(map(str,args)), check=True, **kw)

def options(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.fullmatch(r'([^:#]+):([^=]+)=(.*)',line)
        if not m or m[2] in ('INTERNAL','STATIC'): continue
        k,t,v=m.groups()
        if k.startswith('STRATA_') or k in ('CMAKE_BUILD_TYPE','CMAKE_C_COMPILER','CMAKE_CXX_COMPILER','CMAKE_HIP_COMPILER',
                'CMAKE_HIP_ARCHITECTURES','CMAKE_HIP_COMPILER_ROCM_ROOT','CMAKE_PREFIX_PATH','GPU_TARGETS') or re.fullmatch(r'CMAKE_(C|CXX|HIP)_FLAGS(_.*)?', k):
            out[k]=(t,v)
    return out

def drift():
    # Includes helper/overlay drift, not only engine .cu files.
    sha=subprocess.check_output(['git','-C',str(R),'rev-parse','main'],text=True).strip()
    diff=subprocess.check_output(['git','-C',str(W),'log','--oneline',f'HEAD..{sha}','--','src','include','cmake','CMakeLists.txt','serve','third_party'],text=True).strip()
    if diff: raise RuntimeError('main engine drift; merge before building/running: '+diff)

def vendor():
    src=R/'third_party/llama.cpp'
    dst=W/'scratch/owner-llama'
    # Frozen source and patch provenance; never mutate or build inside main's tree.
    patches=[W/'third_party/llama.cpp-patches'/f for f in
             ('0004-owner-rdna2-kquant-wide-j.patch','0005-owner-rdna2-dot-zero-heads.patch','0006-owner-rdna2-q8k-activations.patch')]
    files=sorted((src/'ggml').rglob('*'))
    h=hashlib.sha256()
    for f in files:
        if f.is_file(): h.update(str(f.relative_to(src)).encode());h.update(f.read_bytes())
    for f in patches: h.update(f.read_bytes())
    digest=h.hexdigest(); stamp=W/'scratch/owner-vendor.sha256'
    if dst.exists():
        if not stamp.is_file() or stamp.read_text().strip()!=digest:
            raise RuntimeError('vendor input drift: move the private snapshot aside and rebuild')
    else:
        shutil.copytree(src,dst)
        for patch in patches:
            # A source that already has an owner patch is not patched twice.
            with patch.open() as f:
                dry=subprocess.run(['patch','--batch','--forward','--dry-run','-p1','-d',str(dst)],stdin=f,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if dry.returncode==0:
                with patch.open() as f: command(['patch','--batch','--forward','-p1','-d',dst],stdin=f)
            else:
                with patch.open() as f: command(['patch','--batch','--reverse','--dry-run','-p1','-d',dst],stdin=f)
        stamp.write_text(digest+'\n')
    for file,marker in (('common.cuh','ggml_cuda_dp4a_z'),('mmq.cuh','mmq_use_q8_K_activations'),
                        ('quantize.cu','strata_quantize_mmq_iq_q8k_cuda'),('mmq-config-rdna2.cuh','STRATA_MMQ_RDNA2_TILES_OFF')):
        if marker not in (dst/'ggml/src/ggml-cuda'/file).read_text(): raise RuntimeError('vendor gate missing '+marker)
    return dst

def configure(v):
    drift(); b=W/f'build-owner-{v}'
    main=options(R/'build-hip/CMakeCache.txt')
    main.setdefault('STRATA_OWNER_MUL24',('BOOL','OFF'))
    expected=dict(main)
    expected['STRATA_GGML_DIR']=('PATH',str(vendor()))
    for k,val in VARIANTS[v].items(): expected[k]=('STRING' if k.endswith('_MODE') else 'BOOL',val)
    args=[f'-D{k}:{t}={val}' for k,(t,val) in expected.items()]
    command(['nice','-n','19','ionice','-c3','cmake','-S',W,'-B',b,'-G','Ninja',*args])
    actual=options(b/'CMakeCache.txt')
    diffs=[f'{k}: expected {expected.get(k)}, actual {actual.get(k)}' for k in expected.keys()|actual.keys()
           if expected.get(k)!=actual.get(k)]
    if diffs: raise RuntimeError('cache drift gate: '+'; '.join(diffs))
    print('CACHE_GATE PASS',v,flush=True)
    return b

def build(v):
    b=configure(v)
    command(['nice','-n','19','ionice','-c3','cmake','--build',b,'-j4','--target','strata','hip_owner_attention','hip_owner_prompt_attention',
             'owner_checkpoint_test','owner_expert_fixture_test','hip_prefill_expert_bench','hip_prefill_kquant_parity','hip_decode_expert_lab',
             'hip_head_lab','hip_head_parity','hip_mmvq_row_parity','hip_owner_select_bench','hip_owner_topk_parity'])

def slot():
    if not (H/'buildslot.open').is_file() or 'owner' not in (H/'buildslot.expect').read_text().split():
        raise RuntimeError('GPU work refused outside owner build slot')

def archive_test_output(out, trash):
    if not out.exists(): return None
    trash.mkdir(parents=True, exist_ok=True)
    archive=trash/f'owner-tests-{time.time_ns()}'
    shutil.move(str(out), str(archive))
    print('ARCHIVE owner test output',out,'->',archive,flush=True)
    return archive

def tests():
    slot()
    out=W/'scratch/owner-tests'
    archive_test_output(out, Path('/home/ronald_rump/inbox/agents/claude/trash/2026-11-05'))
    out.mkdir(exist_ok=False)
    live=json.loads((R/'strata-sc117-IQ3_S-qwen-abliterated.json').read_text())
    env=os.environ|{k:str(v) for k,v in live['env'].items()}|{'HIP_VISIBLE_DEVICES':'0','STRATA_QSA_KQ8':'0',
        'STRATA_PF_IQ_Q8K':'0','STRATA_MMQ_Q8K':'0','STRATA_NATIVE_Q8K':'0','STRATA_CKPT_RECYCLE':'0','STRATA_MMQ_RDNA2_TILES':'0'}
    statuses=[]
    def run(label,cmd,extra=None):
        slot()
        with (out/(label+'.out')).open('w') as f:
            p=subprocess.run(list(map(str,cmd)),env=env|(extra or {}),stdout=f,stderr=subprocess.STDOUT,timeout=1800)
        print('TEST_STATUS',label,p.returncode,flush=True)
        statuses.append((label,p.returncode))
        if p.returncode: raise RuntimeError(f'{label} exit {p.returncode}: {out/(label+".out")}')
        return (out/(label+'.out')).read_text()
    base=W/'build-owner-base'
    run('expert-fixture-cpu',[base/'owner_expert_fixture_test'])
    for v in VARIANTS:
        b=W/f'build-owner-{v}'
        # Compare every prompt output byte against baseline on the live IQ paths
        # and on K MMQ (raw saturation edge cases included in kquant parity).
        for t in (18,21,22,23,20,42,12,13,14,8,11):
            cmd=[b/'hip_prefill_expert_bench','--type',t,'--rows','80',
                 '--write-reference' if v=='base' else '--check-reference',out/f'pf-{t}']
            txt=run(f'{v}-pf-{t}',cmd)
            refs=list(out.glob(f'pf-{t}.*.bin'))
            if not refs:
                if 'no kernel for it on this card' in txt:
                    print('SKIP',v,'prompt type',t,'(no native prompt kernel for this type on gfx1030)',flush=True); continue
                raise RuntimeError(f'{v}: prompt type {t} never ran')
            if v!='base':
                counts=re.findall(r'MMQ parity \d+ outputs: (\d+) different bits',txt)
                if len(counts)!=len(refs) or any(int(n) for n in counts):
                    raise RuntimeError(f'{v}: prompt type {t} not bitwise identical ({counts}, expected {len(refs)} cases)')
                print('BITWISE PASS',v,'prompt type',t,len(counts),'full output buffers',flush=True)
        txt=run(f'{v}-kquant',[b/'hip_prefill_kquant_parity','3'])
        hashes=re.findall(r'hash\s+([0-9a-f]{16})',txt)
        if not hashes: raise RuntimeError('kquant output hashes absent')
        if v=='base': reference=hashes
        elif hashes!=reference: raise RuntimeError(f'{v}: K-quant output hashes differ')
        # The decode lab covers IQ2_S/IQ3_S/Q2_0/IQ4_NL plus K formats.
        txt=run(f'{v}-experts',[b/'hip_decode_expert_lab','--hash'],{'STRATA_LAB_DUMP':str(out/f'{v}-expert')})
        if re.search(r'\([1-9]\d* non-finite\)',txt): raise RuntimeError(f'{v}: non-finite expert output')
        hashes=re.findall(r'out ([0-9a-f]{16}) hq ([0-9a-f]{16})',txt)
        if not hashes: raise RuntimeError(f'{v}: decode experts never ran')
        if v=='base': expert_ref=hashes
        elif hashes!=expert_ref: raise RuntimeError(f'{v}: decode expert output hashes differ')
        run(f'{v}-head',[b/'hip_head_parity'],{'STRATA_OWNER_HEAD_DUMP':str(out/f'{v}-head')})
        if v!='base':
            for family in ('expert','head'):
                refs=list(out.glob(f'base-{family}.*.bin'))
                if not refs: raise RuntimeError('no raw byte reference: '+family)
                for f in refs:
                    candidate=out/(v+f.name[4:])
                    if f.read_bytes()!=candidate.read_bytes(): raise RuntimeError(f'bitwise FAIL {f.name} vs {candidate.name}')
                print('BITWISE PASS',v,family,len(refs),'full output buffers',flush=True)
        run(f'{v}-dense',[b/'hip_mmvq_row_parity'])
        run(f'{v}-head-bench',[b/'hip_head_lab'])
        run(f'{v}-dense-bench',[b/'hip_mmvq_row_parity','--bench','123','60','Q6_K'])
        for T in (1,2,3):
            for pair in ('22/20','21/20','18/20','22/42','21/42','18/42','23/20'):
                run(f'{v}-decode-bench-{pair.replace("/","-")}-T{T}',[b/'hip_decode_expert_lab','--pair',pair,'--T',T])
    for ctx in (36864,122880):
        pa_ref=[]
        for v in ('base','attn','all'):
            prefix=out/f'pa-{ctx}-{v}'
            run(f'pa-{ctx}-{v}',[W/f'build-owner-{v}'/'hip_owner_prompt_attention',ctx,4096,5],{'STRATA_OWNER_PA_DUMP':str(prefix)})
            files=list(out.glob(f'pa-{ctx}-{v}.*.bin'))
            if not files: raise RuntimeError('prompt attention did not produce outputs')
            if v=='base': pa_ref=files
            else:
                for f in pa_ref:
                    candidate=out/f.name.replace(f'pa-{ctx}-base.',f'pa-{ctx}-{v}.',1)
                    if f.read_bytes()!=candidate.read_bytes(): raise RuntimeError('prompt attention bitwise FAIL: '+str(candidate))
                print('BITWISE PASS',v,'prompt attention',ctx,len(pa_ref),'full output buffers',flush=True)
    # The wide-J compile option alone does not engage the runtime picker.
    # Isolate each wide tile band and reject even a one-bit output change.
    for rows in (80,96,112,128):
        for t in (12,13,14):
            prefix=out/f'wide-r{rows}-t{t}'
            run(f'wide-off-r{rows}-t{t}',[base/'hip_prefill_expert_bench','--type',t,'--rows',rows,'--write-reference',prefix])
            txt=run(f'wide-on-r{rows}-t{t}',[base/'hip_prefill_expert_bench','--type',t,'--rows',rows,'--check-reference',prefix],{'STRATA_MMQ_RDNA2_TILES':'1'})
            counts=re.findall(r'MMQ parity \d+ outputs: (\d+) different bits',txt)
            if not counts or any(int(n) for n in counts): raise RuntimeError('wide-J bitwise parity failed')
    for card in ('0','1'):
        for v in ('base','all'):
            b=W/f'build-owner-{v}'
            run(f'card{card}-{v}-attention',[b/'hip_owner_attention'],{'STRATA_QSA_KQ8':'1','STRATA_ATTN_MERGE_V2':'1','HIP_VISIBLE_DEVICES':card})
            if card=='1':
                run(f'card{card}-{v}-head-bench',[b/'hip_head_lab'],{'HIP_VISIBLE_DEVICES':card})
    # #28671: QSA already uses exact stable radix. Compare the streaming 256-thread
    # radix reference and cached-register live selector at the REAL /4 block counts.
    for ctx in (36864,122880):
        for T in (1,2,3,256):
            for count in (0,1):
                run(f'radix-parity-{ctx}-T{T}-count{count}',[base/'hip_owner_topk_parity',ctx,T,20,524288,count])
            run(f'radix-{ctx}-T{T}',[base/'hip_owner_select_bench',ctx,T,20,524288])
            if T<=3:
                run(f'radix-decode-{ctx}-T{T}',[base/'hip_owner_select_bench',ctx,T,20,524288],{'QSA_BENCH_TOPK_DECODE':'1'})
    for flag in ('0','1'):
        run('checkpoint-'+flag,[base/'owner_checkpoint_test'],{'STRATA_CKPT_RECYCLE':flag})
    # Approximate activation experiments get their own numerical reference, not
    # the exact-output gate above. The expert bench checks FP64 dequantized W*x.
    for name,extra in (('pfq8k',{'STRATA_PF_IQ_Q8K':'1'}),('mmqq8k',{'STRATA_MMQ_Q8K':'1'})):
        for t in ((18,21,22) if name=='pfq8k' else (12,13,14)):
            run(f'{name}-{t}',[base/'hip_prefill_expert_bench','--type',t,'--rows','80'],extra)
    all_flags={'STRATA_MMQ_RDNA2_TILES':'1','STRATA_MMQ_Q8K':'1','STRATA_PF_IQ_Q8K':'1','STRATA_NATIVE_Q8K':'1'}
    for t in (18,21,22,12,13,14):
        run(f'all-approx-pf-{t}',[W/'build-owner-all/hip_prefill_expert_bench','--type',t,'--rows','80'],all_flags)
    # Native Q8K is a separate decode experiment. Quantify its actual numerical
    # change, not just hashes; no exact-against-Q8_1 claim.
    run('nativeq8k',[base/'hip_decode_expert_lab','--hash'],{'STRATA_NATIVE_Q8K':'1','STRATA_LAB_DUMP':str(out/'q8k-expert')})
    for pair in ('12-7','12-8','13-8'):
        for T in (1,2,3):
            for f in out.glob(f'base-expert.{pair}.T{T}.*.bin'):
                a=array.array('f');a.frombytes(f.read_bytes())
                b=array.array('f');b.frombytes((out/f.name.replace('base-expert.','q8k-expert.',1)).read_bytes())
                if len(a)!=len(b) or any(not math.isfinite(x) for x in b): raise RuntimeError('native Q8K invalid output')
                err=sum((float(x)-y)**2 for x,y in zip(a,b));ref=sum(float(x)*x for x in a)
                rel=math.sqrt(err/max(ref,1e-30))
                print('NUMERICAL native Q8K',f.name,'relative_L2',rel,flush=True)
                if rel>0.03: raise RuntimeError('native Q8K exceeds 3% L2 budget')
    (out/'status.json').write_text(json.dumps(statuses,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('configure','build','tests'));p.add_argument('variants',nargs='*')
    a=p.parse_args()
    if a.action=='tests': tests()
    else:
        for v in a.variants or list(VARIANTS): (configure if a.action=='configure' else build)(v)
if __name__=='__main__': main()
