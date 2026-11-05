#!/bin/bash
# Window SVMFIX. UNRUN; coordinator executes only in an exclusive GPU slot.
# Estimated 60-90 minutes: 16 fresh-server loads (agent + edit24), including
# startup, two mirrored main/fix passes both with and without host pressure.
# Each load has a 20-minute hard timeout; worst-case timeout total >5 hours.
# Desired verdict, NOT an established result: main faults or stalls under
# pressure, fix never faults, text is byte-identical, speed is unchanged (2%).
# If main does not reproduce, or reclaim/swap was not exercised: INCONCLUSIVE.
# Host pressure is bounded, oom_score_adj=1000 (hog dies first), with an 8 GiB
# swap reserve and 3 GiB MemAvailable safety floor. It can still slow the box.
# No global VM tuning, cache drops, compaction requests or GPU competitor jobs.
set -uo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
W=/home/ronald_rump/inbox/agents/claude/strata-q38-svmfix
E=$R/build-hip/strata
T=$W/build-hip/strata
BASE=c00328fce
AGENT=/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json
EDIT=/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json
export TMPDIR=$W/scratch
DRIVER=$W/scratch/windowsvmfix-driver.py
SELF=$(realpath -- "$0")
HP=0; OBS=0
stop_owned() {
    if [ "$OBS" -gt 0 ]; then kill -TERM "$OBS" 2>/dev/null || :; wait "$OBS" 2>/dev/null || :; OBS=0; fi
    # HP is our setsid group, never a name match and never an unrelated server.
    if [ "$HP" -gt 0 ]; then kill -TERM -- "-$HP" 2>/dev/null || :; wait "$HP" 2>/dev/null || :; HP=0; fi
}
trap stop_owned EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
fail() { echo "SVMFIX GATE FAIL: $*"; exit 1; }

write_driver() {
cat > "$DRIVER" <<'PY'
import glob, hashlib, json, math, mmap, os, pathlib, re, signal, statistics, subprocess, sys, time
mode, *args = sys.argv[1:]
G = 1 << 30

def mem():
    return {k.rstrip(':'): int(v.split()[0])*1024 for k,v in
            (s.split(None,1) for s in pathlib.Path('/proc/meminfo').read_text().splitlines())}
def vm():
    d = dict(s.split() for s in pathlib.Path('/proc/vmstat').read_text().splitlines())
    return {k:int(v) for k,v in d.items() if k.startswith(('pswp','pgscan','pgsteal','allocstall'))}
def emit(d):
    print(json.dumps(d, sort_keys=True), flush=True)

if mode == 'gate':
    cfg, agent, edit = map(pathlib.Path,args)
    c = json.loads(cfg.read_text())
    assert str(c['env'].get('STRATA_HOST_IMMUNE')) == '1'
    # Do not mask whether the binary's own bootstrap enforces the new policy.
    for k in ('HSA_USE_SVM','HSA_USERPTR_FOR_PAGED_MEM','HSA_SVM_FOR_PAGED_MEM','GPU_PINNED_MIN_XFER_SIZE'):
        assert k not in c['env'], f'live config already overrides {k}; revise window explicitly'
    assert len(json.loads(agent.read_text())['cases']) > 0
    assert len(json.loads(edit.read_text())['cases']) == 24
    m = mem()
    assert m['MemAvailable'] >= 12*G, 'less than 12 GiB available before load'
    assert m['SwapFree'] >= 16*G, 'less than 16 GiB swap headroom'
    emit({'window_start_mem':m, 'window_start_vm':vm()})

elif mode == 'observe':
    directory, group, pressure, ceiling = args
    d = pathlib.Path(directory); group=int(group); pressure=int(pressure); ceiling=int(ceiling)
    stop=False
    def finish(*_):
        global stop
        stop=True
    signal.signal(signal.SIGTERM,finish); signal.signal(signal.SIGINT,finish)
    try: pathlib.Path('/proc/self/oom_score_adj').write_text('1000\n')
    except OSError: pass
    chunks=[]; chunk=64<<20; blocks=bytes([0x5a])*(1<<20); allocated=0; target=0; cursor=0
    ready=False; first=None; last_sample=0; begin=time.monotonic(); all_pids=set()
    def pids():
        out=[]
        for name in os.listdir('/proc'):
            if not name.isdecimal(): continue
            try:
                s=pathlib.Path('/proc',name,'stat').read_text(); end=s.rindex(')')
                fields=s[end+2:].split()
                # serve/lifeline gives the engine its own process group. CWD
                # plus comm identifies this arm, even across server restarts.
                if s[s.index('(')+1:end]=='strata' and os.readlink(f'/proc/{name}/cwd')==directory:
                    out.append(int(name))
            except (OSError, ValueError, IndexError): pass
        return out
    def pageout(n=4):
        global cursor
        if not chunks: return
        for _ in range(min(n,len(chunks))):
            chunks[cursor % len(chunks)].madvise(mmap.MADV_PAGEOUT)
            cursor+=1
    try:
        while not stop and time.monotonic()-begin < 1250:
            now=time.monotonic(); m=mem(); ids=pids(); all_pids.update(ids)
            sf=d/'server.out'
            if not ready and sf.exists() and re.search(r'^ready:',sf.read_text(errors='replace'),re.M):
                ready=True; first=m; reserve=6*G
                if pressure:
                    assert hasattr(mmap,'MADV_PAGEOUT'), 'MADV_PAGEOUT required for bounded swap churn'
                    # Size from post-load MemAvailable, bounded also by window-start
                    # headroom and 65% of physical RAM. Up to 4 GiB is deliberately
                    # swapped; pages belong to this hog, never an arbitrary process.
                    spill=min(4*G,max(0,m['SwapFree']-16*G)//4)
                    target=max(0,min(m['MemAvailable']+spill, ceiling, int(m['MemTotal']*.65)))
                    target=target//chunk*chunk
                    assert target>=4*G and m['SwapFree']>=16*G, 'insufficient safe pressure budget'
                emit({'event':'ready','pressure':pressure,'start':m,'target_bytes':target,
                      'soft_available_floor':6*G,'hard_available_floor':3*G,'swap_reserve':8*G,'pids':ids})
            if pressure and ready:
                # Stop allocation/touching before the safety floor, page out our
                # own anonymous pages, and relinquish chunks if headroom stays low.
                if m['MemAvailable']<3*G or m['SwapFree']<8*G:
                    if chunks:
                        chunks.pop().close(); allocated-=chunk
                    emit({'event':'safety_release','allocated':allocated,'mem':m})
                    time.sleep(.2); continue
                if allocated<target:
                    if m['MemAvailable']<6*G: pageout(8)
                    else:
                        b=mmap.mmap(-1,chunk,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS)
                        b.madvise(mmap.MADV_NOHUGEPAGE)
                        for at in range(0,chunk,len(blocks)):
                            if stop: break
                            b[at:at+len(blocks)]=blocks
                        chunks.append(b); allocated+=chunk
                elif chunks:
                    # Swap churn is explicit and measurable even if reclaim chose
                    # file cache first. Refault at most one chunk per iteration.
                    pageout(2)
                    b=chunks[(cursor+len(chunks)//2)%len(chunks)]
                    for at in range(0,chunk,4096):
                        if stop: break
                        b[at]=(b[at]+1)&255
            if now-last_sample>=1:
                emit({'event':'sample','elapsed':now-begin,'pressure':pressure,'ready':ready,
                      'allocated':allocated,'target_bytes':target,'mem':m,'vm':vm(),'pids':ids})
                last_sample=now
            time.sleep(.1 if allocated<target else .25)
    finally:
        emit({'event':'end','ready':ready,'allocated':allocated,'target_bytes':target,
              'mem':mem(),'vm':vm(),'pids':sorted(all_pids)})
        for b in chunks: b.close()

elif mode == 'report':
    root=pathlib.Path(args[0]); problems=[]; rows=[]; texts={}
    for directory in sorted(root.glob('svm_[mpf]*_*_*_*')):
        match=re.fullmatch(r'svm_([mf])_(nop|pressure)_(agent|edit)_([12])',directory.name)
        if not match: continue
        arm,pressure,work,rep=match.groups(); engine=(directory/'engine.log').read_text(errors='replace') if (directory/'engine.log').exists() else ''
        host=[]
        for line in (directory/'host-pressure.jsonl').read_text().splitlines():
            try: host.append(json.loads(line))
            except ValueError: pass
        samples=[s for s in host if s.get('event')=='sample']; ready=[s for s in host if s.get('event')=='ready']
        pids={p for s in host for p in s.get('pids',[])}
        journal=(directory/'kernel.delta.log').read_text(errors='replace')
        fault_lines=[l for l in journal.splitlines() if re.search(r'page fault|Memory access fault|GPU reset|GPU HANG',l,re.I)]
        attribution=any(re.search(rf'Process strata pid {p}\b',journal) for p in pids)
        statuses=json.loads((directory/'status.json').read_text())
        good={}; invalid=[]; tn=tt=0
        expected=json.loads(pathlib.Path(args[1] if work=='agent' else args[2]).read_text())['cases']
        for c in expected:
            path=directory/f'out_{c["id"]}.json'
            try:
                o=json.loads(path.read_text()); content=o['choices'][0]['message']['content']
                assert isinstance(content,str)
                t=o['timings']; n=t['predicted_n']; rate=t['predicted_per_second']; assert n>0 and rate>0
                good[c['id']]=content.encode('utf-8'); tn+=n; tt+=n/rate
            except (OSError,ValueError,KeyError,IndexError,AssertionError,TypeError,ZeroDivisionError): invalid.append(c['id'])
        texts[(arm,pressure,work,rep)]=good
        kfd=[l for l in engine.splitlines() if 'strata: KFD' in l or '; KFD:' in l]
        (directory/'kfd-lines.log').write_text('\n'.join(kfd)+'\n')
        ev_ms=[float(x) for x in re.findall(r'queues for ([\d.]+) ms',engine)]
        retries=sum(int(x) for x in re.findall(r'\(trigger \S+, (\d+) failed restores\)',engine))
        memory_fault=bool(re.search(r'HSA_STATUS_ERROR_MEMORY_FAULT|Memory access fault|illegal memory access|GPU HANG',engine,re.I))
        crash=bool(invalid or statuses['harness']!=0 or memory_fault)
        stalled=bool(re.search(r'window never finished|deadline has passed|still evicted',engine) or max(ev_ms,default=0)>300)
        deltas={k:samples[-1]['vm'].get(k,0)-samples[0]['vm'].get(k,0) for k in samples[0]['vm']} if samples else {}
        swap=sum(deltas.get(k,0) for k in ('pswpin','pswpout'))
        scans=sum(v for k,v in deltas.items() if k.startswith('pgscan'))
        pressure_valid=pressure=='nop' or bool(ready and swap>0 and scans>0 and max((s['allocated'] for s in samples),default=0)>=ready[0]['target_bytes']*.8)
        r={'name':directory.name,'arm':arm,'pressure':pressure,'work':work,'rep':rep,
           'completed':len(good),'expected':len(expected),'tok_s':tn/tt if tt else None,
           'crash':crash,'memory_fault':memory_fault,'stalled':stalled,'kernel_fault_lines':len(fault_lines),'fault_attributed_to_engine':attribution,
           'kernel_faults':fault_lines,'kfd_lines':kfd,'longest_kfd_ms':max(ev_ms,default=0),'restore_retry_events':retries,
           'host_start':ready[0] if ready else None,'host_min_available':min((s['mem']['MemAvailable'] for s in samples),default=None),
           'vm_delta':deltas,'pressure_valid':pressure_valid,'status':statuses}
        rows.append(r)
        print(f'{r["name"]}: {len(good)}/{len(expected)}; tok/s={r["tok_s"]}; crash={crash}; stall={stalled}; kernel_fault_lines={len(fault_lines)} attributed={attribution}; KFD_max={r["longest_kfd_ms"]}ms retries={retries}; pressure_valid={pressure_valid}')
        for line in kfd: print('  '+line)
    assert len(rows)==16, f'expected 16 loads, got {len(rows)}'
    # Compare all complete responses, including pressure arms, with main's clean
    # no-pressure reference. A missing crashed response is not fabricated parity.
    for work in ('agent','edit'):
        reference=texts[('m','nop',work,'1')]
        expected=len(json.loads(pathlib.Path(args[1] if work=='agent' else args[2]).read_text())['cases'])
        if len(reference)!=expected: problems.append(f'{work}: baseline reference incomplete')
        for key,got in texts.items():
            if key[2]!=work: continue
            bad=[cid for cid,txt in got.items() if cid not in reference or txt!=reference[cid]]
            if bad: problems.append(f'{key}: byte identity mismatch {bad}')
    fix_bad=any(r['arm']=='f' and (r['crash'] or r['stalled'] or r['kernel_fault_lines'] or r['status']['observer']!=0) for r in rows)
    baseline_bad=any(r['pressure']=='nop' and (r['crash'] or r['kernel_fault_lines']) for r in rows)
    reproduced=any(r['arm']=='m' and r['pressure']=='pressure' and (r['memory_fault'] or r['stalled'] or r['fault_attributed_to_engine']) for r in rows)
    pressure_ok=all(r['pressure_valid'] and r['status']['observer']==0 and r['status']['journal']==0 for r in rows)
    speed={}; speed_ok=True
    for work in ('agent','edit'):
        def med(arm,p):
            v=[r['tok_s'] for r in rows if r['arm']==arm and r['pressure']==p and r['work']==work and not r['crash'] and r['tok_s']]
            return statistics.median(v) if len(v)==2 else None
        m,f,fp=med('m','nop'),med('f','nop'),med('f','pressure')
        equal=f/m-1 if m and f else None; pressure_loss=fp/f-1 if fp and f else None
        speed[work]={'main_nop':m,'fix_nop':f,'fix_pressure':fp,'nop_change':equal,'fix_pressure_change':pressure_loss}
        speed_ok &= equal is not None and abs(equal)<=.02 and pressure_loss is not None and pressure_loss>=-.02
        print(f'SPEED {work}: {speed[work]}')
    if problems or fix_bad or baseline_bad or not speed_ok: verdict='FAIL'
    elif not reproduced or not pressure_ok: verdict='INCONCLUSIVE (no main reproduction or insufficient controlled pressure/evidence)'
    else: verdict='PASS: main faults/stalls under pressure; fix never faults; byte-identical text; speed unchanged within 2%'
    emit({'verdict':verdict,'identity_problems':problems,'pressure_valid':pressure_ok,'main_reproduced':reproduced})
    (root/'svm_summary.json').write_text(json.dumps({'verdict':verdict,'identity_problems':problems,'speed':speed,'loads':rows},indent=2))
    sys.exit(0 if verdict.startswith('PASS') else 2 if verdict.startswith('INCONCLUSIVE') else 1)
PY
}
py() { python3 -I "$DRIVER" "$@"; }

[ ! -e "$H/windowsvmfix.out" ] || fail 'window output already exists'
exec > >(tee "$H/windowsvmfix.out") 2>&1
cd "$H" || fail 'cannot enter harness directory'
echo "window SVMFIX start $(date -Is)"
for f in "$E" "$T" "$AGENT" "$EDIT" "$H/agab2.sh" "$W/scratch/build.log" \
         "$W/scratch/build.commit" "$W/scratch/build-inputs.sha256"; do
    [ -f "$f" ] || fail "missing $f"
done
[ "$(tail -1 "$W/scratch/build.log")" = 'build exit 0' ] || fail 'compile did not succeed'
sha256sum -c --quiet "$W/scratch/build-inputs.sha256" || fail 'built binaries changed'
[ "$(cat "$W/scratch/build.commit")" = "$(git -C "$W" rev-parse HEAD)" ] || fail 'fix commit advanced after build'
git -C "$W" diff --quiet HEAD -- src include CMakeLists.txt tests/core/test_host_immune_bootstrap.py || fail 'uncommitted fix source'
git -C "$R" diff --quiet HEAD -- src include CMakeLists.txt serve || fail 'uncommitted main source'
[ -z "$(git -C "$W" ls-files --others --exclude-standard -- src include serve)" ] || fail 'untracked fix engine source'
[ -z "$(git -C "$R" ls-files --others --exclude-standard -- src include serve)" ] || fail 'untracked main engine source'
[ -z "$(git -C "$R" log --oneline "$BASE..main" -- src include CMakeLists.txt serve)" ] || fail 'main engine drift since base'
[ "$(git -C "$R" rev-parse HEAD)" = "$(git -C "$R" rev-parse main)" ] || fail 'main checkout is not main HEAD'
for p in nop pressure; do for k in agent edit; do for v in m f; do for rep in 1 2; do
    [ ! -e "$H/ab/svm_${v}_${p}_${k}_${rep}" ] || fail 'a named output already exists'
done; done; done; done
for f in svm_live_cfg.json svm_inputs.sha256 svm_start.json svm_summary.json; do
    [ ! -e "$H/ab/$f" ] || fail "ab/$f exists"
done
mkdir -p "$TMPDIR" "$H/ab"
write_driver
CFG=$H/ab/svm_live_cfg.json
cp "$R/strata-sc117-IQ3_S-qwen-abliterated.json" "$CFG"
py gate "$CFG" "$AGENT" "$EDIT" > "$H/ab/svm_start.json" || fail 'live config or host headroom'
sha256sum "$E" "$T" "$CFG" "$AGENT" "$EDIT" "$SELF" | tee "$H/ab/svm_inputs.sha256"
CEILING=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["window_start_mem"]["MemAvailable"])' "$H/ab/svm_start.json")
echo "main $(git -C "$R" rev-parse HEAD) fix $(git -C "$W" rev-parse HEAD)"
# Verify kernel-journal access before any GPU load. No sudo in the hot window.
journalctl -k -n 0 --show-cursor --no-pager | grep -q '^-- cursor:' || fail 'kernel journal cursor is unreadable'

arm() {
    local v=$1 p=$2 k=$3 rep=$4 n=svm_${1}_${2}_${3}_${4} pr=$AGENT exe=$E pressure=0 rc orc jrc cursor
    [ "$v" = f ] && exe=$T
    [ "$p" = pressure ] && pressure=1
    [ "$k" = edit ] && pr=$EDIT
    mkdir "$H/ab/$n" || fail "cannot reserve $n"
    cursor=$(journalctl -k -n 0 --show-cursor --no-pager | sed -n 's/^-- cursor: //p')
    [ -n "$cursor" ] || fail 'missing journal cursor'
    printf '%s\n' "$cursor" > "$H/ab/$n/kernel.start.cursor"
    echo "LOAD $n start $(date -Is) pressure=$pressure"
    # agab2 waits for a fresh server and terminates it after the last request.
    # An owned session plus timeout also cleans up its descendants after crashes.
    setsid timeout --signal=TERM --kill-after=20s 1200s env \
        -u HSA_USE_SVM -u HSA_USERPTR_FOR_PAGED_MEM -u HSA_SVM_FOR_PAGED_MEM -u GPU_PINNED_MIN_XFER_SIZE \
        CFG="$CFG" MODEL=qwen3.8-abl-iq3_s PROMPTS="$pr" \
        "$H/agab2.sh" "$n" "EXE=$exe" 'CFG.host=127.0.0.1' "CFG.cwd=$H/ab/$n" \
        'STRATA_PIPELINE_DEBUG=1' 'STRATA_PIPELINE_TRACE=pipeline.trace' \
        'STRATA_KFD_WATCH=1' 'STRATA_KFD_WATCH_LOG_MS=0' \
        'HSA_DISABLE_COREDUMP_ON_EXCEPTION=1' \
        > "$H/ab/$n/harness.out" 2>&1 &
    HP=$!
    nice -n 19 ionice -c3 python3 -I "$DRIVER" observe "$H/ab/$n" "$HP" "$pressure" "$CEILING" > "$H/ab/$n/host-pressure.jsonl" 2> "$H/ab/$n/observer.err" &
    OBS=$!
    wait "$HP"; rc=$?
    kill -TERM "$OBS" 2>/dev/null || :; wait "$OBS"; orc=$?; OBS=0
    kill -TERM -- "-$HP" 2>/dev/null || :; HP=0
    journalctl -k --after-cursor="$cursor" --no-pager -o short-iso-precise > "$H/ab/$n/kernel.delta.log"; jrc=$?
    python3 -I -c 'import json,sys; json.dump(dict(zip(("harness","observer","journal"),map(int,sys.argv[2:]))),open(sys.argv[1],"w"))' \
        "$H/ab/$n/status.json" "$rc" "$orc" "$jrc"
    echo "LOAD $n end $(date -Is) harness=$rc observer=$orc journal=$jrc"
}
for p in nop pressure; do for k in agent edit; do for v in m f; do arm "$v" "$p" "$k" 1; done; done; done
for p in pressure nop; do for k in edit agent; do for v in f m; do arm "$v" "$p" "$k" 2; done; done; done
sha256sum -c --quiet "$H/ab/svm_inputs.sha256" || fail 'inputs changed during window'
py report "$H/ab" "$AGENT" "$EDIT"
status=$?
echo "WINDOWSVMFIX DONE exit $status $(date -Is)"
exit "$status"
