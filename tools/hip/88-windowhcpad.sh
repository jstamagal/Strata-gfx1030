#!/bin/bash
# Prepared window HCPAD: only the coordinator runs it in the A/B slot, after the hcpad builder.
# Main, branch pad0, BF16 best pad, tuned REQ8=1 pad0, tuned REQ8=1 best pad; mirrored agent/edit24 passes.
set -uo pipefail
H=/home/ronald_rump/inbox/agents/claude/strata-ab
R=/home/ronald_rump/Strata_donttouch
W=/home/ronald_rump/inbox/agents/claude/strata-q38-hcpad
E=$R/build-hip/strata
T=$W/build-hip/strata
BENCH=$W/build-hip/hc_i8_bench
PACK=/home/ronald_rump/Strata-data/packs/sc117-abl-iq3_s
AGENT=/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json
EDIT24=/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json
TP=$H/staging/trace_t1.py
PY=$R/.venv/bin/python
export TMPDIR=$W/scratch
cd "$H"
echo "window HCPAD start $(date -Is)"
(
    set -e
    trap 'rc=$?; if [ "$rc" -ne 0 ]; then echo "GATE FAIL: window aborted (exit $rc)"; echo "WINDOWHCPAD CHECK FAILED"; fi' EXIT
    for f in "$E" "$T" "$BENCH" "$AGENT" "$EDIT24" "$TP" "$PY" "$H/agab2.sh" "$PACK/index.txt" \
             "$H/staging/hcpad-build.log" "$H/staging/hcpad-build.commit" "$H/staging/hcpad-build.sha256" \
             "$H/staging/hcpad-best.json" "$H/staging/hcpad-slot.ok"; do
        [ -e "$f" ] || { echo "GATE FAIL: missing $f"; exit 1; }
    done
    [ "$(tail -1 "$H/staging/hcpad-build.log")" = 'build exit 0' ] || { echo 'GATE FAIL: build failed'; exit 1; }
    grep -q '^hcpad slot parity+sweep PASS ' "$H/staging/hcpad-build.log" || { echo 'GATE FAIL: compile-only is not GPU validation'; exit 1; }
    sha256sum -c --quiet "$H/staging/hcpad-build.sha256"
    [ "$(cat "$H/staging/hcpad-build.commit")" = "$(git -C "$W" rev-parse HEAD)" ] || { echo 'GATE FAIL: binary predates branch head'; exit 1; }
    [ -z "$(git -C "$W" status --porcelain --untracked-files=no)" ] || { echo 'GATE FAIL: branch has uncommitted tracked changes'; exit 1; }
    drift=$(git -C "$W" log --oneline "HEAD..$(git -C "$R" rev-parse main)" -- src include CMakeLists.txt serve | head -10)
    [ -z "$drift" ] || { echo "GATE FAIL: main engine drift: $drift"; exit 1; }
    mapfile -t pads < <(python3 -I - "$H/staging" <<'PY'
import hashlib, json, sys
from pathlib import Path
s = Path(sys.argv[1]); b = json.loads((s / 'hcpad-best.json').read_text())
c = (s / 'hcpad-build.commit').read_text().strip()
m = hashlib.sha256((s / 'hcpad-build.sha256').read_bytes()).hexdigest()
if b['commit'] != c or b['manifest'] != m or (s / 'hcpad-slot.ok').read_text() != c + '\n' + m + '\n':
    raise SystemExit('GATE FAIL: best pads / slot result do not match this build')
for req in ('0', '1'):
    p = b['best'][req]
    if p not in (0, 64, 128, 256): raise SystemExit('GATE FAIL: invalid measured pad')
    print(p)
PY
)
    [ "${#pads[@]}" -eq 2 ] || { echo 'GATE FAIL: no valid measured pads'; exit 1; }
    BF=${pads[0]}; I8=${pads[1]}
    CFG=$H/ab/hcpad-live-cfg.json
    [ ! -e "$CFG" ] || { echo "GATE FAIL: $CFG exists"; exit 1; }
    mkdir -p "$H/ab" "$TMPDIR"
    cp "$R/strata-sc117-IQ3_S-qwen-abliterated.json" "$CFG"
    sha256sum "$E" "$T" "$BENCH" "$CFG" "$H/staging/hcpad-best.json" > "$H/ab/hcpad-inputs.sha256"
    echo "main $(git -C "$R" rev-parse --short main), branch $(git -C "$W" rev-parse --short HEAD), best BF16=$BF int8=$I8"
    python3 -I -c 'import json,sys; e=json.load(open(sys.argv[1]))["env"]; print("live HC/GR env", {k:v for k,v in e.items() if any(x in k for x in ("HC_", "_GR_", "QFUSE", "NODE_FUSE"))})' "$CFG"
    ARMS=(m b p i j)
    declare -A EXE=([m]="$E" [b]="$T" [p]="$T" [i]="$T" [j]="$T")
    # Every arm explicitly clears other HC storage flags and sets the pad / precision / int8 tuning.
    common='HSA_USE_SVM=0 STRATA_HC_PIN_CHECK=1 STRATA_HC_Q8=0 STRATA_HC_I8_ROWS=4,2,2,2,2,2,2,2 STRATA_HC_I8_UPR=2,2,2,1,1,1,1,1'
    declare -A KV=([m]="STRATA_HC_PAD=0 STRATA_HC_REQ8=0" [b]="STRATA_HC_PAD=0 STRATA_HC_REQ8=0"
                  [p]="STRATA_HC_PAD=$BF STRATA_HC_REQ8=0" [i]="STRATA_HC_PAD=0 STRATA_HC_REQ8=1"
                  [j]="STRATA_HC_PAD=$I8 STRATA_HC_REQ8=1")
    fails=0
    arm() {
        local v=$1 k=$2 n=hcpad_$1_$2_$3 pr=$AGENT rc=0
        [ "$k" = edit ] && pr=$EDIT24
        [ ! -e "$H/ab/$n" ] || { echo "GATE FAIL: ab/$n exists"; fails=$((fails + 1)); return; }
        echo "arm $n start $(date -Is) ${KV[$v]}"
        # shellcheck disable=SC2086
        env CFG="$CFG" MODEL=qwen3.8-abl-iq3_s PROMPTS="$pr" "$H/agab2.sh" "$n" "EXE=${EXE[$v]}" "CFG.host=127.0.0.1" \
            STRATA_PIPELINE_DEBUG=1 STRATA_PIPELINE_TRACE=pipeline.trace $common ${KV[$v]} > "$H/ab/.$n.out" 2>&1 || rc=$?
        mkdir -p "$H/ab/$n"
        mv "$H/ab/.$n.out" "$H/ab/$n/harness.out"
        echo "HARNESS_STATUS $n $rc"
        [ "$rc" -eq 0 ] || fails=$((fails + 1))
    }
    for k in agent edit; do for v in "${ARMS[@]}"; do arm "$v" "$k" 1; done; done
    for k in edit agent; do for v in j i p b m; do arm "$v" "$k" 2; done; done
    sha256sum -c --quiet "$H/ab/hcpad-inputs.sha256" || fails=$((fails + 1))
    "$PY" -I - "$H/ab" "$TP" "$fails" "$CFG" "$BF" "$I8" <<'PY'
import importlib.util, json, re, statistics, sys
from pathlib import Path
ab, tp, fails, cfg = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), json.load(open(sys.argv[4]))
BF, I8 = map(int, sys.argv[5:7]); split = int(cfg['layer_split'])
spec = importlib.util.spec_from_file_location('trace', tp); tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
names = {'m':'main', 'b':'branch pad0 BF16', 'p':f'BF16 pad{BF}', 'i':'tuned int8 pad0', 'j':f'tuned int8 pad{I8}'}
bad = [f'{fails} harness/input failures'] if fails else []
stage, data, speeds = {}, {}, {}
expected = {kind: {str(c['id']) for c in json.load(open(path))['cases']} for kind, path in
            [('agent', '/home/ronald_rump/inbox/agents/claude/strata-q38-dflash2/bench/results/2026-11-04-dflash2-agent-prompts.json'),
             ('edit', '/home/ronald_rump/inbox/agents/claude/mtpq/prompts/edit24.json')]}
for kind in ('agent', 'edit'):
    for v in names:
        total_n = total_s = 0.0
        for p in (1, 2):
            d = ab / f'hcpad_{v}_{kind}_{p}'; out = {}
            for f in sorted(d.glob('out_*.json')):
                try:
                    x = json.loads(f.read_text()); t = x['timings']; ch = x['choices'][0]
                    n, rate = t['predicted_n'], t['predicted_per_second']
                    if n <= 0 or rate <= 0: raise ValueError('empty generation / invalid timing')
                    out[f.stem[4:]] = (ch['message']['content'], n, n / rate, ch.get('finish_reason'))
                except Exception as e: bad.append(f'{d.name}/{f.name}: {e}')
            if set(out) != expected[kind]: bad.append(f'{d.name}: cases {sorted(out)} != {sorted(expected[kind])}')
            data[v, kind, p] = out
            for c, (_, n, s, _) in out.items():
                total_n += n; total_s += s
                speeds.setdefault((v, kind, c), []).append(n / s)
            log = (d / 'engine.log').read_text(errors='replace') if (d / 'engine.log').exists() else ''
            zd = log.count('zero-doorbell graph')
            resident = re.findall(r'(\d+)% of the experts resident', log)
            slots1 = re.findall(r'CUDA1 runs layers \d+-\d+, expert cache (\d+) slots', log)
            if zd < 4 or not resident or any(x != '100' for x in resident): bad.append(f'{d.name}: graph/residency gate {zd}, {resident}')
            if not slots1 or any(int(x) != 11776 for x in slots1): bad.append(f'{d.name}: card1 slots {slots1}, expected 11776')
            if v in ('i', 'j'):
                copies = re.findall(r'STRATA_HC_REQ8 on a layer split: CUDA(\d+) layers (\d+)-(\d+): (\d+) hyper-connection projections', log)
                got = {(int(c), int(lb), int(le)): int(n) for c, lb, le, n in copies}
                want = {(0, 0, split - 1): 4 * split, (1, split, 47): 4 * (48 - split)}
                if got != want: bad.append(f'{d.name}: int8 copies {got} != {want}')
            elif 'STRATA_HC_REQ8 on a layer split:' in log: bad.append(f'{d.name}: unexpected int8 copies')
            try:
                summary = tr.summarize(d / 'pipeline.trace')
                for card in (0, 1):
                    for t in (1, 2, 3):
                        x = summary.get(f's{card}_T{t}')
                        if x is not None: stage.setdefault((v, card, t), []).append(x)
                trace_line = tr.line(summary)
            except Exception as e: trace_line = str(e); bad.append(f'{d.name}: trace failed: {e}')
            print(f'ARM {d.name}: {sum(x[1] for x in out.values()) / max(sum(x[2] for x in out.values()), 1e-9):.2f} tok/s | {trace_line} | card1 slots {slots1}')
            for line in log.splitlines():
                if 'STRATA_HC_PAD CUDA' in line or 'STRATA_HC_REQ8 on a layer split:' in line: print('  VRAM', line)
        speeds[v, kind] = total_n / max(total_s, 1e-9)
    # Main/branch flag-off, padded/unpadded twins, and each unpadded baseline's repeatability are hard text gates.
    for p in (1, 2):
        for v, twin in (('b', 'm'), ('p', 'b'), ('j', 'i')):
            a, b = data[v, kind, p], data[twin, kind, p]
            diffs = [c for c in sorted(a.keys() & b.keys()) if a[c][0] != b[c][0] or a[c][3] != b[c][3]]
            print(f'TEXT {kind} pass{p} {v} vs {twin}: {len(diffs)}/{len(a)} differ {diffs}')
            if diffs: bad.append(f'{kind} pass{p} {v} differs from twin {twin}: {diffs}')
    for v in ('m', 'b', 'i'):
        a, b = data[v, kind, 1], data[v, kind, 2]
        if any(a[c][0] != b[c][0] or a[c][3] != b[c][3] for c in a.keys() & b.keys()): bad.append(f'{kind} {v} repeats differ; identity comparison unstable')
    for v, twin in (('b','m'), ('p','b'), ('i','b'), ('j','i')):
        ratios = [statistics.median(speeds[v, kind, c]) / statistics.median(speeds[twin, kind, c]) - 1
                  for c in expected[kind] if (v, kind, c) in speeds and (twin, kind, c) in speeds]
        print(f'SET {kind} {v} ({names[v]}) vs {twin}: {speeds[v, kind]:.2f} vs {speeds[twin, kind]:.2f} tok/s; '
              f'pooled {100*(speeds[v, kind]/max(speeds[twin, kind], 1e-9)-1):+.2f}%; '
              f'per-case median {100*statistics.median(ratios) if ratios else 0:+.2f}%')
for v in names:
    parts = []
    for card in (0, 1):
        for t in (1, 2, 3):
            xs = stage.get((v, card, t), [])
            parts.append(f's{card} T{t} median {statistics.median(xs):.4f} ms ({len(xs)} arm medians)' if xs else f's{card} T{t} unobserved')
    print(f'STAGE {v} ({names[v]}): ' + ' | '.join(parts))
for x in bad: print('GATE FAIL:', x)
print('WINDOWHCPAD ' + ('CHECK FAILED' if bad else 'COLLECTED'))
sys.exit(1 if bad else 0)
PY
    trap - EXIT
) > "$H/windowhcpad.out" 2>&1
status=$?
echo "WINDOWHCPAD DONE exit $status"
exit "$status"
