#!/usr/bin/env python3
"""Compile-only gfx1030 ISA gate, using the configured target's exact kernel flags. Never opens a GPU."""
import collections
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

def run(argv):
    return subprocess.check_output(argv, text=True)

def main(w, b):
    w, b = Path(w), Path(b)
    dest = w / 'scratch' / 'prport-isa'
    dest.mkdir(parents=True, exist_ok=True)
    target = 'CMakeFiles/strata_kernels.dir/src/kernels/cuda/head_wide.cu.o'
    lines = run(['ninja', '-C', str(b), '-t', 'commands', target]).splitlines()
    cmd = shlex.split(next(x for x in lines if str(w / 'src/kernels/cuda/head_wide.cu') in x and '-x hip' in x))
    if Path(cmd[0]).name == 'ccache':
        cmd = cmd[1:]
    args = []
    i = 0
    while i < len(cmd):
        if cmd[i] in ('-MT', '-MF', '-o'):
            i += 2
        elif cmd[i] == '-MD':
            i += 1
        else:
            args.append(cmd[i])
            i += 1
    obj = dest / 'head.gfx1030.o'
    bundle = dest / 'head.bundle'
    subprocess.run(['nice', '-n', '19', 'ionice', '-c3', *args, '--cuda-device-only', '-o', str(bundle)], check=True, cwd=b)
    tools = '/opt/rocm/llvm/bin/'
    targets = run([tools + 'clang-offload-bundler', '-list', '-type=o', '-input=' + str(bundle)]).splitlines()
    target = next(t for t in targets if t.startswith('hip') and t.endswith('--gfx1030'))
    subprocess.run([tools + 'clang-offload-bundler', '-unbundle', '-type=o', '-targets=' + target,
                    '-input=' + str(bundle), '-output=' + str(obj)], check=True)
    dis = run([tools + 'llvm-objdump', '-d', '--demangle', '--mcpu=gfx1030', str(obj)])
    notes = run([tools + 'llvm-readobj', '--notes', str(obj)])
    (dest / 'head.dis').write_text(dis)
    (dest / 'head.notes').write_text(notes)
    summary = []
    kernels = re.split(r'^\s*[0-9a-f]+ <(.+)>:\s*$', dis, flags=re.M)
    seen = {}
    for name, body in zip(kernels[1::2], kernels[2::2]):
        m = re.search(r'head_q6k_(wide3|wide)_kernel<(\d+), (true|false)>', name)
        if not m:
            continue
        key = (m[1], int(m[2]), m[3] == 'true')
        counts = collections.Counter(re.findall(r'\b(global_load_\w+)\b', body))
        policy = collections.Counter()
        for ln in body.splitlines():
            if 'global_load_' in ln:
                policy[','.join(x for x in ('glc', 'slc', 'dlc') if re.search(r'\b'+x+r'\b', ln)) or 'none'] += 1
        if 'scratch_' in body:
            raise RuntimeError(f'GATE FAIL: scratch instruction in {name}')
        seen[key] = (counts, policy)
        summary.append(f'{m[1]} NC={m[2]} NT={m[3]} loads={dict(counts)} cache={dict(policy)}')
    for variant in ('wide', 'wide3'):
        for nc in range(1, 9):
            old, new = seen[(variant, nc, False)], seen[(variant, nc, True)]
            if not new[1].get('slc') or old[1].get('slc'):
                raise RuntimeError(f'GATE FAIL: no real SLC policy difference {variant} NC={nc}')
            if not new[0]['global_load_dword'] or new[0]['global_load_dword'] != old[0]['global_load_dword']:
                raise RuntimeError(f'GATE FAIL: dword weight load shape changed {variant} NC={nc}: {old[0]} -> {new[0]}')
    # Code-object resource note is stronger than just absence of scratch opcodes in the text.
    metadata_count = 0
    for block in re.split(r'(?=\s+- \.args:)', notes):
        if re.search(r'\.name:.*head_q6k_', block):
            metadata_count += 1
            m = re.search(r'\.private_segment_fixed_size:\s*(\d+)', block)
            if not m or int(m[1]):
                raise RuntimeError('GATE FAIL: head kernel private segment nonzero or unparsed')
    if metadata_count != 32:
        raise RuntimeError(f'GATE FAIL: expected 32 head resource notes, got {metadata_count}')
    if len(seen) != 32:
        raise RuntimeError(f'GATE FAIL: expected 32 head instantiations, got {len(seen)}')
    summary.append('ISA PASSED: gfx1030 SLC 0 -> 1; same dword load counts; no scratch instructions; 32 head instantiations')
    text = '\n'.join(summary) + '\n'
    (dest / 'summary.txt').write_text(text)
    print(text, end='')

if __name__ == '__main__':
    main(*sys.argv[1:3])
