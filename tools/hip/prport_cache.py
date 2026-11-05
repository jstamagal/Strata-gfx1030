#!/usr/bin/env python3
"""Replay and compare the same cache subset as hcint8b-in-slot.sh; no GPU calls."""
import re
import sys

def options(path):
    out = {}
    for line in open(path):
        m = re.match(r'([^:#]+):([^=]+)=(.*)$', line.rstrip('\n'))
        if not m or m[2] in ('INTERNAL', 'STATIC'):
            continue
        k, typ, v = m.groups()
        if (k.startswith('STRATA_') or k in ('CMAKE_BUILD_TYPE', 'CMAKE_C_COMPILER',
                'CMAKE_CXX_COMPILER', 'CMAKE_HIP_COMPILER', 'CMAKE_HIP_ARCHITECTURES',
                'CMAKE_HIP_COMPILER_ROCM_ROOT', 'CMAKE_PREFIX_PATH', 'GPU_TARGETS')
                or re.fullmatch(r'CMAKE_(C|CXX|HIP)_FLAGS(_.*)?', k)):
            out[k] = (typ, v)
    return out

if __name__ == '__main__':
    a = options(sys.argv[2])
    if sys.argv[1] == 'flags':
        for k, (typ, v) in a.items():
            print(f'-D{k}:{typ}={v}')
    elif sys.argv[1] == 'check':
        b = options(sys.argv[3])
        diffs = [f'{k}: main={a.get(k)!r}, prport={b.get(k)!r}' for k in sorted(a.keys() | b.keys())
                 if (a.get(k) or (None, None))[1] != (b.get(k) or (None, None))[1]]
        if diffs:
            sys.exit('GATE FAIL: compiler/architecture/flags/STRATA drift\n' + '\n'.join(diffs))
        print('main/prport compiler, architecture, flags and STRATA options match')
    else:
        sys.exit('expected flags or check')
