#!/usr/bin/env python3
"""CPU-only lower bounds for #5002 with the actual live pack. No GPU API imports."""
import json
from pathlib import Path
import re
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile

R = Path('/home/ronald_rump/Strata_donttouch')
config = json.loads((R/'strata-sc117-IQ3_S-qwen-abliterated.json').read_text())
a = config['args']
pack = Path(a[a.index('--pack')+1])
shard = Path(a[a.index('--native')+1])
paths = [shard.with_name(shard.name.replace('00001-of-00002','00002-of-00002')), shard]
experts = [list(map(int,l.split()[:5])) for l in (pack/'native_experts.txt').read_text().splitlines() if not l.startswith('#')]
split = int(config['layer_split'])
native_suffix = ('.attn_qkv.weight','.attn_gate.weight','.ssm_out.weight','.attn_q.weight','.attn_k.weight','.attn_v.weight','.attn_output.weight','.ffn_gate_shexp.weight','.ffn_up_shexp.weight','.ffn_down_shexp.weight')
# Deliberately exclude PLE and auxiliary allocations: these are lower bounds.
native = {}
for p in paths:
    for t in GGUFFile(p).tensors:
        if t.name.startswith('blk.') and t.name.endswith(native_suffix) and len(t.shape)==2 and t.type_id not in (0,1,30):
            native[t.name] = t.expected_bytes()
canonical = {}
for line in (pack/'index.txt').read_text().splitlines():
    if line.startswith('#'): continue
    col = line.split()
    if col[0].startswith('blk.') and col[0] not in native:
        canonical[col[0]] = int(col[6])

def layer(name): return int(name.split('.')[1])
GIB=1<<30; MIB=1<<20
own = [sum(r[4]*512 for r in experts if (r[0]<split)==first) for first in (True,False)]
print('CPU scope: no GPU launches, no VRAM reservations')
print('expert payload bytes total',sum(own),'split',own,'GiB',[v/GIB for v in own])
print('resident full model each GPU: experts alone',sum(own)/GIB,'GiB; deficit vs 31.98 GiB',(sum(own)/GIB-31.98),'GiB/card, before all other allocations')
max_cells=int(a[a.index('--max-context')+1]); resident=int(a[a.index('--kv-resident')+1])
for gpu,(lo,hi) in enumerate(((split,48),(0,split))):
    nq=hi//4-lo//4; ng=hi-lo-nq
    # session_bytes/qsa_state_bytes: actual int8 KV group=64, 2 heads*256.
    kv = nq*resident*(2*256*2 + 2*(256//64)*2*2)
    pooled = nq*(max_cells//4+2)*128*4
    rope = max_cells*(64//2)*4*2
    gdn = ng*(128*48*128+10240*3)*4
    state = kv+pooled+rope+gdn
    dense_native=sum(v for k,v in native.items() if lo<=layer(k)<hi)
    dense_canonical=sum(v for k,v in canonical.items() if lo<=layer(k)<hi)
    dense=dense_native+dense_canonical
    print(f'GPU{gpu} foreign [{lo},{hi}): native dense payload {dense_native/MIB:.3f} MiB + canonical {dense_canonical/MIB:.3f} MiB = {dense/MIB:.3f} MiB')
    print(f'GPU{gpu} foreign session lower bound: KV {kv/MIB:.3f} + pooled {pooled/MIB:.3f} + rope {rope/MIB:.3f} + GDN {gdn/MIB:.3f} = {state/MIB:.3f} MiB (excludes maps/common/PLE/allocator rounding)')
    print(f'GPU{gpu} DP additional VRAM lower bound {((dense+state)/MIB):.3f} MiB, no replicated foreign experts')
chunk=int(a[a.index('--prefill')+1])
print('chunk',chunk,'upstream min-last=4224; original plan can run:',chunk>=4224)
bw = 16e9*(128/130)/8*4 # live GPU1 upstream switch: Gen4 x4, read in sysfs
print('4096 DP streaming ceiling with all foreign experts touched: theoretical PCIe4x4',2*chunk*bw/own[0],'tok/s; observed 7.0 GB/s',2*chunk*7e9/own[0],'tok/s (before compute/state traffic)')
print('PCIe ceiling assumes all 512 experts touched per layer/chunk; at 4096*8 routes mean=64, this is the expected resident MoE shape, not a measured route trace.')
