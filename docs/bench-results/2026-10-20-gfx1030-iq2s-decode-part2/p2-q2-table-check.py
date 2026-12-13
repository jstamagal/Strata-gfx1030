from pathlib import Path
# CUDA default __byte_perm, as implemented by hip_compat/intrinsics.hpp: selector & 7.
def perm(a,b,s):
 v=a|(b<<32)
 return sum(((v>>(8*((s>>(4*i))&7)))&255)<<(8*i) for i in range(4))
def expand(b):return sum((((b>>(2*i)&3)-1)&255)<<(8*i) for i in range(4))
for q in range(65536):
 qe=perm(0x020100FF,0x020100FF,q)
 qo=perm(0x020100FF,0x020100FF,q>>2)
 assert expand(q&255)==perm(qe,qo,0x5140)
 assert expand(q>>8)==perm(qe,qo,0x7362)
s='All 65,536 Q2_0 packed 16-bit words: table expansion matches original byte-permute chain for both 32-bit output words. CPU integer check; GPU hash validation is separate.\n'
Path(__file__).with_suffix(".txt").write_text(s);print(s)
