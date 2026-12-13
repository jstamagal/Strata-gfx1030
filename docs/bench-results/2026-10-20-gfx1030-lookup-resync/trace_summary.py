import sys
from collections import Counter
from pathlib import Path
for path in map(Path, sys.argv[1:]):
    print(path)
    for ri, part in enumerate(path.read_text().split('# request ')[1:]):
        lines=part.splitlines(); sizes={}; verdicts=[]; recover=[]
        for line in lines[1:]:
            ms,event,seq,x,y=line.split(); ms=float(ms); seq,x,y=map(int,(seq,x,y))
            if event=='L1': sizes[seq]=x
            if event=='V': verdicts.append((seq,sizes[seq],x,y,ms))
            if event in ('RS','RM','RP'): recover.append((event,seq,x,y))
        print(ri,lines[0],'windows',len(verdicts),'sizes',dict(Counter(v[1] for v in verdicts)), 'recovery',recover)
        if lines[0]=='p0=655':
            print(' '.join(f'{seq}:T{t}a{a}{"+" if on==1 else "!" if on==-1 else "."}' for seq,t,a,on,ms in verdicts))
