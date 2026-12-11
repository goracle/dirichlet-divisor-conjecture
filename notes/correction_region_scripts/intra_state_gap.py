"""Experiment 1: the intra-state gap v4 - v5 at every branch node."""
import sladkey_model as P
from collections import Counter

def walk(n, C=P.C2DEF):
    out=[]
    stack=[(N,0) for a,N in P.roots(n)]
    while stack:
        N,d=stack.pop()
        r=P.step(n,N,C)
        if r[0]=='branch':
            _,M,u4,v4,v5,L,R=r
            out.append((v4-v5, M.f.p, M.f.q, M.f.D, M.w, M.h, d))
            stack.append((L,d+1)); stack.append((R,d+1))
    return out

for n in (10**10, 10**12, 10**14, 3*10**14):
    rows=walk(n)
    c=Counter(g for g,*_ in rows)
    bad=[r for r in rows if r[0]<0 or r[0]>2]
    print("n=%-12d branches=%-7d gap v4-v5 dist=%s  outside[0,2]: %d"
          %(n,len(rows),dict(sorted(c.items())),len(bad)))
    if bad:
        print("   worst:", sorted(bad,key=lambda r:-abs(r[0]))[:5])
