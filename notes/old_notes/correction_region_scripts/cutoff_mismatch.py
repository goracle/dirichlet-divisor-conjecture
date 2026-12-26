"""(a) Is node -> mediant injective, and are mediants coprime? (Stern-Brocot says yes.)
   (b) The cutoff mismatch: the Farey frontier is on m=min(p,q); the dual parameter is
       D = a3*b3 = j*k.  How far apart are the two partitions?"""
import sladkey_model as P
from math import sqrt

def walk(n, Pstar, cap=200000):
    meds={}; rows=[]
    stack=[N for a,N in P.roots(n)]
    while stack:
        N=stack.pop()
        r=P.step(n,N)
        if r[0]!='branch': continue
        _,M,u4,v4,v5,L,R=r
        f=M.f; a3,b3=f.a1+f.a2,f.b1+f.b2
        key=(a3,b3)
        meds[key]=meds.get(key,0)+1
        rows.append((min(f.p,f.q), max(f.p,f.q), a3*b3))
        if min(f.p,f.q)<=Pstar and len(rows)<cap:
            stack.append(L); stack.append(R)
    return meds,rows

from math import gcd
for n in (10**10,10**12,10**14):
    Pstar=max(1,int(round(n**0.2)))
    MH=Pstar*  (1)          # bare dual cutoff scale; polylog factors ignored
    meds,rows=walk(n,Pstar)
    dup=[k for k,v in meds.items() if v>1]
    noncop=[k for k in meds if gcd(*k)!=1]
    ret=rows
    bad=[r for r in ret if r[2]>MH]            # retained but D beyond the dual cutoff
    worst=max((r[2] for r in ret), default=0)
    print("n=%-14d P*=%-6d retained branch nodes=%-7d"%(n,Pstar,len(ret)))
    print("    distinct mediants=%-7d duplicates=%-3d non-coprime=%-3d  -> injective & coprime: %s"
          %(len(meds),len(dup),len(noncop), (not dup) and (not noncop)))
    print("    retained with D > P*            : %d/%d (%.1f%%)   max D/P* = %.1f"
          %(len(bad),len(ret),100*len(bad)/len(ret),worst/Pstar))
    for f_,lab in ((lambda r: r[0]<=Pstar,'min(p,q)<=P*'),(lambda r: r[2]<=Pstar,'D<=P*'),
                   (lambda r: r[1]<=Pstar,'max(p,q)<=P*')):
        s=[r for r in ret if f_(r)]
        print("       %-14s : %d nodes"%(lab,len(s)))
