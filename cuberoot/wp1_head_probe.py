#!/usr/bin/env python3
"""WP1 probe: fired right-child branch heads (zero-length left spine, FireCol).

Run from dirichlet-divisor-conjecture/cuberoot/ (imports weighted_sladkey.py):
    python3 wp1_head_probe.py
Reports, per n, over branch nodes that are child2 of a branch parent and whose
column strip fires: count, how many violate the Lean depth field
  3 < (4/5) * sqrt(sqrt(p*n)) / p,
how many violate the K field K <= (2/5)(pn)^(1/4), how many fail UpperOK, and the
max of p^3/n.  The 't/10' premise needs p^3/n <= 1/1000.
"""
import sys
sys.path.insert(0,'.')
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
from math import isqrt, sqrt

def probe(n):
    S = WeightedSladkey(n); C2=S.C2
    x_max=isqrt(n); y_min=n//x_max; x_min=min(ceil_cuberoot(2*n),x_max)
    a2=1;x2=x_max;y2=y_min;c2=a2*x2+y2;a1=2
    roots=[]
    while True:
        x4=isqrt(n//a1)
        if x4<=x_min or x4>=x_max: break
        y4=n//x4;c4=a1*x4+y4;x5=x4+1;y5=n//x5;c5=a1*x5+y5
        roots.append((a1*x2+y2-c5,a2*x5+y5-c2,a1,1,c5,a2,1,c2))
        a2=a1;x2=x4;y2=y4;c2=c4;a1+=1
    out=dict(fire=0,depthviol=0,upperfail=0,kviol=0,maxratio=0)
    stack=[('root',r) for r in roots]
    while stack:
        kind,(w,h,a1,b1,c1,a2,b2,c2)=stack.pop()
        if w<=0 or h<=0: continue
        if S.H(w,1,a1,b1,c1,a2,b2,c2)<=n: c2+=1;h-=1
        if h==0: continue
        c2pre=c2; hpre=h
        fireCol=S.H(1,h,a1,b1,c1,a2,b2,c2)<=n
        if fireCol: c1+=1;w-=1
        if w<=0 or h<=0: continue
        if w<=C2 or h<=C2: continue
        a3=a1+a2;b3=b1+b2;K=a1*b2+b1*a2
        u4=isqrt(((K+2*a1*b1)**2*n)//(a3*b3))-c1
        if u4<=0 or u4>=w: continue
        v4=S.Vfloor(u4,a1,b1,c1,a2,b2,c2);u5=u4+1;v5=S.Vfloor(u5,a1,b1,c1,a2,b2,c2)
        if v4<=0 or v5<=0: continue
        v6=u4+v4;u7=u5+v5
        if u7>=w or v6>=h: continue
        p=a1*b1;q=a2*b2
        if kind=='right' and fireCol:
            out['fire']+=1
            dep = 0.8*(n/p**3)**0.25
            if not (3<dep): out['depthviol']+=1
            out['maxratio']=max(out['maxratio'],p**3/n)
            # upper-root exclusion using pre-col-strip node (c1 before strip)
            c1p=c1-1
            lhs=2*p*(hpre+c2pre)-K*(c1p+1)
            Dd=(c1p+1)**2-4*p*n
            ok = lhs<0 or (Dd>=0 and lhs*lhs<Dd)
            if not ok: out['upperfail']+=1
            Kb = K <= 0.4*(p*n)**0.25
            if not Kb: out['kviol']+=1
        stack.append(('left',(u4,h-v6,a1,b1,c1,a3,b3,c1+c2+v6)))
        stack.append(('right',(w-u7,v5,a3,b3,c1+c2+u7,a2,b2,c2)))
    return out
for n in [10**12,10**14,10**15+12345,10**16+99,10**17+3]:
    print(n,probe(n))
