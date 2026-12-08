#!/usr/bin/env python3
"""Does terminating low spines at the certified fallback D<=0.62 t (n=t^3), in
addition to the m<=P frontier, recover the spine-charge rate n^{3/10}?
If yes, the n^{3/10} low side is the SURVIVAL-pruned correction forest, and the
transfer obligation is precisely: show the smoothed correction's low traversal
terminates at D<=0.62t (not at the full recursion's natural leaves)."""
import sys, math
sys.path.insert(0,"/home/claude/dirichlet-divisor-conjecture/cuberoot")
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
from math import isqrt
import numpy as np

def low_branch(n, P, use_Dcut):
    ws=WeightedSladkey(n); nn=n; t=round(n**(1/3))
    Dcap=0.62*t
    x_max=isqrt(nn); y_min=nn//x_max
    x_min=min(ws.C1*ceil_cuberoot(2*nn),x_max)
    a2=1;x2=x_max;y2=y_min;c2=a2*x2+y2;a1=a2+1
    lb=0
    while True:
        x4=isqrt(nn//a1)
        if x4<=x_min or x4>=x_max: break
        y4=nn//x4;c4=a1*x4+y4;x5=x4+1;y5=nn//x5;c5=a1*x5+y5
        tasks=[(a1*x2+y2-c5, a2*x5+y5-c2, a1,1,c5, a2,1,c2, 0)]
        while tasks:
            w,h,A1,B1,C1_,A2,B2,C2_,lv=tasks.pop()
            m=min(A1*B1,A2*B2); D=(A1+A2)*(B1+B2)
            if m>P: continue
            if use_Dcut and D>Dcap: continue       # survival fallback terminates the spine
            res=ws._sr_local(w,h,A1,B1,C1_,A2,B2,C2_,lv)
            if isinstance(res,int): pass
            else:
                _,ch1,ch2=res; lb+=1
                tasks.append(ch2+(lv+1,)); tasks.append(ch1+(lv+1,))
        a2=a1;x2=x4;y2=y4;c2=c4;a1+=1
    return lb

ts=[1000,2154,4642,10000,21544,46416]; ns=[t**3 for t in ts]
print(f"{'n':>10} {'P=n^4/15':>9} {'low_br (m-cut only)':>20} {'low_br (m-cut & D<=0.62t)':>26}")
A=[];B=[]
for n in ns:
    P=max(2,round(n**(4/15)))
    b0=low_branch(n,P,False); b1=low_branch(n,P,True)
    A.append(b0); B.append(b1)
    print(f"{n:>10.1e} {P:>9} {b0:>20} {b1:>26}")
ns=np.array(ns,float)
eA=np.polyfit(np.log(ns),np.log(A),1)[0]; eA3=np.polyfit(np.log(ns[-3:]),np.log(np.array(A[-3:],float)),1)[0]
eB=np.polyfit(np.log(ns),np.log(B),1)[0]; eB3=np.polyfit(np.log(ns[-3:]),np.log(np.array(B[-3:],float)),1)[0]
print(f"\n m-cut only:        exponent all={eA:.3f} last3={eA3:.3f}")
print(f" m-cut & D<=0.62t:  exponent all={eB:.3f} last3={eB3:.3f}   (spine target 3/10=0.300)")
