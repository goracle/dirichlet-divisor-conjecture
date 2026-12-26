#!/usr/bin/env python3
"""Measure exponents of the actual weighted-Sladkey recursion to interpret the
low-branch growth: (a) total uncut SR node count; (b) low-branch count with the
m>P cutoff; (c) the same but cutting the WHOLE recursion (every region) vs only
the m<=P regions.  Clarifies whether low ~ n^{3/10} or faster, and whether the
discrepancy is the full-recursion-vs-correction distinction."""
import sys, math, os
sys.path.insert(0,"/home/claude/dirichlet-divisor-conjecture/cuberoot")
from weighted_sladkey import WeightedSladkey, hoying_sqrt
import numpy as np

def total_nodes(n):
    ws=WeightedSladkey(n); ws.weighted_half_region(); return ws.stats.sr_nodes

def low_branch_count(n, P):
    """Count m<=P branch nodes over the full recursion, cutting at m>P (no descend)."""
    ws=WeightedSladkey(n)
    from math import isqrt
    from weighted_sladkey import ceil_cuberoot
    nn=n; x_max=isqrt(nn); y_min=nn//x_max
    x_min=min(ws.C1*ceil_cuberoot(2*nn),x_max)
    a2=1;x2=x_max;y2=y_min;c2=a2*x2+y2;a1=a2+1
    low_branch=0; low_leaves=0; cut=0
    while True:
        x4=isqrt(nn//a1)
        if x4<=x_min or x4>=x_max: break
        y4=nn//x4;c4=a1*x4+y4;x5=x4+1;y5=nn//x5;c5=a1*x5+y5
        w=a1*x2+y2-c5;h=a2*x5+y5-c2
        tasks=[(w,h,a1,1,c5,a2,1,c2,0)]
        while tasks:
            w_,h_,A1,B1,C1_,A2,B2,C2_,lv=tasks.pop()
            m=min(A1*B1,A2*B2)
            if m>P: cut+=1; continue
            res=ws._sr_local(w_,h_,A1,B1,C1_,A2,B2,C2_,lv)
            if isinstance(res,int): low_leaves+=1
            else:
                _,ch1,ch2=res; low_branch+=1
                tasks.append(ch2+(lv+1,)); tasks.append(ch1+(lv+1,))
        a2=a1;x2=x4;y2=y4;c2=c4;a1+=1
    return low_branch, low_leaves, cut

ts=[1000,2154,4642,10000,21544,46416]   # n=1e9..1e14
ns=[t**3 for t in ts]
print(f"{'n':>10} {'tot_nodes':>10} {'low_br(P=n^4/15)':>16} {'cut':>8}")
TOT=[]; LB=[]
for n in ns:
    tot=total_nodes(n)
    P=max(2,round(n**(4/15)))
    lb,ll,cut=low_branch_count(n,P)
    TOT.append(tot); LB.append(lb)
    print(f"{n:>10.2e} {tot:>10} {lb:>16} {cut:>8}")
ns=np.array(ns,float)
e_tot=np.polyfit(np.log(ns),np.log(TOT),1)[0]
e_lb =np.polyfit(np.log(ns),np.log(LB),1)[0]
# last-3-point local slopes
e_tot3=np.polyfit(np.log(ns[-3:]),np.log(np.array(TOT[-3:],float)),1)[0]
e_lb3 =np.polyfit(np.log(ns[-3:]),np.log(np.array(LB[-3:],float)),1)[0]
print(f"\n total uncut node exponent: all={e_tot:.3f} last3={e_tot3:.3f}  (plain Sladkey ~1/3=0.333)")
print(f" low-branch exponent (P=n^4/15): all={e_lb:.3f} last3={e_lb3:.3f}  (spine target 3/10=0.300)")
print(f" NOTE: if low-branch exponent > total exponent, the cut-full-recursion low side is")
print(f"       NOT the spine-charge object; the 3/10 low side is the smoothed-correction forest.")
