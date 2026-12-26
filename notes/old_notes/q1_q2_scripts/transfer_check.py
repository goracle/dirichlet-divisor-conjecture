#!/usr/bin/env python3
"""
Drive the ACTUAL weighted-Sladkey recursion (cuberoot/weighted_sladkey.py) with the
m>P frontier cutoff, to test the partial-Riesz <-> low-forest transfer on the real
geometry (not the idealized mediant tree).

For each top region we run a cutoff recursion:
 - node products p=a1*b1, q=a2*b2, m=min(p,q);
 - if m>P: CUT -- evaluate the node's exact contribution with the original (uncut) SR,
   add to cut_total, count it, do NOT descend (prefix-closed high side);
 - else: process with _sr_local; a branch node adds its local term and pushes children
   (counted as a low branch node); a terminal/fallback node is a low leaf.

Checks:
 (1) EXACT PARTITION: low_total + cut_total == full (uncut) SR total for every region,
     and the grand total == hoying_sqrt(n). (exact-once coverage, no drop/double-count)
 (2) low branch-node count vs the spine-charge bound C * n^{1/6} sqrt(P) log P.
 (3) injection: sum over low fallback leaves of 1/sqrt(m) vs 4 sqrt(P)(1+(1/2)log P),
     and that every low leaf has m<=P (prefix-antichain into pairs(P)).
"""
import sys, math, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "dirichlet-divisor-conjecture", "cuberoot"))
sys.path.insert(0, "/home/claude/dirichlet-divisor-conjecture/cuberoot")
from weighted_sladkey import WeightedSladkey, hoying_sqrt
from math import isqrt

def cutoff_region(ws, root, P, acc):
    """Iterative post-order over one top region with the m>P cutoff.
       Returns the region's exact total; updates acc counters."""
    tasks=[("visit",root,0)]; values=[]
    while tasks:
        kind,payload,level=tasks.pop()
        if kind=="visit":
            w,h,a1,b1,c1,a2,b2,c2=payload
            p=a1*b1; q=a2*b2; m=min(p,q)
            if m>P:
                # CUT: exact contribution via original uncut SR, no descent
                val=ws._SR_orig(w,h,a1,b1,c1,a2,b2,c2,level)
                acc['cut_nodes']+=1; acc['cut_total']+=val
                values.append(val); continue
            res=ws._sr_local(w,h,a1,b1,c1,a2,b2,c2,level)
            if isinstance(res,int):
                acc['low_leaves']+=1
                acc['low_inv_sqrt_m']+=1.0/math.sqrt(m)
                acc['low_leaf_m_le_P'] = acc['low_leaf_m_le_P'] and (m<=P)
                acc['low_total']+=res
                values.append(res)
            else:
                local,ch1,ch2=res
                acc['low_branch']+=1; acc['low_total']+=local
                tasks.append(("combine",local,level))
                tasks.append(("visit",ch2,level+1))
                tasks.append(("visit",ch1,level+1))
        else:
            v2=values.pop(); v1=values.pop(); values.append(payload+v1+v2)
    return values[0]

def run(n, P):
    ws=WeightedSladkey(n)
    ws._SR_orig=ws.SR  # keep uncut SR for cut-node evaluation
    # mirror weighted_half_region but route SR through the cutoff
    acc=dict(low_branch=0,low_leaves=0,cut_nodes=0,low_total=0,cut_total=0,
             low_inv_sqrt_m=0.0,low_leaf_m_le_P=True, sr_total=0)
    nn=n; x_max=isqrt(nn); y_min=nn//x_max
    from weighted_sladkey import ceil_cuberoot
    x_min=min(ws.C1*ceil_cuberoot(2*nn), x_max)
    total=ws.weighted_S1(x_min)+ws.weighted_S2(x_min,x_max,y_min)
    a2=1; x2=x_max; y2=y_min; c2=a2*x2+y2; a1=a2+1
    while True:
        x4=isqrt(nn//a1)
        if x4<=x_min or x4>=x_max: break
        y4=nn//x4; c4=a1*x4+y4; x5=x4+1; y5=nn//x5; c5=a1*x5+y5
        total+=ws.weighted_top_M(x_min,c2,a2,c4,c5,x5)
        w=a1*x2+y2-c5; h=a2*x5+y5-c2
        root=(w,h,a1,1,c5,a2,1,c2)
        reg_cut = cutoff_region(ws, root, P, acc)       # low+cut, routed
        reg_full = ws._SR_orig(*root, 0)                # uncut reference
        assert reg_cut==reg_full, (n,P,a1,a2,reg_cut,reg_full)
        total+=reg_cut
        a2=a1; x2=x4; y2=y4; c2=c4; a1+=1
    total+=ws.weighted_S3(x_min,x2,a2,y2)
    half=total
    sq=x_max*x_max*(nn+1)-(x_max*(x_max+1)//2)**2
    A=2*half-sq
    return A, acc

if __name__=="__main__":
    print("Transfer check on the REAL weighted-Sladkey recursion (A_n = Hoying sum),")
    print("at the 3/10 balance frontier P = round(n^{4/15}):\n")
    ts=[1000,2154,4642,10000,21544]   # n = 1e9,1e10,1e11,1e12,1e13
    data=[]
    allok=True
    for t in ts:
        n=t**3; P=max(2,round(n**(4/15)))
        A,acc=run(n,P); ref=hoying_sqrt(n)
        ok_exact=(A==ref); allok&=ok_exact
        bound_branch=4*(n**(1/6))*math.sqrt(P)*(1+0.5*math.log(P))
        bound_inv=4*math.sqrt(P)*(1+0.5*math.log(P))
        data.append((n,P,acc['low_branch'],acc['cut_nodes']))
        print(f" t={t:>6} n={n:.2e} P={P:>5}: exact={ok_exact}  low_branch={acc['low_branch']:>6} "
              f"cut={acc['cut_nodes']:>6} leaves={acc['low_leaves']:>5} "
              f"| branch<=bound:{acc['low_branch']<=bound_branch} "
              f"inv_sqrt_m={acc['low_inv_sqrt_m']:.1f}<={bound_inv:.0f}:{acc['low_inv_sqrt_m']<=bound_inv} "
              f"m<=P:{acc['low_leaf_m_le_P']}")
    print(f"\n all exact partitions hold: {allok}")
    # fit exponent of low_branch vs n  (expect ~3/10=0.30 at P=n^{4/15})
    import numpy as np
    ns=np.array([d[0] for d in data],float); lb=np.array([d[2] for d in data],float)
    cut=np.array([d[3] for d in data],float)
    e_lb=np.polyfit(np.log(ns),np.log(lb),1)[0]
    e_cut=np.polyfit(np.log(ns),np.log(cut),1)[0]
    print(f" fitted exponent of low_branch vs n = {e_lb:.3f}  (target 3/10 = 0.300)")
    print(f" fitted exponent of cut_nodes vs n  = {e_cut:.3f}")
    print(f" (low branch count ~ n^{{{e_lb:.2f}}} on the real recursion => low side ~ N^{{3/10}}.)")
