import sys, math
sys.path.insert(0, "/home/claude/dirichlet-divisor-conjecture/cuberoot")
sys.path.insert(0, "/home/claude/dirichlet-divisor-conjecture/notes/q1_q2_scripts")
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
from transfer_check import cutoff_region
from math import isqrt
def run(n,P,Y):
    ws=WeightedSladkey(n); ws._SR_orig=ws.SR
    stats={'lens':[0,0,0],'nonlens':[0,0,0]}  # regions, cut_nodes, cut_total
    nn=n; x_max=isqrt(nn); y_min=nn//x_max
    x_min=min(ws.C1*ceil_cuberoot(2*nn), x_max)
    a2=1; x2=x_max; y2=y_min; c2=a2*x2+y2; a1=a2+1
    while True:
        x4=isqrt(nn//a1)
        if x4<=x_min or x4>=x_max: break
        y4=nn//x4; c4=a1*x4+y4; x5=x4+1; y5=nn//x5; c5=a1*x5+y5
        w=a1*x2+y2-c5; h=a2*x5+y5-c2
        root=(w,h,a1,1,c5,a2,1,c2)
        acc=dict(low_branch=0,low_leaves=0,cut_nodes=0,low_total=0,cut_total=0,low_inv_sqrt_m=0.0,low_leaf_m_le_P=True)
        cutoff_region(ws,root,P,acc)
        key='lens' if x4>Y else 'nonlens'
        s=stats[key]; s[0]+=1; s[1]+=acc['cut_nodes']; s[2]+=acc['cut_total']
        a2=a1; x2=x4; y2=y4; c2=c4; a1+=1
    return x_min,x_max,stats
for t in [1000,2154,4642,10000]:
    n=t**3; P=round(n**(4/15)); Y=round(n**(11/30))
    x_min,x_max,st=run(n,P,Y)
    print(f"n={n:.1e} P={P} Y={Y} x_min={x_min} x_max={x_max} lens(regions,cut_nodes,cut_total)={st['lens']} nonlens={st['nonlens']}")
