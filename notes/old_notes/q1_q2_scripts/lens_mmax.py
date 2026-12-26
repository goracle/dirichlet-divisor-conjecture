import sys
sys.path.insert(0, "/home/claude/dirichlet-divisor-conjecture/cuberoot")
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
from math import isqrt
def run(n,Y,P):
    ws=WeightedSladkey(n)
    nn=n; x_max=isqrt(nn); y_min=nn//x_max
    x_min=min(ws.C1*ceil_cuberoot(2*nn), x_max)
    a2=1; x2=x_max; y2=y_min; c2=a2*x2+y2; a1=a2+1
    mmax_branch=0; nodes=0; hi_branch=0
    while True:
        x4=isqrt(nn//a1)
        if x4<=x_min or x4>=x_max: break
        y4=nn//x4; c4=a1*x4+y4; x5=x4+1; y5=nn//x5; c5=a1*x5+y5
        w=a1*x2+y2-c5; h=a2*x5+y5-c2
        if x4>Y:
            st=[((w,h,a1,1,c5,a2,1,c2),0)]
            while st:
                node,lv=st.pop(); nodes+=1
                res=ws._sr_local(*node,lv)
                if not isinstance(res,int):
                    m=min(node[2]*node[3],node[5]*node[6])
                    mmax_branch=max(mmax_branch,m)
                    if m>P: hi_branch+=1
                    _,c1_,c2_=res; st.append((c1_,lv+1)); st.append((c2_,lv+1))
        a2=a1; x2=x4; y2=y4; c2=c4; a1+=1
    return nodes,mmax_branch,hi_branch
for e in [int(a) for a in sys.argv[1:]]:
    n=10**e; P=round(n**(4/15)); Y=round(n**(11/30))
    nodes,mm,hb=run(n,Y,P)
    print(f"N=1e{e} P={P} lens_nodes={nodes} nodes/N^0.3={nodes/n**0.3:.2f} max_m_branch={mm} ratio={mm/P:.2f} high_branch_nodes={hb}")
