import sys, math
sys.path.insert(0, "/home/claude/dirichlet-divisor-conjecture/cuberoot")
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
from math import isqrt
from collections import Counter
def run(n,Y,P):
    ws=WeightedSladkey(n)
    nn=n; x_max=isqrt(nn); y_min=nn//x_max
    x_min=min(ws.C1*ceil_cuberoot(2*nn), x_max)
    a2=1; x2=x_max; y2=y_min; c2=a2*x2+y2; a1=a2+1
    band=Counter(); bySlope=Counter()
    Q=n/Y**2
    while True:
        x4=isqrt(nn//a1)
        if x4<=x_min or x4>=x_max: break
        y4=nn//x4; c4=a1*x4+y4; x5=x4+1; y5=nn//x5; c5=a1*x5+y5
        w=a1*x2+y2-c5; h=a2*x5+y5-c2
        if x4>Y:
            st=[((w,h,a1,1,c5,a2,1,c2),0)]
            sb=int(math.log2(max(1,a1/Q*16)))  # slope band relative to Q
            while st:
                node,lv=st.pop()
                res=ws._sr_local(*node,lv)
                if not isinstance(res,int):
                    m=min(node[2]*node[3],node[5]*node[6])
                    band[int(math.floor(math.log2(m/P)))]+=1
                    bySlope[sb]+=1
                    _,c1_,c2_=res; st.append((c1_,lv+1)); st.append((c2_,lv+1))
        a2=a1; x2=x4; y2=y4; c2=c4; a1+=1
    return band,bySlope
for e in [12,14]:
    n=10**e; P=round(n**(4/15)); Y=round(n**(11/30))
    b,s=run(n,Y,P)
    print(f"N=1e{e}: branch nodes by log2(m/P):",sorted(b.items()))
    print("   by log2(16*a1/Q) root-slope band:",sorted(s.items()))
