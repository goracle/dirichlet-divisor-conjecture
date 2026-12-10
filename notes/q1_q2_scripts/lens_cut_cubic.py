import sys
sys.path.insert(0, "/home/claude/dirichlet-divisor-conjecture/cuberoot")
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
from math import isqrt
from mpmath import mp, mpf, sqrt
mp.dps=40
def cubic(n,node):
    w,h,a1,b1,c1,a2,b2,c2=node
    D=mpf(4*a1*b1*n); best=mpf(0)
    for u in (1,w):
        t=mpf(u+c1); q=t*t-D
        if q<=0: return None
        f3=3*D*t/q**mpf(2.5)
        best=max(best,abs(f3)/(2*a1*b1))
    return best*mpf(w)**3/6, min(w,h)
def run(n,Y,P):
    ws=WeightedSladkey(n)
    nn=n; x_max=isqrt(nn); y_min=nn//x_max
    x_min=min(ws.C1*ceil_cuberoot(2*nn), x_max)
    a2=1; x2=x_max; y2=y_min; c2=a2*x2+y2; a1=a2+1
    cs=[]
    while True:
        x4=isqrt(nn//a1)
        if x4<=x_min or x4>=x_max: break
        y4=nn//x4; c4=a1*x4+y4; x5=x4+1; y5=nn//x5; c5=a1*x5+y5
        w=a1*x2+y2-c5; h=a2*x5+y5-c2
        if x4>Y:
            st=[((w,h,a1,1,c5,a2,1,c2),0)]
            while st:
                nd,l=st.pop()
                m=min(nd[2]*nd[3],nd[5]*nd[6])
                if m>P:
                    r=cubic(n,nd)
                    if r: cs.append(r)
                    continue
                r=ws._sr_local(*nd,l)
                if not isinstance(r,int): st.append((r[1],l+1)); st.append((r[2],l+1))
        a2=a1; x2=x4; y2=y4; c2=c4; a1+=1
    return cs
for e,pe in [(13,0.2),(13,0.24),(15,0.2),(15,0.24)]:
    n=10**e; Y=round(n**(11/30)); P=round(n**pe)
    cs=run(n,Y,P); vals=sorted(float(c[0]) for c in cs)
    import statistics
    print(f"N=1e{e} P=N^{pe}: cut={len(vals)} cubic max={vals[-1]:.3g} median={statistics.median(vals):.3g} frac>1={sum(v>1 for v in vals)/len(vals):.3f}",flush=True)
# counterexample node
n=10**30
ws=WeightedSladkey(n)
