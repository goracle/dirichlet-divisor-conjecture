import math,sys
from enum_lens import step, ceil_cuberoot
from math import isqrt
def counts(n,Y,lams,C2=10,C1=1):
    x_max=isqrt(n); y_min=n//x_max; x_min=min(C1*ceil_cuberoot(2*n),x_max)
    cr=n**(1/3.); thr=[l*cr for l in lams]
    cnt=[0]*len(lams); total=0
    a2=1; x2=x_max; y2=y_min; c2=a2*x2+y2; a1=a2+1
    while True:
        x4=isqrt(n//a1)
        if x4<=x_min or x4>=x_max: break
        y4=n//x4; c4=a1*x4+y4; x5=x4+1; y5=n//x5; c5=a1*x5+y5
        w=a1*x2+y2-c5; h=a2*x5+y5-c2
        if x4>Y:
            st=[(w,h,a1,1,c5,a2,1,c2)]
            while st:
                nd=st.pop(); kind,ch=step(n,*nd,C2); total+=1
                pm=max(nd[2]*nd[3],nd[5]*nd[6])
                for i,t in enumerate(thr):
                    if pm>=t: cnt[i]+=1
                for c in ch: st.append(c)
        a2=a1; x2=x4; y2=y4; c2=c4; a1+=1
    return cnt,total
lams=[0.05,0.1,0.15,0.2,0.25,0.3]
print("#nodes with max(ab) >= lambda * n^(1/3)   -- is this N-independent?")
print("  %-6s %-9s %s"%("N","total",("".join("l=%-8.2f"%l for l in lams))))
for e in [int(a) for a in sys.argv[1:]] or [9,11,13,15]:
    n=10**e; Y=round(n**(11/30))
    c,t=counts(n,Y,lams)
    print("  1e%-4d %-9d %s"%(e,t,"".join("%-10d"%x for x in c)),flush=True)
