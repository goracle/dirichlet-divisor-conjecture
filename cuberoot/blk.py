import sys
from math import isqrt
from mpmath import mp, mpf, sqrt, floor
from weighted_sladkey import WeightedSladkey
mp.dps = 60
n = int(sys.argv[1]); N = mpf(n)
W = WeightedSladkey(n)
C2 = 10
def fcur(t,p,K): return (K*t - sqrt(t*t-4*p*N))/(2*p)
stats = dict(L=0,R=0,Lsurv=0,Rsurv=0)
mx = dict(Lk=0,Rk=0,Rk_bound_slack=1e9, Lk_slack=1e9)
minY = 1e9; minYR = 1e9; maxerr=0; bad=0
stack=[((None),)]
def process(node, side, par):
    """returns (children list) ; checks"""
    global minY, minYR, maxerr, bad
    w,h,a1,b1,c1,a2,b2,c2 = node
    if w==0 or h==0: return []
    if W.H(w,1,a1,b1,c1,a2,b2,c2) <= n: c2+=1; h-=1
    if h==0: return []
    if W.H(1,h,a1,b1,c1,a2,b2,c2) <= n: c1+=1; w-=1
    if w==0 or h==0 or w<=C2 or h<=C2: return []
    a3=a1+a2; b3=b1+b2; K=a1*b2+b1*a2; p=a1*b1; q=a2*b2; D=a3*b3
    u4 = isqrt(((K+2*p)**2*n)//D) - c1
    if u4<=0 or u4>=w: return []
    v4=W.Vfloor(u4,a1,b1,c1,a2,b2,c2); u5=u4+1; v5=W.Vfloor(u5,a1,b1,c1,a2,b2,c2)
    if v4<=0 or v5<=0: return []
    v6=u4+v4; u7=u5+v5
    if u7>=w or v6>=h: return []
    # survivor: checks
    T=(K+2*p)*sqrt(N/D); Q=(K+2*q)*sqrt(N/D); S=T+Q
    th=T-floor(T); t0=floor(T); t5=t0+1
    f0=fcur(t0,p,K); f5=fcur(t5,p,K)
    Em=t0+f0-S; Ep=t5+f5-S; fr=f5-floor(f5)
    kap=D**mpf(1.5)/sqrt(N)
    if side=='L':
        stats['Lsurv']+=1
        Y=K*sqrt(N/q)-T
        minY=min(minY,float(Y))
        bnd=mpf(D)/(4*q)
        mx['Lk']=max(mx['Lk'],float(kap)); mx['Lk_slack']=min(mx['Lk_slack'],float(bnd-kap))
        if not (Y>2 and kap<bnd): bad+=1
        # identity w-u7
        gw=w+c1-K*sqrt(N/q)
        err=abs((w-u7)-(Y-v5-1+gw+th)); maxerr=max(maxerr,float(err))
    if side=='R':
        stats['Rsurv']+=1
        YR=K*sqrt(N/p)-Q; zT=T-2*sqrt(p*N)
        g=h+c2-K*sqrt(N/p)
        err=abs((h-v6)-(YR-u4-th+g-Em+(f0-floor(f0)))); maxerr=max(maxerr,float(err))
        # parent-derived g
        thp,Epp,frp=par
        err2=abs(g-(thp-1+Epp-frp)); maxerr=max(maxerr,float(err2))
        minYR=min(minYR,float(YR+zT))
        r=mpf(D)/p; bnd=r/4+sqrt(r)/8
        mx['Rk']=max(mx['Rk'],float(kap)); mx['Rk_slack']=min(mx.get('Rk_slack',1e9),float(bnd-kap))
        if not (YR+zT>2 and kap<bnd): bad+=1
    ch1=(u4,h-v6,a1,b1,c1,a3,b3,c1+c2+v6)
    ch2=(w-u7,v5,a3,b3,c1+c2+u7,a2,b2,c2)
    return [(ch1,'L',None),(ch2,'R',(th,Ep,fr))]
def run():
    # top-level roots: replicate weighted_half_region loop to get roots
    from math import isqrt
    x_max=isqrt(n); y_min=n//x_max
    from weighted_sladkey import ceil_cuberoot
    x_min=min(ceil_cuberoot(2*n),x_max)
    a2=1;x2=x_max;y2=y_min;c2=a2*x2+y2;a1=a2+1
    roots=[]
    while True:
        x4=isqrt(n//a1)
        if x4<=x_min or x4>=x_max: break
        y4=n//x4;c4=a1*x4+y4;x5=x4+1;y5=n//x5;c5=a1*x5+y5
        w=a1*x2+y2-c5;h=a2*x5+y5-c2
        roots.append((w,h,a1,1,c5,a2,1,c2))
        a2=a1;x2=x4;y2=y4;c2=c4;a1+=1
    st=[(r,'root',None) for r in roots]
    while st:
        node,side,par=st.pop()
        st.extend(process(node,side,par))
run()
print(n,stats,mx,'minY(left)',minY,'min YR+zT',minYR,'maxerr',maxerr,'violations',bad)
