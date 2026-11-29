import sys
from math import isqrt
from mpmath import mp, mpf, sqrt, floor
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
mp.dps = 50
n = int(sys.argv[1]); N = mpf(n); W = WeightedSladkey(n); C2=10
def fcur(t,p,K): return (K*t - sqrt(t*t-4*p*N))/(2*p)
R = dict(gerrL=0, gerrR=0, maxe1L=0, maxe2R=0, maxe1L_k=0, maxe2R_k=0, strips_ge2_L=0, strips_ge2_R=0,
         e0L=0, e0R=0, gN0L=1e9, gwN0R=1e9, nL=0, nR=0, rootg=1e9, roote=0, maxEp=0)
def process(node, side, par):
    w,h,a1,b1,c1,a2,b2,c2 = node
    if w==0 or h==0: return []
    K=a1*b2+b1*a2; p=a1*b1; q=a2*b2; D=(a1+a2)*(b1+b2)
    e1pre=c1+1-2*sqrt(p*N); e2pre=c2+1-2*sqrt(q*N)
    if W.H(w,1,a1,b1,c1,a2,b2,c2) <= n: c2+=1; h-=1
    if h==0: return []
    if W.H(1,h,a1,b1,c1,a2,b2,c2) <= n: c1+=1; w-=1
    if w==0 or h==0: return []
    e1=c1+1-2*sqrt(p*N); e2=c2+1-2*sqrt(q*N)
    g=h+c2-K*sqrt(N/p); gw=w+c1-K*sqrt(N/q)
    kap=mpf(D)**mpf(1.5)/sqrt(N)
    if side=='root':
        R['rootg']=min(R['rootg'],float(g)); R['roote']=max(R['roote'],float(e1))
        st=dict(e0=e1pre, e0kind='root')
    elif side=='L':
        R['nL']+=1
        gp,e1p,stp=par
        R['gerrL']=max(R['gerrL'],float(abs(g-(gp+e1p-1))))
        st=stp
        if stp is None: st=dict(e0=e1pre)
        R['maxe1L']=max(R['maxe1L'],float(e1))
        if kap<=0.48: R['maxe1L_k']=max(R['maxe1L_k'],float(e1))
        R['strips_ge2_L']=max(R['strips_ge2_L'],float(e1-st['e0']))
    else:
        R['nR']+=1
        gwp,e2p,stp=par
        R['gerrR']=max(R['gerrR'],float(abs(gw-(gwp+e2p-1))))
        st=stp if stp is not None else dict(e0=e2pre)
        R['maxe2R']=max(R['maxe2R'],float(e2))
        if kap<=0.48: R['maxe2R_k']=max(R['maxe2R_k'],float(e2))
        R['strips_ge2_R']=max(R['strips_ge2_R'],float(e2-st['e0']))
    if w<=C2 or h<=C2: return []
    a3=a1+a2;b3=b1+b2
    u4=isqrt(((K+2*p)**2*n)//(a3*b3))-c1
    if u4<=0 or u4>=w: return []
    v4=W.Vfloor(u4,a1,b1,c1,a2,b2,c2);u5=u4+1;v5=W.Vfloor(u5,a1,b1,c1,a2,b2,c2)
    if v4<=0 or v5<=0: return []
    v6=u4+v4;u7=u5+v5
    if u7>=w or v6>=h: return []
    # children; spine state: left child continues left-spine state only if node itself is a left child
    stL = st if side=='L' else None
    stR = st if side=='R' else None
    # N0 stats
    if side!='L':
        pass
    ch1=(u4,h-v6,a1,b1,c1,a3,b3,c1+c2+v6); ch2=(w-u7,v5,a3,b3,c1+c2+u7,a2,b2,c2)
    return [(ch1,'L',(g,e1,stL)),(ch2,'R',(gw,e2,stR))]
x_max=isqrt(n); y_min=n//x_max; x_min=min(ceil_cuberoot(2*n),x_max)
a2=1;x2=x_max;y2=y_min;c2=a2*x2+y2;a1=2;roots=[]
while True:
    x4=isqrt(n//a1)
    if x4<=x_min or x4>=x_max: break
    y4=n//x4;c4=a1*x4+y4;x5=x4+1;y5=n//x5;c5=a1*x5+y5
    roots.append(((a1*x2+y2-c5,a2*x5+y5-c2,a1,1,c5,a2,1,c2)));a2=a1;x2=x4;y2=y4;c2=c4;a1+=1
st=[(r,'root',None) for r in roots]
while st:
    node,side,par=st.pop(); st.extend(process(node,side,par))
print(n,R)
