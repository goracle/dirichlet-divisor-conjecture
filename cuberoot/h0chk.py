import sys
from math import isqrt
from mpmath import mp, mpf, sqrt, floor
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
mp.dps = 50
n = int(sys.argv[1]); KM=float(sys.argv[2]); N=mpf(n); W=WeightedSladkey(n); C2=10
def fcur(t,p,K): return (K*t - sqrt(t*t-4*p*N))/(2*p)
R=dict(nodes=0,dead=0,minL4=1e18,minL5=1e18,minR4=1e18,minR5=1e18,minz=1e18,minzeta=1e18,minsize=1e18,muviol=0,maxE=0)
def process(node,side):
    w,h,a1,b1,c1,a2,b2,c2=node
    if w==0 or h==0: return None
    K=a1*b2+b1*a2;p=a1*b1;q=a2*b2;D=(a1+a2)*(b1+b2)
    kap=mpf(D)**mpf(1.5)/sqrt(N)
    if kap>KM: return []
    R['nodes']+=1
    if W.H(w,1,a1,b1,c1,a2,b2,c2)<=n: c2+=1;h-=1
    if W.H(1,h,a1,b1,c1,a2,b2,c2)<=n and h>0: c1+=1;w-=1
    R['minsize']=min(R['minsize'],min(w,h))
    if w<=C2 or h<=C2: R['dead']+=1; return []
    a3=a1+a2;b3=b1+b2
    u4=isqrt(((K+2*p)**2*n)//D)-c1
    ok=True
    if u4<=0 or u4>=w: R['dead']+=1;return []
    v4=W.Vfloor(u4,a1,b1,c1,a2,b2,c2);u5=u4+1;v5=W.Vfloor(u5,a1,b1,c1,a2,b2,c2)
    if v4<=0 or v5<=0: R['dead']+=1;return []
    v6=u4+v4;u7=u5+v5
    if u7>=w or v6>=h: R['dead']+=1;return []
    T=(K+2*p)*sqrt(N/D);Q=(K+2*q)*sqrt(N/D);S=T+Q
    th=T-floor(T);t0=floor(T);f0=fcur(t0,p,K);f5=fcur(t0+1,p,K)
    Em=t0+f0-S;Ep=t0+1+f5-S;R['maxE']=max(R['maxE'],float(Em),float(Ep))
    zT=T-2*sqrt(p*N); R['minz']=min(R['minz'],float(zT*4*kap))   # expect >=~1
    zeta=Q-2*sqrt(q*N); R['minzeta']=min(R['minzeta'],float(zeta*4*kap))
    mw=sqrt(N/q)/(K+sqrt(K*K-1)); mh=sqrt(N/p)/(K+sqrt(K*K-1))
    if side=='L':
        R['minL4']=min(R['minL4'],float((w-u7)-(1/(4*kap)-3-kap)))
        R['minL5']=min(R['minL5'],float((h-v6)-(mpf('0.455')*mh-4-Em)))
    else:
        mu=sqrt(N/q)/(K+2*q+2*sqrt(q*D))
        if mu<mw/mpf('4.1'): R['muviol']+=1
        YR=K*sqrt(N/p)-Q
        R['minR5']=min(R['minR5'],float((h-v6)-(1/(4*kap)-3-Em)))
        R['minR4']=min(R['minR4'],float((w-u7)-(mw*(mpf(1)/mpf('4.1')-mpf(1)/40)-3.4)))
    return [((u4,h-v6,a1,b1,c1,a3,b3,c1+c2+v6),'L'),((w-u7,v5,a3,b3,c1+c2+u7,a2,b2,c2),'R')]
x_max=isqrt(n);y_min=n//x_max;x_min=min(ceil_cuberoot(2*n),x_max)
a2=1;x2=x_max;y2=y_min;c2=a2*x2+y2;a1=2;st=[]
while True:
    x4=isqrt(n//a1)
    if x4<=x_min or x4>=x_max: break
    y4=n//x4;c4=a1*x4+y4;x5=x4+1;y5=n//x5;c5=a1*x5+y5
    st.append(((a1*x2+y2-c5,a2*x5+y5-c2,a1,1,c5,a2,1,c2),'R'));a2=a1;x2=x4;y2=y4;c2=c4;a1+=1
while st:
    nd,s=st.pop(); r=process(nd,s)
    if r: st.extend(r)
print(n,KM,R)
