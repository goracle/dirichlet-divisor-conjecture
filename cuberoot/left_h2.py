import sys
from math import isqrt
from mpmath import mp, mpf, sqrt, floor
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
mp.dps=50
n=int(sys.argv[1]); W=WeightedSladkey(n); N=mpf(n)
fr=lambda x:x-floor(x)
def strips(w,h,a1,b1,c1,a2,b2,c2):
    if W.H(w,1,a1,b1,c1,a2,b2,c2)<=n: c2+=1;h-=1
    if h==0: return None
    if W.H(1,h,a1,b1,c1,a2,b2,c2)<=n: c1+=1;w-=1
    if w==0 or h==0: return None
    return w,h,c1,c2
x_max=isqrt(n);y_min=n//x_max;x_min=min(ceil_cuberoot(2*n),x_max)
a2=1;x2=x_max;y2=y_min;c2=a2*x2+y2;a1=2;st=[]
while True:
    x4=isqrt(n//a1)
    if x4<=x_min or x4>=x_max: break
    y4=n//x4;c4=a1*x4+y4;x5=x4+1;y5=n//x5;c5=a1*x5+y5
    st.append((a1*x2+y2-c5,a2*x5+y5-c2,a1,1,c5,a2,1,c2,None,'root'))
    a2=a1;x2=x4;y2=y4;c2=c4;a1+=1
R=dict(left=0,surv=0,viol=0,maxeta=mpf(0),maxkap_surv=mpf(0),gw_a=mpf(0),gw_b=mpf(0),
       gw_exact_neg_theta=mpf(0), minslack=mpf(99), pleq=0)
while st:
    w,h,a1,b1,c1,a2,b2,c2,th_par,kind=st.pop()
    if w<=0 or h<=0: continue
    r=strips(w,h,a1,b1,c1,a2,b2,c2)
    if r is None: continue
    w,h,c1,c2=r
    if w<=W.C2 or h<=W.C2: continue
    a3=a1+a2;b3=b1+b2;p=a1*b1;q=a2*b2;K=a1*b2+a2*b1;D=a3*b3
    T=(K+2*p)*sqrt(N/D); S=2*sqrt(D*N); kap=mpf(D)**1.5/sqrt(N); th=fr(T)
    u4=isqrt(((K+2*p)**2*n)//D)-c1
    ok=True
    if u4<=0 or u4>=w: ok=False
    else:
        v4=W.Vfloor(u4,a1,b1,c1,a2,b2,c2);u5=u4+1;v5=W.Vfloor(u5,a1,b1,c1,a2,b2,c2)
        if v4<=0 or v5<=0: ok=False
        else:
            v6=u4+v4;u7=u5+v5
            if u7>=w or v6>=h: ok=False
    if ok:
        t0=T-th; f=lambda t:(K*t-sqrt(t*t-4*p*N))/(2*p)
        Em=f(t0)+t0-S; fl_=fr(f(t0)); g=h+c2-K*sqrt(N/p); e1=c1+1-2*sqrt(p*N)
        Yp=K*sqrt(N/p)+2*sqrt(p*N)-S
        R['hv6err']=max(R.get('hv6err',mpf(0)),abs((h-v6)-(g+Yp+e1-1-Em+fl_)))
    if kind=='left' and th_par is not None:
        R['left']+=1
        gw=w+c1-K*sqrt(N/q)
        R['gw_exact_neg_theta']=max(R['gw_exact_neg_theta'],abs(gw+th_par))
        R['gw_a']=max(R['gw_a'],abs(gw-(th_par-1)))
        Q=(K+2*q)*sqrt(N/D); zeta=Q-2*sqrt(q*N)
        Phi=S-K*sqrt(N/q)-2*sqrt(q*N); eta=-Phi/zeta-1
        if p<=q: R['maxeta']=max(R['maxeta'],abs(eta))
        else: R['pleq']+=1
        if ok:
            R['surv']+=1
            Y=K*sqrt(N/q)-T
            A=K*sqrt(D);B=(K+2*p)*sqrt(q)
            R['maxexacterr']=max(R.get('maxexacterr',mpf(0)),abs(Y-sqrt(N)*(K+p)/((A+B)*sqrt(q*D))))
            R['maxYratio']=max(R.get('maxYratio',mpf(0)),Y*2*q*sqrt(D)/sqrt(N))
            R['minY']=min(R.get('minY',mpf(99)),Y)
            R['wu7err']=max(R.get('wu7err',mpf(0)),abs((w-u7)-(Y-v5-1-th_par+th)))
            R['max_q_sqrtD_over_sqrtn']=max(R.get('max_q_sqrtD_over_sqrtn',mpf(0)),q*sqrt(D)/sqrt(N))
            R['maxkap_surv']=max(R['maxkap_surv'],kap)
            # necessary condition: (2+eta) zeta > v5+1-g_w-theta   [theta of THIS node]
            lhs=(2+eta)*zeta; rhs=v5+1-gw-th
            R['minslack']=min(R['minslack'],lhs-rhs)
            if lhs<=rhs: R['viol']+=1
    if not ok: continue
    v6=u4+v4;u7=u5+v5
    st.append((u4,h-v6,a1,b1,c1,a3,b3,c1+c2+v6,th,'left'))
    st.append((w-u7,v5,a3,b3,c1+c2+u7,a2,b2,c2,th,'right'))
for k,v in R.items(): print(k,float(v) if not isinstance(v,int) else v)
