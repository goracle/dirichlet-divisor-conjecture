import sys
from math import isqrt
from mpmath import mp, mpf, sqrt, floor
from weighted_sladkey import WeightedSladkey
mp.dps=50
n=int(sys.argv[1]) if len(sys.argv)>1 else 10**12+7
W=WeightedSladkey(n); N=mpf(n)
def fr(x): return x-floor(x)
stats=dict(nodes=0,maxerr=mpf(0),violE=0,max_e2pre=-9,min_e2pre=9,max_e2post_L=-9,max_e1post_R=-9,
           chk_e_le=0,max_ratio=mpf(0))
def post_strips(w,h,a1,b1,c1,a2,b2,c2):
    tot=0
    if W.H(w,1,a1,b1,c1,a2,b2,c2)<=n: c2+=1;h-=1
    if h==0: return None
    if W.H(1,h,a1,b1,c1,a2,b2,c2)<=n: c1+=1;w-=1
    if w==0 or h==0: return None
    return w,h,c1,c2
stack=[(w,h,a1,b1,c1,a2,b2,c2) for (w,h,a1,b1,c1,a2,b2,c2) in []]
# seed with top-level regions
x_max=isqrt(n);y_min=n//x_max;x_min=min(ceil:=__import__('weighted_sladkey').ceil_cuberoot(2*n),x_max)
a2=1;x2=x_max;y2=y_min;c2=a2*x2+y2;a1=2;roots=[]
while True:
    x4=isqrt(n//a1)
    if x4<=x_min or x4>=x_max: break
    y4=n//x4;c4=a1*x4+y4;x5=x4+1;y5=n//x5;c5=a1*x5+y5
    roots.append((a1*x2+y2-c5,a2*x5+y5-c2,a1,1,c5,a2,1,c2))
    a2=a1;x2=x4;y2=y4;c2=c4;a1+=1
st=list(roots)
while st:
    w,h,a1,b1,c1,a2,b2,c2=st.pop()
    if w<=0 or h<=0: continue
    r=post_strips(w,h,a1,b1,c1,a2,b2,c2)
    if r is None: continue
    w,h,c1,c2=r
    if w<=W.C2 or h<=W.C2: continue
    a3=a1+a2;b3=b1+b2;p=a1*b1;q=a2*b2;K=a1*b2+a2*b1;D=a3*b3
    u4=isqrt(((K+2*p)**2*n)//D)-c1
    if u4<=0 or u4>=w: continue
    v4=W.Vfloor(u4,a1,b1,c1,a2,b2,c2);u5=u4+1;v5=W.Vfloor(u5,a1,b1,c1,a2,b2,c2)
    if v4<=0 or v5<=0: continue
    v6=u4+v4;u7=u5+v5
    if u7>=w or v6>=h: continue
    stats['nodes']+=1
    # lemma: child1 pre-strip eps2'
    S=2*sqrt(D*N); T=(K+2*p)*sqrt(N/D); kap=mpf(D)**1.5/sqrt(N)
    th=fr(T)
    f=lambda t:(K*t-sqrt(t*t-4*p*N))/(2*p)
    e2=(c1+c2+v6)+1-S
    t0=T-th
    Em=f(t0)+t0-S; pred=1+Em-fr(f(t0))
    err=abs(e2-pred); stats['maxerr']=max(stats['maxerr'],err)
    if Em<-mpf(10)**-40: stats['violE']+=1
    if 2*kap*th<1:
        rt=Em/(kap*th*th*(1-2*kap*th)**mpf(-1.5)) if th>mpf(10)**-12 else 0
        stats['max_ratio']=max(stats['max_ratio'],rt)
    else: stats['chk_e_le']+=1
    t5=T+1-th
    e1pre=(c1+c2+u7)+1-S; pred1=1+(f(t5)+t5-S)-fr(f(t5))
    stats['maxerr']=max(stats['maxerr'],abs(e1pre-pred1))
    stats['max_e2pre']=max(stats['max_e2pre'],e2);stats['min_e2pre']=min(stats['min_e2pre'],e2)
    # child1 post-strip eps2
    ch1=(u4,h-v6,a1,b1,c1,a3,b3,c1+c2+v6)
    rr=post_strips(*ch1)
    if rr: stats['max_e2post_L']=max(stats['max_e2post_L'],rr[3]+1-S)
    ch2=(w-u7,v5,a3,b3,c1+c2+u7,a2,b2,c2)
    rr2=post_strips(*ch2)
    if rr2: stats['max_e1post_R']=max(stats['max_e1post_R'],rr2[2]+1-S)
    st.append(ch1);st.append(ch2)
for k,v in stats.items(): print(k, float(v) if not isinstance(v,int) else v)
