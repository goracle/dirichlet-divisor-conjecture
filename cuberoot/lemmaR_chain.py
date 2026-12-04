import sys,random,time,math
sys.path.insert(0,'.')
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
from math import isqrt
from mpmath import mp,mpf,sqrt as msqrt
mp.dps=60
def chain(n,a1,S):
    C2=S.C2
    x_max=isqrt(n); x_min=min(ceil_cuberoot(2*n),x_max)
    a2=a1-1
    if a2==1: x2=x_max
    else: x2=isqrt(n//a2)
    y2=n//x2;c2=a2*x2+y2
    x4=isqrt(n//a1)
    if x4<=x_min or x4>=x_max: return []
    y4=n//x4;x5=x4+1;y5=n//x5;c5=a1*x5+y5
    w=a1*x2+y2-c5;h=a2*x5+y5-c2;b1=1;b2=1;c1=c5
    out=[]
    while True:
        if w<=0 or h<=0: break
        if S.H(w,1,a1,b1,c1,a2,b2,c2)<=n: c2+=1;h-=1
        if h==0: break
        if S.H(1,h,a1,b1,c1,a2,b2,c2)<=n: c1+=1;w-=1
        if w<=0 or h<=0 or w<=C2 or h<=C2: break
        a3=a1+a2;b3=b1+b2;K=a1*b2+b1*a2
        u4=isqrt(((K+2*a1*b1)**2*n)//(a3*b3))-c1
        if u4<=0 or u4>=w: break
        v4=S.Vfloor(u4,a1,b1,c1,a2,b2,c2);u5=u4+1;v5=S.Vfloor(u5,a1,b1,c1,a2,b2,c2)
        if v4<=0 or v5<=0: break
        v6=u4+v4;u7=u5+v5
        if u7>=w or v6>=h: break
        p=a1*b1;q=a2*b2;D=p+q+K;wR=w-u7
        out.append((p,q,K,D,u5,v5,wR,c1,c2,h,v6,u4,v4))
        # follow right child
        w,h,c1,a1,b1,c2=w-u7,v5,c1+c2+u7,a3,b3,c2
        # right child keeps (a2,b2,c2)
    return out
if __name__=="__main__":
    random.seed(int(sys.argv[1])); T=float(sys.argv[2]); t0=time.time()
    mn={}; emin={}; cnt=0; viol=0
    while time.time()-t0<T:
        lg=random.uniform(14,30); n=int(mpf(10)**mpf(lg)); S=WeightedSladkey(n)
        s_t=random.uniform(12,90)
        q0=(math.sqrt(n)/(4*1.0*s_t**3))**(2/3)*10**random.uniform(-.5,.5)
        a1=int(q0)+2
        if a1<3: continue
        ch=chain(n,a1,S)
        for (p,q,K,D,u5,v5,wR,c1,c2,h,v6,u4,v4) in ch:
            if wR<=10 or v5<=10: continue
            A=K+2*p;B=p+K
            rho=float(msqrt(mpf(n)/D))
            ratio=(A*A-B*B)*rho/(2*A*(2*B*B-1))
            s=math.sqrt(D/q); b=int(s//10)*10
            cnt+=1
            if ratio<1: viol+=1; print("THRESH VIOLATION",n,a1,D/q,v5,u5,ratio,flush=True)
            if b not in mn or ratio<mn[b][0]: mn[b]=(ratio,s,v5,u5,D**3/n,lg)
            e=(msqrt(mpf(4*p*n)+mpf(n)/D*(1))*0)  # placeholder
            T_=(K+2*p)*msqrt(mpf(n)/D); e=T_-2*msqrt(mpf(p)*n)
            if b not in emin or e<emin[b][0]: emin[b]=(float(e),s,v5,u5,float(D**3/n),lg)
    print("nodes",cnt,"threshold violations",viol)
    for b in sorted(mn): print("s~%3d  min margin %.4f (s=%.1f v5=%d u5=%d c=%.4f log10n=%.1f)   min e %.3f (s=%.1f c=%.4f)"%(b,*mn[b],emin[b][0],emin[b][1],emin[b][4]))
