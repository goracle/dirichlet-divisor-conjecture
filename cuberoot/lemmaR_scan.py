import sys, random, time
sys.path.insert(0,'.')
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
from math import isqrt
def scan(n):
    S = WeightedSladkey(n); C2=S.C2
    x_max=isqrt(n); y_min=n//x_max; x_min=min(ceil_cuberoot(2*n),x_max)
    a2=1;x2=x_max;y2=y_min;c2=a2*x2+y2;a1=2
    roots=[]
    while True:
        x4=isqrt(n//a1)
        if x4<=x_min or x4>=x_max: break
        y4=n//x4;c4=a1*x4+y4;x5=x4+1;y5=n//x5;c5=a1*x5+y5
        roots.append((a1*x2+y2-c5,a2*x5+y5-c2,a1,1,c5,a2,1,c2))
        a2=a1;x2=x4;y2=y4;c2=c4;a1+=1
    best=(0,None); viol=[]; nodes=0
    stack=[('root',r) for r in roots]
    while stack:
        kind,(w,h,a1,b1,c1,a2,b2,c2)=stack.pop()
        if w<=0 or h<=0: continue
        if S.H(w,1,a1,b1,c1,a2,b2,c2)<=n: c2+=1;h-=1
        if h==0: continue
        fireCol=S.H(1,h,a1,b1,c1,a2,b2,c2)<=n
        if fireCol: c1+=1;w-=1
        if w<=0 or h<=0: continue
        if w<=C2 or h<=C2: continue
        a3=a1+a2;b3=b1+b2;K=a1*b2+b1*a2
        u4=isqrt(((K+2*a1*b1)**2*n)//(a3*b3))-c1
        if u4<=0 or u4>=w: continue
        v4=S.Vfloor(u4,a1,b1,c1,a2,b2,c2);u5=u4+1;v5=S.Vfloor(u5,a1,b1,c1,a2,b2,c2)
        if v4<=0 or v5<=0: continue
        v6=u4+v4;u7=u5+v5
        if u7>=w or v6>=h: continue
        p=a1*b1;q=a2*b2;D=p+q+K
        wR=w-u7
        if wR>10 and v5>10:
            nodes+=1
            c=D**3/n
            if c>best[0]: best=(c,(kind,D/q,v5,wR,u5))
            v7=S.Vfloor(u5+2,a1,b1,c1,a2,b2,c2)
            if v7>=v5: viol.append((kind,c,D/q,v5,wR))
        stack.append(('left',(u4,h-v6,a1,b1,c1,a3,b3,c1+c2+v6)))
        stack.append(('right',(w-u7,v5,a3,b3,c1+c2+u7,a2,b2,c2)))
    return best,viol,nodes
if __name__=="__main__":
    random.seed(int(sys.argv[1])); lo=float(sys.argv[2]); hi=float(sys.argv[3]); N=int(sys.argv[4])
    t=time.time(); gbest=0; allv=0; tot=0
    for _ in range(N):
        n=int(10**random.uniform(lo,hi))
        b,v,nodes=scan(n); tot+=nodes; allv+=len(v)
        if b[0]>gbest: gbest=b[0]; print("n=%d new max c=%.4f"%(n,b[0]),b[1],flush=True)
        if v: print("VIOLATION n=%d"%n,v[:3],flush=True)
    print("done",N,"samples nodes",tot,"violations",allv,"sup c",gbest,"time",time.time()-t)
