import sys, math
def cr(o,a,b): return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
def hullv(P):
    P=sorted(set(P)); 
    if len(P)<3: return len(P)
    lo=[]
    for p in P:
        while len(lo)>=2 and cr(lo[-2],lo[-1],p)<=0: lo.pop()
        lo.append(p)
    up=[]
    for p in reversed(P):
        while len(up)>=2 and cr(up[-2],up[-1],p)<=0: up.pop()
        up.append(p)
    return len(lo)+len(up)-2
def run(fn):
    L=open(fn).read().split('\n'); hdr=[l for l in L if l.startswith('HDR')][0].split(); n0,n1=int(hdr[1]),int(hdr[2])
    B=V=0;cells=0
    for l in L:
        if not l.startswith('CELL'): continue
        w,h,c1,c2,a1,b1,a2,b2,_=map(int,l.split()[1:])
        p=a1*b1;K=a1*b2+a2*b1;q=a2*b2
        pts=[]
        for u in range(1,w+1):
            t=u+c1
            # xy = -p s^2 + K t s - q t^2 ; lower branch: xy<=n iff s<=s_-(t,n)
            def smin(n):
                d=t*t-4*p*n
                if d<0: return None
                r=math.isqrt(d)
                # floor((K t - sqrt(d))/(2p)) with exact handling
                num=K*t-r; fl=num//(2*p)
                if r*r!=d and num%(2*p)==0: fl-=1
                return fl
            f0=smin(n0); f1=smin(n1)
            if f0 is None or f1 is None: continue
            lo=max(f0+1,c2+1); hi=min(f1,c2+h)
            for s in range(lo,hi+1):
                v=s
                pts.append((b2*t-b1*s,a1*s-a2*t))
        if len(pts)<3: continue
        cells+=1;B+=len(pts);V+=hullv(pts)
    return cells,B/cells,V/cells,V/B
for fn in sys.argv[1:]: print(fn,"cells %d mean pts %.1f mean hull vertices %.1f verts/pts %.3f"%run(fn))
