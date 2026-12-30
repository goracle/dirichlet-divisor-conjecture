import numpy as np
N=10**12; W=100000; x0=10**6
x=np.arange(x0,x0+W,dtype=np.int64)
fl=N//x; G=fl+1
frac=(N%x)/x            # frac(f)
dist=np.minimum(frac,1-frac)  # distance of f to nearest integer
def hull(idx):
    h=[]
    for i in idx:
        X=int(x[i]);Y=int(G[i])
        while len(h)>=2 and (h[-1][0]-h[-2][0])*(Y-h[-2][1])-(h[-1][1]-h[-2][1])*(X-h[-2][0])<=0: h.pop()
        h.append((X,Y))
    return h
full=hull(range(W)); V=len(full)
print("true hull vertices V =",V)
fullset={p[0] for p in full}
def below(h,X,Y):  # is (X,Y) strictly below polyline h (lower hull)? 
    import bisect
    xs=[p[0] for p in h]; j=bisect.bisect_right(xs,X)-1
    if j<0 or j>=len(h)-1: return False
    (a,b),(c,d)=h[j],h[j+1]
    return (c-a)*(Y-b)-(d-b)*(X-a)<0
print("H  ambiguous  hullverts_ambiguous  violators(ambiguous cols below hull of resolved)")
for k in range(2,17,2):
    H=2**k; amb=np.where(dist<1.0/H)[0]
    ambs=set(amb.tolist())
    res=[i for i in range(W) if i not in ambs]
    hr=hull(res)
    viol=sum(below(hr,int(x[i]),int(G[i])) for i in amb)
    va=sum(1 for p in full if (p[0]-x0) in ambs)
    print(H,len(amb),va,viol)
