import numpy as np, math
from math import gcd, log2
N=10**12; x0=10**6; W=1000000
x=np.arange(x0,x0+W,dtype=np.int64); G=(N//x+1).tolist(); xs=x.tolist()
h=[]
for X,Y in zip(xs,G):
    while len(h)>=2 and (h[-1][0]-h[-2][0])*(Y-h[-2][1])-(h[-1][1]-h[-2][1])*(X-h[-2][0])<=0: h.pop()
    h.append((X,Y))
E=[(h[i+1][0]-h[i][0],h[i+1][1]-h[i][1]) for i in range(len(h)-1)]
g=np.array([gcd(a,abs(b)) for a,b in E]); prim=[(a//gg,b//gg) for (a,b),gg in zip(E,g)]
det=np.array([prim[i][0]*prim[i+1][1]-prim[i][1]*prim[i+1][0] for i in range(len(prim)-1)])
print("corners",len(h),"edges",len(E))
print("edge multiplicity g: P(1),P(2),P(3),P(>=4)",[round((g==k).mean(),3) for k in (1,2,3)],round((g>=4).mean(),3))
gk=lambda k: log2(1+1/(k*(k+2)))
print("Gauss-Kuzmin     P(1),P(2),P(3),P(>=4)",[round(gk(k),3) for k in (1,2,3)],round(1-sum(gk(k) for k in (1,2,3)),3))
print("det of consecutive primitive edges: counts",{int(d):int((det==d).sum()) for d in np.unique(det)[:6]})
lg=np.log(g.astype(float)); print("lag1 corr of log g", round(np.corrcoef(lg[:-1],lg[1:])[0,1],3), "lag2",round(np.corrcoef(lg[:-2],lg[2:])[0,1],3))
q=np.array([p[0] for p in prim]); print("primitive q (dx) quantiles",np.percentile(q,[10,50,90,99]))
