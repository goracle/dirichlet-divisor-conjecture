import numpy as np, collections
from math import gcd
from fractions import Fraction as F
N=10**12
def syms(x0,W):
    x=np.arange(x0,x0+W,dtype=np.int64); G=(N//x+1).tolist(); xs=x.tolist(); h=[]
    for X,Y in zip(xs,G):
        while len(h)>=2 and (h[-1][0]-h[-2][0])*(Y-h[-2][1])-(h[-1][1]-h[-2][1])*(X-h[-2][0])<=0: h.pop()
        h.append((X,Y))
    E=[(h[i+1][0]-h[i][0],h[i+1][1]-h[i][1]) for i in range(len(h)-1)]
    P=[(a//gcd(a,abs(b)),b//gcd(a,abs(b))) for a,b in E]; g=[gcd(a,abs(b)) for a,b in E]
    out=[]
    for i in range(2,len(P)):
        (u1,v1),(u0,v0),(u2,v2)=P[i-1],P[i-2],P[i]; D=u1*v0-u0*v1
        out.append((F(u2*v0-u0*v2,D),F(u1*v2-u2*v1,D),g[i]))
    return out
tr=syms(10**6,2000000); te=syms(10**6+3000000,2000000)
print(len(tr),len(te))
def run(order,topM):
    ctx=collections.defaultdict(collections.Counter)
    for i in range(order,len(tr)): ctx[tuple(tr[i-order:i])][tr[i]]+=1
    glob=collections.Counter(tr)
    hit=0;seen=0;n=0
    for i in range(order,len(te)):
        c=tuple(te[i-order:i]); n+=1
        pred=[s for s,_ in ctx[c].most_common(topM)] if c in ctx else []
        if c in ctx: seen+=1
        if te[i] in pred: hit+=1
    return hit/n, seen/n, len(ctx)
for o in (0,1,2):
    for M in (1,5,20):
        h,s,p=run(o,M); print("order",o,"topM",M,"hit",round(h,3),"ctx seen",round(s,3),"contexts(params)",p)
