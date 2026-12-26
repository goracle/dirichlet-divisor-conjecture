import math
from enum_lens import walk
# shell structure: how many nodes have product in [X,2X)?  cost per shell is
# N^{1/32} X^{13/16} for a table; direct handling costs ~ (#nodes in shell).
for e in (13,15):
    n=10**e; P=round(n**(4/15)); Y=round(n**(11/30))
    cls,mmax,allmax,tail,tb,total,_=walk(n,Y)
    cr=n**(1/3.)
    print("N=1e%d  total nodes=%d  P=%d (log2 P=%.1f)  n^(1/3)=%.0f"%(e,total,P,math.log2(P),cr))
    print("   %-8s %-12s %-10s %-14s %-14s"%("log2 m","m/n^(1/3)","#nodes","#>=this shell","table cost exp"))
    ks=sorted(tail)
    cum=0
    for k in reversed(ks):
        cum+=tail[k]
        X=2.0**k
        if X < P/4: continue
        tc=(1/32.)*math.log(n)/math.log(n)+ (13/16.)*math.log(X)/math.log(n)
        print("   %-8d %-12.4f %-10d %-14d N^%-12.4f"%(k,X/cr,tail[k],cum,1/32.+13/16.*math.log(X)/math.log(n)))
    print()
