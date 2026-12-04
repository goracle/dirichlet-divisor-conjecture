"""Lemma R: exact delta5(1) = g(T+1) - Q + 1 on finite-q chain nodes, as a function of (q, s, Delta).
Closed form: delta5(1) = 1 + (K - sqrt(rho^2 + 2T + 1) + rho)/(2p).  Output: nearly q-independent."""
import math, numpy as np
from mpmath import mp,mpf,sqrt
mp.dps=30
def node(q,m,X):
    # q, m=(K+2q)/(2q), X=sqrt(w), n=q^3 X^2
    q=mpf(q);m=mpf(m);X=mpf(X)
    K=2*q*(m-1); p=(K*K-1)/(4*q); D=p+q+K; n=q**3*X*X
    rho=sqrt(n/D); T=(K+2*p)*rho; Q=(K+2*q)*rho
    d5=1+(K-sqrt(rho*rho+2*T+1)+rho)/(2*p)       # delta5(1)
    Dl=Q-2*sqrt(q*n)
    return float(sqrt(D/q)),float(d5),float(Dl),float(K),float(p),float(rho)
if __name__=="__main__":
    # delta5(1) vs I at extremal-ish s, q=1,2,10 ; I = X/4 ; Istar(s)
    for q in [1,2,10,1000]:
        for m in [9.5,12.5,14.5,15.5]:
            row=[]
            for Delta_target in [10,10.9,12,14]:
                # find X giving Delta=target
                lo,hi=1,1e12
                for _ in range(200):
                    mid=math.sqrt(lo*hi); s,d5,Dl,*_=node(q,m,mid)
                    if Dl<Delta_target: lo=mid
                    else: hi=mid
                s,d5,Dl,*_=node(q,m,mid); row.append("D=%.1f:%.4f"%(Dl,d5))
            print("q=%g s=%.2f "%(q,s)," ".join(row))
