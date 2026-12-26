"""Candidate Farey <-> dual correspondence.

B-process on  sum_x x * e(-jN/x):  phase f(x) = -jN/x, f'(x) = jN/x^2.
Stationary dual integer k:  jN/x^2 = k  =>  x* = sqrt(jN/k),  slope N/x*^2 = k/j.

Farey side: a node with mediant (a3,b3) localises the hyperbola arc near slope a3/b3,
and D = a3*b3.

CLAIM: the stationary point of frequency j = b3 at dual integer k = a3 lies inside the
node whose mediant is (a3,b3).  If so, the two partitions are indexed by the same object
and  D = a3*b3 = j*k.
"""
import sladkey_model as P
from math import sqrt

def xy_of_ts(f,t,s): return (f.b2*t - f.b1*s, f.a1*s - f.a2*t)

def xrange(N):
    T0,T1,S0,S1 = N.c1+1, N.c1+N.w, N.c2+1, N.c2+N.h
    xs=[xy_of_ts(N.f,t,s)[0] for t in (T0,T1) for s in (S0,S1)]
    return min(xs), max(xs)

def walk(n, Pstar, cap=4000):
    inside=0; outside=0; miss=[]; Ds=[]
    stack=[N for a,N in P.roots(n)]
    seen=0
    while stack and seen<cap:
        N=stack.pop()
        r=P.step(n,N)
        if r[0]!='branch': continue
        seen+=1
        _,M,u4,v4,v5,L,R=r
        f=M.f
        a3,b3 = f.a1+f.a2, f.b1+f.b2
        D=a3*b3; Ds.append(D)
        xs_lo,xs_hi = xrange(M)
        xstar = sqrt(b3*n/a3)          # stationary point for (j,k)=(b3,a3)
        if xs_lo-1 <= xstar <= xs_hi+1: inside+=1
        else:
            outside+=1
            if len(miss)<4: miss.append((D,a3,b3,xstar,xs_lo,xs_hi))
        if min(f.p,f.q)<=Pstar:
            stack.append(L); stack.append(R)
    return inside,outside,miss,Ds,seen

for n in (10**8,10**10,10**12):
    Pstar=max(1,int(round(n**0.2)))
    ins,out,miss,Ds,seen=walk(n,Pstar)
    print("n=%-14d P*=%-6d branch nodes=%-6d  stationary point inside its own node: %d/%d (%.1f%%)"
          %(n,Pstar,seen,ins,ins+out,100*ins/max(1,ins+out)))
    if miss: print("    misses:", miss[:2])
