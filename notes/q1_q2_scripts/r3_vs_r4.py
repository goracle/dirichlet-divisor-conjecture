#!/usr/bin/env python3
"""R=3 vs R=4 truncation error on CONTIGUOUS blocks (Li's convention), across the
whole restricted shell range Q<=X<=M, with K=floor(X^{1/4}).
Block b=B+j, j=0..K-1 (contiguous). phi_exact=2 sqrt(Na(B+j)).
phi_cubic/quartic = Taylor in j up to order 3 / 4.
We report max_j |phi_exact - phi_trunc| (cycles) at the tightest corner
a~sqrt(X/Q), B~sqrt(XQ). If the R=3 error is o(1) throughout, the quartic term is
absorbable and R=3 suffices (the committed note retains it as a harmless O(1) coord).
"""
import math
from mpmath import mp, mpf, sqrt, binomial
mp.dps=50
def trunc_err(N,a,B,K,R):
    Nm=mpf(N);Bm=mpf(B);pref=2*sqrt(Nm*a*Bm)
    al=[pref*binomial(mpf(1)/2,nu)*(mpf(1)/Bm)**nu for nu in range(R+1)]  # coeff of j^nu
    e=mpf(0)
    for j in range(K):
        exact=2*sqrt(Nm*a*(Bm+j))
        tr=sum(al[nu]*mpf(j)**nu for nu in range(R+1))
        e=max(e,abs(exact-tr))
    return e
N=10**13; Q=round(N**(4/15)); M=round(N**(2/5))
print(f"N=1e13  Q=N^(4/15)={Q}  M=N^(2/5)={M}   (contiguous blocks, K=floor(X^1/4))")
print(f"{'X':>12} {'X/M':>7} {'K':>4} {'a~':>5} {'B~':>10} {'R=3 err':>11} {'R=4 err':>11}")
for frac in [1.0,0.5,0.2,0.08,0.03,0.012]:
    X=max(Q+1,int(M*frac)); K=max(4,int(X**0.25))
    a=max(1,int(math.isqrt(X//Q))); B=max(int(math.isqrt(X*Q)),X//a)
    e3=trunc_err(N,a,B,K,3); e4=trunc_err(N,a,B,K,4)
    print(f"{X:>12} {X/M:>7.3f} {K:>4} {a:>5} {B:>10} {mp.nstr(e3,4):>11} {mp.nstr(e4,4):>11}")
print("\nR=3 err is the size of the dropped quartic term |alpha_4|; if o(1) it is")
print("absorbable into the interpolated smooth weight, so the cubic table suffices.")
