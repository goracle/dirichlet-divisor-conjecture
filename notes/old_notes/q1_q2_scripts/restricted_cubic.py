#!/usr/bin/env python3
"""
Verify GPT's restricted-cubic-coordinate table cost under the CORRECT (stride-1)
blocking, where R=3 is valid.

Stride-1 cubic coefficient:  alpha_3 = (1/8) sqrt(NaB) / B^3  (coeff of t^3).
Cone b>=q0 a and shell X<=aB<2X give B >= sqrt(q0 X), hence
    |alpha_3| <= (1/8) sqrt(N) q0^{-3/2} X^{-1} = (1/8) rho_X,   rho_X=sqrt N q0^{-3/2} X^{-1}.
Key q3 = round(K^3 alpha_3) mod K^3 (resolution 1/K^3, needed for phase accuracy).
Predicted number of distinct q3 keys  n3 ~ K^3 * range(alpha_3) ~ rho_X K^3 (+1),
so the q3 coordinate contributes (1 + rho_X K^3) and the table is K^3(1+rho_X K^3).

Crossover X_0 = N^2/q0^6 (where rho_X K^3 ~ 1 at K~X^{1/4}): for X>=X0 the cubic
coordinate collapses to O(1); for X<X0 it is nontrivial.

We sweep shells X<=M with K~X^{1/4}, count distinct q3 and distinct (q1,q2,q3)
occurring triples, and compare to (1+rho_X K^3) and K^3(1+rho_X K^3).
Certified rounding (half-integer guard).
"""
import math
from mpmath import mp, mpf, sqrt, binomial, nint
mp.dps = 50
TOL = mpf(10)**(-20)

def rnd_mod(x, m, amb):
    r = nint(x)
    if abs(x-r) > mpf('0.5')-TOL: amb[0]+=1
    return int(r) % m

def alphas(N, a, B, s=1):
    Nm=mpf(N); Bm=mpf(B); pref=2*sqrt(Nm*a*Bm)
    return [pref*binomial(mpf(1)/2,j)*(mpf(s)/Bm)**j for j in range(4)]

def sweep(N, q0, X, K, nsamp=60000):
    amb=[0]; q3set=set(); triples=set()
    a_max=int(math.isqrt(X//q0)) if X//q0>=1 else 0
    if a_max<1: return None
    Bmin=int(math.isqrt(X*q0))
    a3max=mpf(0)
    ranges=[]; tot=0
    for a in range(1,a_max+1):
        Blo=max(Bmin,(X+a-1)//a,q0*a); Bhi=(2*X)//a
        if Bhi>=Blo: ranges.append((a,Blo,Bhi)); tot+=Bhi-Blo+1
    if not ranges: return None
    for (a,Blo,Bhi) in ranges:
        rng=Bhi-Blo+1; want=max(1,int(nsamp*rng/tot))
        Bs = range(Blo,Bhi+1) if rng<=want else [Blo+int(i*rng/want) for i in range(want)]
        for B in Bs:
            al=alphas(N,a,B,1)
            if abs(al[3])>a3max: a3max=abs(al[3])
            q1=rnd_mod(mpf(K)*al[1],K,amb)
            q2=rnd_mod(mpf(K)**2*al[2],K*K,amb)
            q3=rnd_mod(mpf(K)**3*al[3],K**3,amb)
            q3set.add(q3); triples.add((q1,q2,q3))
    rho=mpf(N)**mpf('0.5')*mpf(q0)**mpf('-1.5')*mpf(X)**(-1)
    return dict(a_max=a_max, n3=len(q3set), triples=len(triples),
                rhoK3=float(rho*K**3), K3=K**3, pairs=tot_sampled(ranges,nsamp,tot),
                a3max=float(a3max), rho_over8=float(rho/8), amb=amb[0],
                K=K, X=X)

def tot_sampled(ranges,nsamp,tot):
    s=0
    for (a,Blo,Bhi) in ranges:
        rng=Bhi-Blo+1; want=max(1,int(nsamp*rng/tot))
        s+= rng if rng<=want else want
    return s

if __name__=="__main__":
    N=10**13
    q0=max(2,round(N**(4/15)))
    M=round(N**(2/5))
    X0=round(N**2/q0**6)
    print(f"N=1e13  q0=N^(4/15)={q0}  M=N^(2/5)={M}  X0=N^2/q0^6={X0}  (X0/M={X0/M:.2f})")
    print(f"Predict: q3 collapses to O(1) for X>=X0; table q3-dim ~ (1+rho_X K^3).\n")
    print(f"{'X':>12} {'K~X^1/4':>8} {'rho_X*K^3':>11} {'n3(distinct q3)':>16} "
          f"{'1+rho K^3':>10} {'|a3|max':>10} {'rho/8':>10} {'amb':>4}")
    for frac in [1.0, 0.5, 0.25, 0.12, 0.06, 0.03]:
        X=max(100,int(M*frac))
        K=max(4,round(X**0.25))
        r=sweep(N,q0,X,K)
        if r:
            print(f"{X:>12} {K:>8} {r['rhoK3']:>11.3f} {r['n3']:>16} "
                  f"{1+r['rhoK3']:>10.2f} {r['a3max']:>10.2e} {r['rho_over8']:>10.2e} {r['amb']:>4}")
    print("\n(n3 should track max(1, rho_X K^3) up to a small constant; |a3|max<=rho/8 confirms the bound.)")
    print("\nDistinct (q1,q2,q3) occurring triples vs number of blocks X/K:")
    print(f"{'X':>12} {'K':>6} {'triples':>10} {'X/K(blocks)':>12} {'K^3(1+rhoK3)':>14}")
    for frac in [1.0,0.25,0.06]:
        X=max(100,int(M*frac)); K=max(4,round(X**0.25)); r=sweep(N,q0,X,K)
        if r:
            print(f"{X:>12} {K:>6} {r['triples']:>10} {X//K:>12} "
                  f"{int(r['K3']*(1+r['rhoK3'])):>14}")
