#!/usr/bin/env python3
"""Targeted follow-ups:
 (A) Fill test: push occupancy of the (q1,q2) table toward 1 and compare to the
     coupon-collector prediction K^3*(1-exp(-pairs/K^3)) for uniform random keys.
 (B) Ray demo: for a FIXED B, verify theta_j = alpha1 * mu_j(B) with
     mu1=1-K/4B+K^2/8B^2, mu2=-K/2B+3K^2/4B^2, mu3=3K^2/4B^2, i.e. the whole
     key triple lies on a 1-D ray through the origin parametrized by sqrt(a).
 (C) Fixed-B spread with a LARGER a-range (small q0) to see the ray in the keys.
High precision, half-integer guard -> require 0 ambiguities.
"""
import sys, math
from mpmath import mp, mpf, sqrt, floor, nint
mp.dps = 60
TOL = mpf(10) ** (-25)

def rnd_mod(x, modulus, amb):
    r = nint(x)
    if abs(x - r) > mpf('0.5') - TOL:
        amb[0] += 1
    return int(r) % modulus

def fill_test(N, q0, X, K, target_pairs):
    Nm = mpf(N); amb=[0]; binom2=set()
    a_max=int(math.isqrt(X//q0)); Bmin=int(math.isqrt(X*q0))
    pairs=0
    # sample B densely (stride chosen to hit target_pairs across all a)
    total_range=0; ranges=[]
    for a in range(1,a_max+1):
        Blo=max(Bmin,(X+a-1)//a,q0*a); Bhi=(2*X)//a
        if Bhi>=Blo: ranges.append((a,Blo,Bhi)); total_range+=Bhi-Blo+1
    for (a,Blo,Bhi) in ranges:
        rng=Bhi-Blo+1
        want=max(1,int(target_pairs*rng/total_range))
        if rng<=want: Bs=range(Blo,Bhi+1)
        else:
            step=rng/want; Bs=[Blo+int(i*step) for i in range(want)]
        for B in Bs:
            Bm=mpf(B); al1=K*sqrt(Nm*a/Bm)
            al2=-(K/(4*Bm))*al1; al3=(mpf(K)**2/(8*Bm**2))*al1
            th1=al1+al2+al3; th2=2*al2+6*al3
            b1=rnd_mod(K*th1,K,amb); b2=rnd_mod(mpf(K)**2*th2,K*K,amb)
            binom2.add((b1,b2)); pairs+=1
    K3=K**3
    pred=K3*(1-math.exp(-pairs/K3))
    print(f"  fill N=1e{math.log10(N):.0f} K={K} K^3={K3} pairs={pairs}: "
          f"distinct(q1,q2)={len(binom2)}  coupon-pred={pred:.0f}  "
          f"ratio={len(binom2)/pred:.3f}  amb={amb[0]}", flush=True)

def ray_demo(N, q0, X, K):
    Nm=mpf(N); a_max=int(math.isqrt(X//q0)); Bmin=int(math.isqrt(X*q0))
    a=1; Blo=max(Bmin,(X+a-1)//a,q0*a); B=Blo+ (X//3)  # a representative B
    print(f"  ray demo N=1e{math.log10(N):.0f} K={K} fixed B={B}:")
    mu1=1-mpf(K)/(4*B)+mpf(K)**2/(8*B**2)
    mu2=-mpf(K)/(2*B)+3*mpf(K)**2/(4*B**2)
    mu3=3*mpf(K)**2/(4*B**2)
    for aa in [1,2,3,5,7]:
        if aa>a_max: break
        al1=K*sqrt(Nm*aa/mpf(B))
        al2=-(K/(4*mpf(B)))*al1; al3=(mpf(K)**2/(8*mpf(B)**2))*al1
        th1=al1+al2+al3; th2=2*al2+6*al3; th3=6*al3
        # check theta_j / alpha1 == mu_j  (ray direction independent of a)
        r1=th1/al1; r2=th2/al1; r3=th3/al1
        print(f"    a={aa}: theta1/alpha1={mp.nstr(r1,8)} (mu1={mp.nstr(mu1,8)})  "
              f"theta2/alpha1={mp.nstr(r2,8)} (mu2={mp.nstr(mu2,8)})  "
              f"theta3/alpha1={mp.nstr(r3,8)} (mu3={mp.nstr(mu3,8)})")
    print("    => for fixed B, (theta1,theta2,theta3) = alpha1*(mu1,mu2,mu3), a 1-D ray.")
    print("       alpha1 = K*sqrt(N/B)*sqrt(a) is the only a-dependence (a scalar).", flush=True)

def fixedB_spread(N, q0, X, K):
    """small q0 => large a_max; count distinct (q1,q2) for FIXED B as a varies."""
    Nm=mpf(N); a_max=int(math.isqrt(X//q0)); Bmin=int(math.isqrt(X*q0)); amb=[0]
    # pick several B and for each count distinct keys over all admissible a
    import statistics
    spreads=[]; amaxes=[]
    Bsample=[Bmin+ i*((X)//7) for i in range(1,6)]
    for B in Bsample:
        keys=set(); na=0
        for a in range(1,a_max+1):
            if not (X<=a*B<2*X): continue
            if B< q0*a: continue
            na+=1
            al1=K*sqrt(Nm*a/mpf(B)); al2=-(K/(4*mpf(B)))*al1; al3=(mpf(K)**2/(8*mpf(B)**2))*al1
            th1=al1+al2+al3; th2=2*al2+6*al3
            keys.add((rnd_mod(K*th1,K,amb),rnd_mod(mpf(K)**2*th2,K*K,amb)))
        if na>0: spreads.append(len(keys)); amaxes.append(na)
    if spreads:
        print(f"  fixed-B spread N=1e{math.log10(N):.0f} K={K} a_max={a_max}: "
              f"over {len(spreads)} B-values, #admissible-a mean={statistics.mean(amaxes):.0f}, "
              f"distinct(q1,q2) per B mean={statistics.mean(spreads):.0f} "
              f"(keys≈#a => each a its own cell; ray is 1-D but a-values are few) amb={amb[0]}", flush=True)

if __name__=="__main__":
    print("=== (A) Fill test (push occupancy -> 1) ===",flush=True)
    for logN in [11,12]:
        N=10**logN; q0=max(2,round(N**(4/15))); X=round(N**(2/5)); K=max(4,round(N**(1/10)))
        fill_test(N,q0,X,K, target_pairs=6*K**3)
    print("\n=== (B) Ray structure (fixed B) ===",flush=True)
    for logN in [12,14]:
        N=10**logN; q0=max(2,round(N**(4/15))); X=round(N**(2/5)); K=max(4,round(N**(1/10)))
        ray_demo(N,q0,X,K)
    print("\n=== (C) Fixed-B key spread, SMALL q0 (large a_max) ===",flush=True)
    for logN in [12,13]:
        N=10**logN
        q0=max(2,round(N**(1/15)))   # small q0 => many a-values
        X=round(N**(2/5)); K=max(4,round(N**(1/10)))
        fixedB_spread(N,q0,X,K)
