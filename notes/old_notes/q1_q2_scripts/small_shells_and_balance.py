#!/usr/bin/env python3
"""(i) small shells: cubic coordinate becomes nontrivial (n3>1) once rho_X K^3 is
large, confirming the two-regime structure; (ii) (q1,q2) still fills under stride-1;
(iii) exponent bookkeeping for the joint 3/10 balance."""
import math
from mpmath import mp, mpf, sqrt, binomial, nint
mp.dps=45
TOL=mpf(10)**(-20)
def rnd_mod(x,m,amb):
    r=nint(x)
    if abs(x-r)>mpf('0.5')-TOL: amb[0]+=1
    return int(r)%m
def alphas(N,a,B,s=1):
    Nm=mpf(N);Bm=mpf(B);pref=2*sqrt(Nm*a*Bm)
    return [pref*binomial(mpf(1)/2,j)*(mpf(s)/Bm)**j for j in range(4)]

def sweep(N,q0,X,K,nsamp=40000):
    amb=[0];q3=set();q12=set()
    a_max=int(math.isqrt(X//q0)) if X//q0>=1 else 0
    if a_max<1: return None
    Bmin=int(math.isqrt(X*q0));ranges=[];tot=0
    for a in range(1,a_max+1):
        Blo=max(Bmin,(X+a-1)//a,q0*a);Bhi=(2*X)//a
        if Bhi>=Blo: ranges.append((a,Blo,Bhi));tot+=Bhi-Blo+1
    if not ranges: return None
    for (a,Blo,Bhi) in ranges:
        rng=Bhi-Blo+1;want=max(1,int(nsamp*rng/tot))
        Bs=range(Blo,Bhi+1) if rng<=want else [Blo+int(i*rng/want) for i in range(want)]
        for B in Bs:
            al=alphas(N,a,B,1)
            q3.add(rnd_mod(mpf(K)**3*al[3],K**3,amb))
            q12.add((rnd_mod(mpf(K)*al[1],K,amb),rnd_mod(mpf(K)**2*al[2],K*K,amb)))
    rho=mpf(N)**mpf('0.5')*mpf(q0)**mpf('-1.5')*mpf(X)**(-1)
    return dict(n3=len(q3),q12=len(q12),rhoK3=float(rho*K**3),K3=K**3,amb=amb[0])

if __name__=="__main__":
    N=10**13; q0=max(2,round(N**(4/15))); M=round(N**(2/5))
    print("(i)+(ii) stride-1, N=1e13, sweeping shells down to tiny X (K~X^1/4):")
    print(f"{'X':>12} {'K':>5} {'rho_X K^3':>10} {'n3':>6} {'(q1,q2) distinct':>16} {'K^3':>8} {'amb':>4}")
    for frac in [1.0,0.1,0.01,1e-3,1e-4,3e-5]:
        X=max(50,int(M*frac)); K=max(4,round(X**0.25)); r=sweep(N,q0,X,K)
        if r: print(f"{X:>12} {K:>5} {r['rhoK3']:>10.2f} {r['n3']:>6} {r['q12']:>16} {r['K3']:>8} {r['amb']:>4}")
    print("  => n3 stays 1 while rho_X K^3 = O(1) (large shells), grows for small shells;")
    print("     (q1,q2) distinct tracks min(blocks,K^3): the (q1,q2) table fills (cf. note 1).")

    print("\n(iii) Joint 3/10 balance exponents (log base N), q0=N^(4/15), L=N^(3/10):")
    f=lambda num,den: num/den
    b=4/15; L=3/10
    Y=1/2-b/2           # Y=sqrt(N/q0) -> N/q0 = N^{1-b}, Y=N^{(1-b)/2}
    Mexp=1-2*L          # M = N (logN)^2 / L^2 -> exponent 1-2L
    high_large=(3/4)*Mexp                 # M^{3/4}
    # small-shell cost N^{1/14} q0^{-3/14} X^{5/7} at X=M:
    high_small=1/14 + (-3/14)*b + (5/7)*Mexp
    corr=L
    low=1/6 + b/2        # N^{1/6} sqrt(q0)
    print(f"   Y = N^{Y:.4f}   (expect 11/30={11/30:.4f})")
    print(f"   M = N^{Mexp:.4f}   (expect 2/5={2/5:.4f})")
    print(f"   high side, large shells  M^(3/4)        = N^{high_large:.4f}")
    print(f"   high side, small shells  N^(1/14)q0^(-3/14)M^(5/7) = N^{high_small:.4f}")
    print(f"   compact correction       L              = N^{corr:.4f}")
    print(f"   paired low side          N^(1/6)sqrt(q0) = N^{low:.4f}")
    print(f"   => all four = N^{3/10} = N^{3/10:.4f} ? "
          f"{all(abs(v-0.3)<1e-9 for v in [high_large,high_small,corr,low])}")
    print(f"\n   For comparison: Sladkey/cube-root N^(1/3)={1/3:.4f}, Li N^(9/28)={9/28:.4f}, "
          f"target N^(3/10)={3/10:.4f}, dream N^(4/15)={4/15:.4f}")
