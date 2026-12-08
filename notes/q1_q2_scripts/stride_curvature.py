#!/usr/bin/env python3
"""
Blocking convention and R=3 validity.

Two blockings of the second factor:
  stride-1 (Li):     b = B + t,   t=0..K-1     -> phase 2 sqrt(Na(B+t))
  stride-K (prompt): b = B + K t, t=0..K-1     -> phase 2 sqrt(Na(B+Kt))
General stride s: phi(t)=2 sqrt(NaB) (1+(s/B)t)^{1/2},
  alpha_j = 2 sqrt(NaB) C(1/2,j) (s/B)^j   (coeff of t^j).

R=3 keeps alpha_0..alpha_3.  Dropped leading term alpha_4 t^4, |t|<K:
  max error ~ |alpha_4| K^4 = (5/64) sqrt(NaB) (s/B)^4 K^4.
  stride-1 (s=1):  ~ sqrt(NaB) K^4 / B^4  -> <<1  <=>  Na K^8  << B^7
  stride-K (s=K):  ~ sqrt(NaB) K^8 / B^4  -> <<1  <=>  Na K^16 << B^7

We compute the ACTUAL max_t |phi_exact(t) - phi_cubic(t)| (phase error in cycles)
at the working balance K=N^{1/10}, for both strides, at the top shell X=M, and
report the largest K for which each stays below 1/12.
"""
import math
from mpmath import mp, mpf, sqrt, binomial
mp.dps = 50

def phase_err(N, a, B, K, s):
    """max_t |phi_exact - phi_cubic| over t=0..K-1 for stride s."""
    Nm = mpf(N); Bm = mpf(B)
    pref = 2*sqrt(Nm*a*Bm)
    al = [pref*binomial(mpf(1)/2, j)*(mpf(s)/Bm)**j for j in range(4)]
    emax = mpf(0)
    for t in range(K):
        exact = 2*sqrt(Nm*a*(Bm+s*t))
        cub = al[0]+al[1]*t+al[2]*t*t+al[3]*t**3
        e = abs(exact-cub)
        if e > emax: emax = e
    return emax

def largest_valid_K(N, a, B, s, thr=mpf(1)/12, Kmax=200):
    best = 0
    for K in range(2, Kmax+1):
        if phase_err(N, a, B, K, s) <= thr:
            best = K
        else:
            break
    return best

print("R=3 phase error (cycles) at the working balance, top shell X=M=N^{2/5}:")
print(f"{'N':>7} {'K':>4} {'a':>4} {'B':>10} {'err stride-1':>14} {'err stride-K':>14} "
      f"{'maxK s1':>8} {'maxK sK':>8}")
for logN in [10, 12, 14, 16, 18]:
    N = 10**logN
    q0 = max(2, round(N**(4/15))); X = round(N**(2/5)); K = max(4, round(N**(1/10)))
    a = max(1, int(math.isqrt(X//q0)))           # largest a (tightest curvature)
    B = max(int(math.isqrt(X*q0)), X//a)
    e1 = phase_err(N, a, B, K, 1)
    eK = phase_err(N, a, B, K, K)
    mk1 = largest_valid_K(N, a, B, 1)
    mkK = largest_valid_K(N, a, B, K if False else K, )  # placeholder; recompute below
    # largest valid K independent of the K we plug into stride: use stride=that K.
    # For stride-K the stride equals the block length, so sweep K with s=K:
    def maxK_strideK(N,a,B,thr=mpf(1)/12,Kmax=200):
        best=0
        for KK in range(2,Kmax+1):
            if phase_err(N,a,B,KK,KK)<=thr: best=KK
            else: break
        return best
    mkK = maxK_strideK(N,a,B)
    print(f"1e{logN:<5} {K:>4} {a:>4} {B:>10} {mp.nstr(e1,4):>14} {mp.nstr(eK,4):>14} "
          f"{mk1:>8} {mkK:>8}")

print()
print("Exponent of largest valid K (as N^e) at the top shell:")
print("  stride-1 : Na K^8 <= B^7  -> K <= (B^7/(Na))^{1/8}")
print("  stride-K : Na K^16<= B^7  -> K <= (B^7/(Na))^{1/16}")
for logN in [12, 24, 48]:
    N=10.0**logN; q0=N**(4/15); X=N**(2/5)
    a=math.sqrt(X/q0); B=math.sqrt(X*q0)
    K1=(B**7/(N*a))**(1/8); KK=(B**7/(N*a))**(1/16)
    e=lambda v: math.log(v)/math.log(N)
    print(f"  N=1e{logN:g}: stride-1 maxK~N^{e(K1):.4f} (need N^0.1={0.1}); "
          f"stride-K maxK~N^{e(KK):.4f}  "
          f"[K=N^0.1 valid? s1={e(K1)>=0.1}, sK={e(KK)>=0.1}]")
