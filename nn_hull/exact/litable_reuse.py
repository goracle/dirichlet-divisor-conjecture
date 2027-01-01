# Count distinct table keys (q1 mod K, q2 mod K^2, q3 mod K^3, q4 mod K^4) among consecutive blocks (a fixed), vs number of blocks.
import sys
from mpmath import mp, mpf, sqrt, binomial, nint
mp.dps=40
N=mpf(sys.argv[1]); K=int(sys.argv[2]); B0=int(float(sys.argv[3])); nb=int(sys.argv[4]); a=int(sys.argv[5])
cb=[binomial(mpf(1)/2,j) for j in range(1,5)]
keys=set(); keys4=set(); q4s=set()
for i in range(nb):
    B=B0+i*K; A=2*sqrt(N*a*B); rho=mpf(K)/B
    q=[int(nint(A*cb[j-1]*rho**j)) for j in range(1,5)]
    keys.add(tuple(q[j-1]%(K**j) for j in range(1,5))); q4s.add(q[3]%K**4)
    keys4.add(tuple(q[j-1]%(K**j) for j in range(1,4)))
print(f"N={float(N):.0e} K={K} a={a} B0={B0:.1e} blocks={nb}: distinct full keys={len(keys)} ({len(keys)/nb:.3f} of blocks), distinct (q1,q2,q3)={len(keys4)}, distinct q4 mod K^4={len(q4s)}, |q4| ~ {abs(q[3])}; key space K^10={K**10:.1e}")
