"""2-D blocks (K x K in (a,b)) vs Li's 1-D blocks.  Exponents of N; diagonal band a~b~sqrt X.

Monomial s^i t^j (e = i+j) of the block phase, scaled: A_e = sqrt(N) X^{(1-e)/2} K^e, exponent
a_e = 1/2 + (1-e)x/2 + e k.  There are e+1 monomials of degree e.
Table:  sum_{e<=d} (e+1) * min(e k, a_e^+).   Queries: x - 2k.   Residual a_{d+1} <= 0.
Shell may be enumerated directly at cost x.  Balance with L = (1-m)/2.
'ideal' = no table (polylog per block): exponent 2/(d+3).
"""
import numpy as np
def a(e,x,k): return 0.5+(1-e)*x/2+e*k
def shell(x,d,ideal):
    best=x
    for k in np.linspace(0,x/2,1501):
        if a(d+1,x,k)>1e-12: continue
        T=0 if ideal else sum((e+1)*min(e*k,max(0,a(e,x,k))) for e in range(1,d+1))
        best=min(best,max(T,x-2*k))
    return best
def overall(d,ideal):
    best=(9.,0.)
    for m in np.linspace(0.28,0.45,171):
        c=max(max(shell(x,d,ideal) for x in np.linspace(0.27,m,8)),(1-m)/2)
        best=min(best,(c,m))
    return best
for d in range(2,7):
    print(d, "2-D table %.4f (m=%.3f)"%overall(d,False), " 2-D ideal %.4f (m=%.3f)"%overall(d,True), " 2/(d+3)=%.4f"%(2/(d+3)))
