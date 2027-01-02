"""Li ledger with the smoothing width fixed at H=N^h (h=3/10): M=N^(1-2h), near-diagonal shell x=M. Exponents only.
alpha_j = 1/2 + (1-j) x/2 + j k (log_N of the phase change of the j-th Taylor coefficient over a block of K=N^k, X=N^x near-diagonal);
table = sum_j min(jk, max(0,alpha_j)) (q4..: Li's C_X restriction is already inside alpha_j); lookups = x-k; curvature (2R+2)k <= R x - 1."""
import numpy as np
def ledger(h,k,R):
    x=1-2*h
    if (2*R+2)*k>R*x-1+1e-12: return None
    al=[0.5+(1-j)*x/2+j*k for j in range(1,R+1)]
    tab=sum(min(j*k,max(0.0,a)) for j,a in zip(range(1,R+1),al))
    return max(h,x-k,tab),tab,x-k,al
for h in (9/28,0.3):
    best=None
    for R in range(3,14):
        for k in np.arange(0.0,0.3,0.0005):
            r=ledger(h,k,R)
            if r and (best is None or r[0]<best[0]): best=(r[0],r[1],r[2],k,R,r[3])
    print("h=%.4f (M=N^%.4f): best achievable exponent %.4f with k=%.4f R=%d; table %.4f, lookups %.4f; alpha_j(log_N)=%s"%(h,1-2*h,best[0],best[3],best[4],best[1],best[2],np.round(best[5],3)))
# what would be needed to reach 0.3 at h=0.3
h=0.3;x=0.4
print("\nTarget N^0.3 at H=N^0.3: lookups x-k<=0.3 => k>=0.1; curvature => R>=6 at k=0.1")
for k in (0.1,0.12,0.14,0.16,0.18):
    for R in range(3,20):
        if (2*R+2)*k<=R*x-1:
            r=ledger(h,k,R); print("k=%.2f: smallest R=%d, table exponent %.3f (need <=0.3), lookups %.3f, #coefficients with alpha>1: %d"%(k,R,r[1],r[2],sum(a>0 for a in r[3]))); break
    else: print("k=%.2f: curvature restriction unsatisfiable for any R (needs k < x/2 - 1/... )"%k)
