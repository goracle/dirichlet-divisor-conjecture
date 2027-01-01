import sys, numpy as np
import litable as L
N=int(float(sys.argv[1])); B0=int(float(sys.argv[2])); a=1
for K in [8,16,32,48,64,96,128]:
    errs=[]
    for i in range(4):
        B=B0+i*K*13
        try:
            S,qb=L.block(N,a,B,K,D=20); Sb=L.brute(N,a,B,K)
            errs.append(abs(S-Sb)/max(abs(Sb),1e-30))
        except Exception as e: errs.append(float('nan'))
    cur=(K**10)/(B**9/(N*a))
    print(f"K={K}: rel err table-vs-brute median {np.median(errs):.1e} max {np.max(errs):.1e} ; curvature ratio K^10 / (B^9/(N a)) = {cur:.2e}",flush=True)
