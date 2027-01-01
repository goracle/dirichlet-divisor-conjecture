import numpy as np
# total cost model: columns v in [V0, sqrt N]; block length g(v)=min(eps^(1/3) v^(4/3) N^(-1/3), v/2); cost/block = 40 + 4*c2*g (stationary terms) Fresnel evals, each ~25 flops
def total(N,eps=1e-3,V0f=1/3):
    V0=N**V0f; v=V0; blocks=0; cost=0
    while v<N**0.5:
        g=max(1.0,min(eps**(1/3)*v**(4/3)*N**(-1/3),v/2)); c2=N/v**3
        nb=40+4*c2*g; cost+=nb*25; blocks+=1; v+=g
    return blocks,cost
Ns=[10.0**k for k in range(14,31,2)]
res=[total(N) for N in Ns]
for N,(b,c) in zip(Ns,res): print(f"N=1e{np.log10(N):.0f} blocks={b:.3g} cost={c:.3g} N^(1/3)={N**(1/3):.3g}")
lN=np.log([N for N in Ns]); 
for i in range(len(Ns)-1): print(f"local exponent blocks {np.log(res[i+1][0]/res[i][0])/np.log(Ns[i+1]/Ns[i]):.3f} cost {np.log(res[i+1][1]/res[i][1])/np.log(Ns[i+1]/Ns[i]):.3f}")
