import numpy as np
# Two-level model. Region v>=V0: blocks + stationary terms (cost.py). Region v<V0: B-process dual sum over m<=M=N/V0^2,
# phase phi(m)=2 sqrt(N m); block length G=min(eps^(1/3) m^(5/6) N^(-1/6), m/2) (cubic-phase limit), G>=1,
# stationary terms per block ~ 40 + 4*phi''*G, phi''=sqrt(N) m^(-3/2)/ (2*...)~ sqrt(N)*m^-1.5 ; cost 25 flops/term.
def upper(N,V0,eps=1e-3):
    v=V0; cost=0
    while v<N**0.5:
        g=max(1.0,min(eps**(1/3)*v**(4/3)*N**(-1/3),v/2)); cost+=(40+4*(N/v**3)*g)*25; v+=g
    return cost
def dual(N,V0,eps=1e-3):
    M=N/V0**2; m=1.0; cost=0
    while m<M:
        G=max(1.0,min(eps**(1/3)*m**(5/6)*N**(-1/6),m/2)); cost+=(40 if G>1 else 25)+ (4*np.sqrt(N)*m**-1.5*G)*25 if G>1 else 25; m+=G
    return cost
for N in (1e18,1e24,1e30):
    best=None
    for f in np.linspace(0.25,0.5,26):
        V0=N**f; c=upper(N,V0)+dual(N,V0)
        if best is None or c<best[0]: best=(c,f)
    print(f"N=1e{np.log10(N):.0f} best cost {best[0]:.3g} at V0=N^{best[1]:.3f}  log_N cost={np.log(best[0]/25)/np.log(N):.3f} (cost in flops/25)")
