"""Exponent ledger including harmonics h<=H=N^etaH for the sawtooth (exceptional v cost N^(1/2-etaH) = Li-type factoring).
Harmonic h=N^eta: m-terms per shell x: h N^(1-2x); Legendre scaling a_j(h)=a_j h^(1-j): log alpha_j(h)=(2j-1)x-(j-1)+jk-(j-1)eta.
Tables are universal in (K,q); per dyadic h-class choose K_h; each table <= c. Boundary layer: first-level blocks N^(x-gamma) x sum_h sqrt(h c2).
Feasible(c): etaH=1/2-c; every eta in [0,etaH], every shell x in [c,1/2] has k with lookups<=c, table<=c, tail alpha_{J+1}<=N^-tol."""
import numpy as np, sys
tol=0.25; gmax=float(sys.argv[1]) if len(sys.argv)>1 else 0.2
def la(j,x,k,eta): return (2*j-1)*x-(j-1)+j*k-(j-1)*eta
def tab(x,k,eta,J): return k+sum(min(j*k,max(0.0,la(j,x,k,eta))) for j in range(2,J+1))
def best_k(x,eta,c):
    for k in np.arange(0.0,0.45,0.002):
        look=eta+1-2*x-k
        if look>c+1e-9: continue
        if k==0.0: return 0.0
        J=None
        for JJ in range(1,12):
            if la(JJ+1,x,k,eta)<=-tol: J=JJ;break
        if J is None: continue
        if tab(x,k,eta,J)<=c+1e-9: return k
    return None
def feasible(c):
    etaH=0.5-c
    for x in np.arange(c,0.5001,0.004):
        for eta in np.arange(0,etaH+1e-9,0.01):
            if best_k(x,eta,c) is None: return False,("no k at x=%.3f eta=%.2f"%(x,eta))
    # boundary layer at shell x=c: blocks N^(x-gamma) * H^(3/2) sqrt(c2)
    bl=c-gmax+1.5*etaH+(1-3*c)/2
    if bl>c+1e-9: return False,"boundary layer %.3f > c (gamma<=%.2f)"%(bl,gmax)
    return True,""
for c in np.arange(0.20,0.5,0.0025):
    ok,why=feasible(c)
    if ok: print("gmax=%.2f: min feasible c = %.4f (etaH=%.4f), Li 0.3214, Sladkey 0.3333"%(gmax,c,0.5-c)); break
    last=(c,why)
else: print("none found, last:",last)
print("diag at c=0.3214:",feasible(0.3214)[1], "| at 0.3333:",feasible(1/3)[1],"| at 0.3929:",feasible(11/28)[1])
