"""Exponent ledger for the second-level (m-term) sum of the quadratic-Poisson main term.
Shell v0=N^x. Stationary-phase term m of a block has phase sum_j a_j k^j in the block index k (K=N^k consecutive m),
a_j ~ v0^(2j-1)/N^(j-1) (j=2: v0^3/4N, j=3: v0^5/8N^2, j=4: v0^7/16N^3), alpha_j = a_j K^j: log_N alpha_j = (2j-1)x-(j-1)+jk.
Li-style accounting: key range of coefficient j is min(jk, max(0,log alpha_j)) (q1: k); drop degrees j>J with log alpha_{J+1} <= -tol.
Costs (exponents): lookups = 1-2x-k (total m-terms N/v0^2 over the shell, K per lookup); table = sum of key-range exponents (+ per-entry cost pe);
direct sum below v_lo = N^c. Find min c such that at x=c all of lookups<=c, table<=c (lookups fall as x grows)."""
import numpy as np, sys
tol=float(sys.argv[1]) if len(sys.argv)>1 else 0.25
pe=float(sys.argv[2]) if len(sys.argv)>2 else 0.0   # extra exponent per table entry (0: O(1) per entry; k: K per entry)
def table(x,k,J):
    t=k  # q1 (first-order coefficient mod K, always full)
    for j in range(2,J+1):
        la=(2*j-1)*x-(j-1)+j*k; t+=min(j*k,max(0.0,la))
    return t
def minJ(x,k,Jmax=8):
    for J in range(1,Jmax+1):
        if (2*(J+1)-1)*x-J+(J+1)*k<=-tol: return J
    return None
best=None
for c in np.arange(0.20,0.3334,0.0005):
    ok=False
    for k in np.arange(0.0,0.4,0.0005):
        J=minJ(c,k)
        if J is None: continue
        if 1-2*c-k<=c+1e-12 and table(c,k,J)+pe*0+pe<=c+1e-12:
            ok=(k,J,table(c,k,J)); break
    if ok: best=(c,)+ok; break
print("tol=%g pe=%g : min cost exponent c=%s"%(tol,pe,best))
for c in (0.3214,0.30,0.28,0.26):
    for k in np.arange(0.0,0.4,0.01):
        J=minJ(c,k)
        if J is not None: print("c=%.4f k=%.2f J=%d lookups=%.3f table=%.3f"%(c,k,J,1-2*c-k,table(c,k,J))); 
    print()

# --- per-shell version: each shell x in [c,(1-c)/2] picks the smallest k meeting lookups<=c; table must be <=c on every shell.
def feasible(c,tol_):
    worst=0.0
    for x in np.arange(c,0.5001,0.001):
        k=max(0.0,1-2*x-c)
        if k==0.0: continue
        J=None
        for JJ in range(1,12):
            if (2*(JJ+1)-1)*x-JJ+(JJ+1)*k<=-tol_: J=JJ; break
        if J is None: return False,None
        worst=max(worst,table(x,k,J))
    return worst<=c+1e-9,worst
for tol_ in (0.25,0.5,1.0):
    lo=None
    for c in np.arange(0.20,0.3334,0.0005):
        ok,w=feasible(c,tol_)
        if ok: lo=(round(float(c),4),round(float(w),3)); break
    print("per-shell ledger tol=%g: min c, worst table exponent = %s"%(tol_,lo))
