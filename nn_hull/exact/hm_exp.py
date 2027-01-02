"""Two-variable (h,m) block ledger. After Poisson in j, harmonic h (1/h weight) and stationary m give phase
Phi(h,m) = -(m + h c1)^2/(4 h c2) + linear + ..., homogeneous of degree 1, m = 2 h c2 y, y in [0,g].
|d_h^a d_m^b Phi| ~ (1/(4 c2)) a! c_b m^(2-b) h^(-1-a) (b<=2; b>2 vanishes)  =>
log_N alpha_ab = -sigma + (2-b)(sigma+gamma) + (1-a-b) eta + a k1 + b k2,  sigma=log_N c2 = 1-3x.
Blocks K1=N^k1 (<h0=N^eta) x K2=N^k2 inside dyadic class h~N^eta. Keys: linear (1,0),(0,1) full range; others min(K1^a K2^b, max(1,alpha_ab)),
included while alpha_ab > N^-tol. Pairs per class over shell x: h0^2 N^(1-2x); lookups = pairs/(K1 K2). First-level blocks N^(x-gamma)<=N^c => gamma>=x-c.
Exceptional-v factoring N^(1/2-etaH)<=N^c. Feasible(c): every shell x in [c,1/2], class eta in [0,etaH] has (k1<eta-0.01 or eta=0, k2) with lookups<=c, table<=c."""
import numpy as np, sys
tol=0.25
def ok_block(x,eta,c):
    sig=1-3*x; gam=max(0.0,x-c)
    best=None
    for k1 in ([0.0] if eta<0.011 else np.arange(0.0,eta-0.009,0.01)):
        for k2 in np.arange(0.0,0.45,0.01):
            look=2*eta+1-2*x-k1-k2
            if look>c+1e-9: continue
            tb=(k1 if k1>0 else 0)+k2; bad=False
            for b in range(0,3):
                for a in range(0,13):
                    if a+b<2: continue
                    if (a>0 and k1<=0) or (b>0 and k2<=0): continue
                    la=-sig+(2-b)*(sig+gam)+(1-a-b)*eta+a*k1+b*k2
                    if la<=-tol: continue
                    tb+=min(a*k1+b*k2,max(0.0,la))
                    if tb>c+1e-9: bad=True;break
                if bad:break
            if not bad: return (k1,k2,tb)
    return None
def feasible(c):
    etaH=0.5-c
    for x in np.arange(c,0.5001,0.01):
        for eta in np.arange(0,etaH+1e-9,0.02):
            if ok_block(x,eta,c) is None: return False,"no block at x=%.3f eta=%.2f"%(x,eta)
    return True,""
if __name__=="__main__":
    for c in np.arange(0.20,0.5,0.005):
        ok,why=feasible(c)
        if ok: print("(h,m) 2D blocks: min feasible c = %.3f (etaH=%.3f)   [Li 0.3214, 1-var harmonic ledger 0.3325, Sladkey 0.3333]"%(c,0.5-c)); break
    else: print("none")
    for c in (0.30,0.3214,0.3325): print("c=%.4f:"%c,feasible(c)[1] or "feasible")
