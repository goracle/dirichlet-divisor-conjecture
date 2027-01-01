# Block sum S=sum_{j<g} e(N/(v0+j)) by Poisson with cubic-phase terms. Center vc=v0+g/2 (g even).
import numpy as np, sys, time
TP=2*np.pi
def brute(N,v0,g):
    s=0j
    j=np.arange(g,dtype=np.float64)
    # exact fractions via python ints in chunks
    ph=np.array([ (N % (v0+int(x)))/(v0+int(x)) for x in range(g)])
    return np.exp(TP*1j*ph).sum()
def block(N,v0,g,Me=3000,cyc_panel=6.0,qwin=None,order=3):
    vc=v0+g//2
    ph0=(N%vc)/vc
    p1=(N%(vc*vc))/(vc*vc)
    p2=N/float(vc)**3; p3=N/float(vc)**4
    a=-g/2-0.5; b=g/2-0.5
    # terms m: q_m = p1+m ; Psi(x)=-q x + p2 x^2 - p3 x^3
    sgn=lambda m:(-1.0)**m
    tot=0j
    # near window
    if qwin is None: qwin=max(3e-3, 8*np.sqrt(abs(2*p2)), 1.5*p2*g)
    ms=np.arange(-Me,Me+1)
    q=p1+ms
    near=np.abs(q)<=qwin
    def psi(x,qq): return -qq*x+p2*x**2-p3*x**3
    def dpsi(x,qq): return -qq+2*p2*x-3*p3*x**2
    # quadrature for near terms
    for qq in q[near]:
        cyc=abs(psi(b,qq)-psi(a,qq))+abs(p2*g*g)+abs(qq)*g
        npan=int(max(8,cyc/cyc_panel*4))
        xs,ws=np.polynomial.legendre.leggauss(24)
        edges=np.linspace(a,b,npan+1); h=(edges[1:]-edges[:-1])/2; c=(edges[1:]+edges[:-1])/2
        X=(c[:,None]+h[:,None]*xs[None,:]); W=h[:,None]*ws[None,:]
        # phase mod 1 stays accurate: psi value moderate (<1e5) fine
        tot+=np.sum(W*np.exp(TP*1j*psi(X,qq)))
    # endpoint terms
    fm=~near; qf=q[fm]; mf=ms[fm]
    def endpoint(x):
        d=TP*dpsi(x,qf); d2=TP*(2*p2-6*p3*x); d3=TP*(-6*p3)
        G0=-1j/d; G1=d2/d**3; G2=-1j*(d3/d**4-3*d2**2/d**5)
        return G0-G1+G2
    # phase of e^{i Phi(x)} at endpoints, with m contribution: psi_m(x)=psi_0(x) - m x where q=p1+m => handled via qf; compute mod 1 carefully
    def ph(x,mm):
        base=(-p1*x+p2*x**2-p3*x**3)          # moderate
        # -m*x mod 1 exactly: x half-integer
        frac_mx=np.where(mm%2!=0,0.5,0.0)
        return TP*(base-frac_mx)  # -m x: x=k+1/2 -> m x = m k + m/2 ; m k integer
    tot+=np.sum(np.exp(1j*ph(b,mf))*endpoint(b)) - np.sum(np.exp(1j*ph(a,mf))*endpoint(a))
    return np.exp(TP*1j*ph0)*tot, int(near.sum())
if __name__=="__main__":
    N=int(sys.argv[1]); v0=int(sys.argv[2]); g=int(sys.argv[3])
    t=time.time(); B=brute(N,v0,g); tb=time.time()-t
    t=time.time(); P,nn=block(N,v0,g); tp=time.time()-t
    print(f"N={N:.3g} v0={v0} g={g}: |S_brute|/sqrt(g)={abs(B)/np.sqrt(g):.4f}  |S_poisson-S|/sqrt(g)={abs(P-B)/np.sqrt(g):.2e}  near={nn}  t_brute={tb:.1f}s t_block={tp:.2f}s")
