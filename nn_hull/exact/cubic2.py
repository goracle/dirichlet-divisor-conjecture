# Cubic-phase Poisson block sum with O(1)-cost near-stationary term:
# window of K chirp-cycles around the stationary point by fixed Gauss-Legendre quadrature,
# remainder by the boundary-series (G0-G1+G2) at window edges and block ends.
import numpy as np, sys, time
from cubic import brute
TP=2*np.pi
XS,WS=np.polynomial.legendre.leggauss(24)
def series(x,q,p2,p3):
    d=TP*(-q+2*p2*x-3*p3*x*x); d2=TP*(2*p2-6*p3*x); d3=TP*(-6*p3)
    return -1j/d - d2/d**3 + (-1j)*(d3/d**4-3*d2**2/d**5)   # G0 - G1 + G2
def block2(N,v0,g,Me=3000,K=6.0,npan=None):
    vc=v0+g//2
    ph0=(N%vc)/vc; p1=(N%(vc*vc))/(vc*vc)
    p2=N/float(vc)**3; p3=N/float(vc)**4
    a=-g/2-0.5; b=g/2-0.5
    qwin=max(3e-3,8*np.sqrt(2*p2),1.5*p2*g)
    ms=np.arange(-Me,Me+1); q=p1+ms
    near=np.abs(q)<=qwin
    psi=lambda x,qq:-qq*x+p2*x**2-p3*x**3
    tot=0j; nev=0
    for qq,mm in zip(q[near],ms[near]):
        disc=4*p2*p2-12*p3*qq
        if disc<=0: raise RuntimeError("no stationary point (Airy regime)")
        c=2*qq/(2*p2+np.sqrt(disc))
        ps2=p2-3*p3*c; T=K/np.sqrt(ps2)
        lo=max(a,c-T); hi=min(b,c+T)
        ph=lambda x:np.exp(1j*TP*(psi(x,qq)-(0.5*(mm%2) if False else 0)))
        # -m x: evaluate mod 1 exactly at integer+half points; for window/quad use direct (m small)
        def E(x,mm=mm,qq=qq): return np.exp(1j*TP*(psi(x,qq)-0.0))
        # NOTE: psi uses q=p1+m so -m x is inside psi; x up to g/2 and m small => fine in double
        if hi>lo:
            npn=npan or int(max(4,np.ceil((hi-lo)*np.sqrt(ps2)*1.2)))
            edges=np.linspace(lo,hi,npn+1); h=(edges[1:]-edges[:-1])/2; cc=(edges[1:]+edges[:-1])/2
            X=cc[:,None]+h[:,None]*XS[None,:]; W=h[:,None]*WS[None,:]
            tot+=np.sum(W*E(X)); nev+=X.size
        # remainder via series; pieces [a,lo] and [hi,b]
        if lo>a: tot+=E(lo)*series(lo,qq,p2,p3)-E(a)*series(a,qq,p2,p3)
        if hi<b: tot+=E(b)*series(b,qq,p2,p3)-E(hi)*series(hi,qq,p2,p3)
        if not (hi>lo):
            tot+=E(b)*series(b,qq,p2,p3)-E(a)*series(a,qq,p2,p3)
            if lo>a and hi<b: pass
    # far terms
    fm=~near; qf=q[fm]; mf=ms[fm]
    def endpoint(x):
        d=TP*(-qf+2*p2*x-3*p3*x*x); d2=TP*(2*p2-6*p3*x); d3=TP*(-6*p3)
        return -1j/d - d2/d**3 + (-1j)*(d3/d**4-3*d2**2/d**5)
    def ph(x,mm):
        base=(-p1*x+p2*x**2-p3*x**3); fr=np.where(mm%2!=0,0.5,0.0)
        return TP*(base-fr)
    tot+=np.sum(np.exp(1j*ph(b,mf))*endpoint(b))-np.sum(np.exp(1j*ph(a,mf))*endpoint(a))
    return np.exp(TP*1j*ph0)*tot, int(near.sum()), nev
if __name__=="__main__":
    N=int(sys.argv[1]); v0=int(sys.argv[2]); g=int(sys.argv[3])
    t=time.time(); B=brute(N,v0,g); tb=time.time()-t
    t=time.time(); P,nn,nev=block2(N,v0,g); tp=time.time()-t
    print(f"g={g}: |S|/sqrt g={abs(B)/np.sqrt(g):.3f} err/sqrt g={abs(P-B)/np.sqrt(g):.2e} near={nn} nodes={nev} t_brute={tb:.1f}s t_block={tp:.3f}s")
