# Table-free evaluation of S=sum_{k=0}^{K-1} e(F(k)), F(x)=sum_{j=1..4} c_j x^j (real cycles), by Poisson:
# S=sum_m int_{-1/2}^{K-1/2} e(F(x)-m x)dx. Window quadrature (K0 chirp cycles) at each stationary point, boundary series elsewhere.
import numpy as np, time, sys
TP=2*np.pi; XS,WS=np.polynomial.legendre.leggauss(24)
def F(x,c): return c[0]*x+c[1]*x**2+c[2]*x**3+c[3]*x**4
def d1(x,c): return c[0]+2*c[1]*x+3*c[2]*x**2+4*c[3]*x**3
def d2(x,c): return 2*c[1]+6*c[2]*x+12*c[3]*x**2
def d3(x,c): return 6*c[2]+24*c[3]*x
def series(x,m,c):
    d=TP*(d1(x,c)-m); e2=TP*d2(x,c); e3=TP*d3(x,c)
    return -1j/d - e2/d**3 + (-1j)*(e3/d**4-3*e2**2/d**5)
def poly_sum(c,K,Kc=6.0,Mextra=3000):
    a,b=-0.5,K-0.5
    xs=np.linspace(a,b,4001); dv=d1(xs,c); lo,hi=dv.min(),dv.max()
    ms=np.arange(int(np.floor(lo))-Mextra,int(np.ceil(hi))+Mextra+1)
    tot=0j; nodes=0; nstat=0
    far=[]
    for m in ms:
        # stationary points of F'(x)=m in [a,b]
        p=np.array([4*c[3],3*c[2],2*c[1],c[0]-m]); r=np.roots(p[np.nonzero(p)[0][0]:]) if np.any(p) else []
        roots=sorted([x.real for x in r if abs(x.imag)<1e-9*max(1,abs(x)) and a-1<=x.real<=b+1])
        if not roots: far.append(m); continue
        nstat+=len(roots)
        # cut [a,b] into window pieces around roots
        cuts=[]
        for x0 in roots:
            ps=abs(d2(x0,c))/2
            if ps<1e-12: ps=1e-12
            T=Kc/np.sqrt(ps); cuts.append((max(a,x0-T),min(b,x0+T)))
        cuts.sort(); merged=[]
        for l,h in cuts:
            if h<=l: continue
            if merged and l<=merged[-1][1]: merged[-1][1]=max(merged[-1][1],h)
            else: merged.append([l,h])
        E=lambda x: np.exp(1j*TP*(F(x,c)-m*x))
        pos=a
        for l,h in merged:
            n=int(max(4,np.ceil((h-l)*np.sqrt(max(abs(d2(0.5*(l+h),c))/2,1e-12))*1.2*Kc/ Kc)))
            n=max(n, int(np.ceil(abs(F(h,c)-F(l,c)-m*(h-l))/1.5))+4)
            ed=np.linspace(l,h,n+1); hh=(ed[1:]-ed[:-1])/2; cc=(ed[1:]+ed[:-1])/2
            X=cc[:,None]+hh[:,None]*XS[None,:]; tot+=np.sum(hh[:,None]*WS[None,:]*E(X)); nodes+=X.size
            if l>pos: tot+=E(l)*series(l,m,c)-E(pos)*series(pos,m,c)
            pos=h
        if pos<b: tot+=E(b)*series(b,m,c)-E(pos)*series(pos,m,c)
    far=np.array(far)
    if len(far):
        def ph(x): return TP*(F(x,c)-far*x)
        tot+=np.sum(np.exp(1j*ph(b))*series(b,far,c))-np.sum(np.exp(1j*ph(a))*series(a,far,c))
    return tot,nstat,nodes
def brute(c,K):
    k=np.arange(K,dtype=np.float64); return np.exp(TP*1j*F(k,c)).sum()
if __name__=="__main__":
    K=int(sys.argv[1]); rng=np.random.default_rng(int(sys.argv[2])); sc=float(sys.argv[3])
    for t in range(6):
        c=[rng.uniform(0,1), sc*rng.uniform(-1,1)/K, sc*rng.uniform(-1,1)/K**2, sc*rng.uniform(-1,1)/K**3]
        t0=time.time(); P,ns,nn=poly_sum(c,K); tp=time.time()-t0; B=brute(c,K)
        print(f"K={K} |S|/sqrtK={abs(B)/np.sqrt(K):.3f} err/sqrtK={abs(P-B)/np.sqrt(K):.1e} stationary pts={ns} nodes={nn} t={tp:.2f}s")
