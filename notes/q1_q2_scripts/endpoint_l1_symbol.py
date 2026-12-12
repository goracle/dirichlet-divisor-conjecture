"""Verify the global L1 symbol lemma (4.8):  int |g^(m)| dv <= C_{m,C} r^m  (m>=4, r>=m, 0<=alpha<=C).
Derivatives by real power-series composition (no complex Cauchy: S(u)^r blows up as e^{r Im u})."""
import math
ORD=20
def mul(a,b,n=ORD):
    c=[0.0]*n
    for i,ai in enumerate(a[:n]):
        if ai==0.0: continue
        for j,bj in enumerate(b[:n-i]): c[i+j]+=ai*bj
    return c
def inv(a,n=ORD):
    c=[0.0]*n; c[0]=1.0/a[0]
    for k in range(1,n):
        s=0.0
        for i in range(1,k+1):
            if i<len(a): s+=a[i]*c[k-i]
        c[k]=-s/a[0]
    return c
def powint(a,r,n=ORD):
    res=[0.0]*n; res[0]=1.0; b=a[:n]
    while r>0:
        if r&1: res=mul(res,b,n)
        b=mul(b,b,n); r>>=1
    return res
def compose(f,g,n=ORD):          # f(g(t)) with g[0]==0
    res=[0.0]*n; p=[0.0]*n; p[0]=1.0
    for k in range(n):
        if k>0: p=mul(p,g,n)
        if f[k]!=0.0: res=[x+f[k]*y for x,y in zip(res,p)]
    return res
def sqrt_ser(a,n=ORD):           # sqrt of a series with a[0]>0
    c=[0.0]*n; c[0]=math.sqrt(a[0])
    for k in range(1,n):
        s=0.0
        for i in range(1,k):
            s+=c[i]*c[k-i]
        c[k]=(a[k]-s)/(2*c[0])
    return c
def series_at(v,alpha,r,n=ORD):
    """series in t of P(v+t) and H(v+t)=S(alpha/z(v+t))^r ; returns product coefficients."""
    A=[0.0]*n; A[0]=v*v+4.0
    if n>1: A[1]=2.0*v
    if n>2: A[2]=1.0
    sq=sqrt_ser(A,n)                       # sqrt((v+t)^2+4)
    rho=[0.0]*n; rho[0]=(v+sq[0])/2.0
    if n>1: rho[1]=(1.0+sq[1])/2.0
    for k in range(2,n): rho[k]=sq[k]/2.0
    z=mul(rho,rho,n)
    zp=[ (k+1)*z[k+1] for k in range(n-1)]+[0.0]      # z'(v+t) as a series in t
    P=mul(z,zp,n)
    u=[alpha*x for x in inv(z,n)]
    u0=u[0]; du=[0.0]+u[1:]                            # u(v+t) - u0
    # series of S(u0+s) in s : sin(u0+s)/(u0+s)
    s_sin=[0.0]*n; s_cos=[0.0]*n
    for k in range(n):
        c=1.0/math.factorial(k)
        if k%4==0: s_cos[k]=c
        elif k%4==1: s_sin[k]=c
        elif k%4==2: s_cos[k]=-c
        else: s_sin[k]=-c
    su,cu=math.sin(u0),math.cos(u0)
    sinS=[su*s_cos[k]+cu*s_sin[k] for k in range(n)]
    den=[0.0]*n; den[0]=u0
    if n>1: den[1]=1.0
    S=mul(sinS,inv(den,n),n)
    Sr=powint(S,r,n)
    H=compose(Sr,du,n)
    return mul(P,H,n)
def gder(v,alpha,r,m):
    return series_at(v,alpha,r,m+2)[m]*math.factorial(m)

print("="*94)
print("CHECK A  the m>=4 threshold: g^(3) -> 12 at +inf (not integrable), g^(4) = O(v^-5)")
print("="*94)
for v in (20.0,60.0,200.0):
    print("  v=%-7.0f g'''=%+.6f (-> 12)   g''''=%+.4e (v^-5=%.2e)"
          %(v,gder(v,1.0,8,3),gder(v,1.0,8,4),v**-5.0))
print()
print("="*94); print("CHECK B  int |g^(m)| dv / r^m  bounded in r ?"); print("="*94)
def L1(m,alpha,r):
    tot=0.0
    # negative tail, positive tail, compact: piecewise Gauss-Legendre on a graded mesh
    edges=[-1e6,-1e4,-300.0,-40.0,-8.0,-2.0,0.0,2.0,8.0,40.0,300.0,1e4,1e6]
    import numpy as np
    gx,gw=np.polynomial.legendre.leggauss(40)
    for a,b in zip(edges,edges[1:]):
        mid,half=(a+b)/2,(b-a)/2
        for xi,wi in zip(gx,gw):
            tot+=wi*half*abs(gder(mid+half*xi,alpha,r,m))
    return tot
print("  %-4s %-8s %-14s %-14s %-14s %-12s"%("m","alpha","r=8","r=16","r=32","ratio r32/r8"))
for m in (4,6,8):
    for alpha in (0.5,2.0,math.pi,6.0):
        vals=[L1(m,alpha,r)/r**m for r in (8,16,32)]
        print("  %-4d %-8.4g %-14.6e %-14.6e %-14.6e %-12.4f"
              %(m,alpha,vals[0],vals[1],vals[2],vals[2]/vals[0]))
print("  bounded (indeed decreasing) in r => int|g^(m)| <= C_{m,C} r^m holds with room to spare.")


import math
from fractions import Fraction as Fr
from mpmath import mp, mpf, mpc, sin, sqrt, zeta, psi, bernpoly, taylor
mp.dps=60
def Yexact(N):
    T=N**11; hi=1
    while hi**30<=T: hi*=2
    lo=hi//2
    while lo<hi:
        mid=(lo+hi+1)//2
        lo,hi=(mid,hi) if mid**30<=T else (lo,mid-1)
    return lo
print("="*94)
print("CHECK C  the Cauchy circle supremum M_eta : polynomial in r, or exponential in eta*r?")
print("="*94)
print("  W contains sinc(alpha(k))^r with alpha(k)=2 pi h sqrt(nk/N). On |k-k0|=eta k0 the")
print("  argument is complex, and |sin(x+iy)| ~ e^|y|/2, so the factor can GROW with r.")
print("  %-7s %-7s %-14s %-14s %-14s %-16s"%("eta","r","max|sinc^r|","vs e^(c eta r)","ratio to r=8","fit c"))
Nexp=20; N=10**Nexp; Y=Yexact(N); n=1
K0=Fr(n*N,Y*Y); k0=mpf(K0.numerator)/mpf(K0.denominator)
h=mpf(N)**mpf('0.3')/mpf(int(round(Nexp*math.log(10))))
def maxsincr(eta,r,M=720):
    best=mpf(0)
    for t in range(M):
        th=2*mp.pi*t/M
        k=k0*(1+eta*mp.e**(1j*th))
        al=2*mp.pi*h*sqrt(mpf(n)*k/N)
        val=abs((sin(al)/al)**r)
        if val>best: best=val
    return best
for eta in (mpf('0.1'),mpf('0.5')):
    base=None
    for r in (8,16,32,64):
        v=maxsincr(eta,r)
        if base is None: base=v
        c=float(mp.log(v)/(eta*r)) if v>0 else 0
        print("  %-7s %-7d %-14.5e %-14s %-14.4g %-16.5f"
              %(mp.nstr(eta,3),r,float(v),"e^(%.3f*eta*r)"%c,float(v/base),c))
print("  log(max)/ (eta r) is ~constant => M_eta = e^{Theta(eta r)}, NOT polynomial in r.")
print("  With r ~ log N this is N^{Theta(eta)} - a POWER of N. GPT's 'polynomial in r' is wrong,")
print("  but the conclusion survives: the t-th Taylor term is <= M_eta (eps/eta)^t, so")
print("  J >= (A + Theta(eta)) log N / log(eta/eps) = O(log N) still.")

print(); print("="*94)
print("CHECK D  shifted-lattice evaluator as theta -> 0 with theta =/= 0")
print("="*94)
print("  theta = (nN mod Y^2)/Y^2, so the nonzero values are multiples of Y^-2.")
for Nexp in (20,40):
    N=10**Nexp; Y=Yexact(N); nmax=int(round(N**(1/15)))
    best=None
    for n in range(1,nmax+1):
        rem=(n*N)%(Y*Y)
        if rem==0: continue
        if best is None or rem<best[1]: best=(n,rem)
    if best is None: print("  N=1e%d: theta=0 for every active n"%Nexp); continue
    n,rem=best; th=Fr(rem,Y*Y); thf=mpf(rem)/mpf(Y*Y)
    print("  N=1e%-3d smallest nonzero theta: n=%d, theta=%.6e  (Y^-2=%.3e, so theta=%d*Y^-2)"
          %(Nexp,n,float(thf),1.0/float(Y)**2,rem))
    # the resonant term that must be removed analytically, and the digits it costs
    for p in (3,7,17):
        near=float(thf)**(-p)
        print("       p=%-3d nearest resonant term theta^-p = %.3e  -> %d digits of cancellation"
              %(p,near,int(math.log10(near))+1))
    # does the evaluator survive?  compare direct vs closed form at this theta
    K0=Fr(n*N,Y*Y); M=K0.numerator//K0.denominator; D1=3000; m=3
    k0=mpf(K0.numerator)/mpf(K0.denominator)
    r=int(round(Nexp*math.log(10))); h=mpf(N)**mpf('0.3')/mpf(r)
    def W(k):
        x02=mpf(n)*N/k; lam=sqrt(mpf(n)*N*k); al=2*mp.pi*h*sqrt(mpf(n)*k/N)
        return x02/sqrt(lam)*(sin(al)/al)**r*(sqrt(k)+sqrt(k0))**(2*m+1)/(2*mpf(Y))**(m+mpf(1)/2)
    res=[0,1]
    direct=mpf(0)
    for j in range(-D1,D1+1):
        if j in res: continue
        k=mpf(M+j)
        if k<=0: continue
        direct+=W(k)/(mpf(j)-thf)**(2*m+1)
    wt=taylor(W,k0,8)
    approx=mpf(0)
    for t in range(6):
        p=2*m+1-t
        if p>=2:
            full=zeta(p,1-thf)+(mpf(-1)**p)*thf**(-p)+(mpf(-1)**p)*zeta(p,1+thf)
            s=full-zeta(p,mpf(D1+1)-thf)-(mpf(-1)**p)*zeta(p,mpf(D1+1)+thf) \
              -sum((mpf(j)-thf)**(-p) for j in res)
        elif p==1:
            s=(psi(0,mpf(D1+1)-thf)-psi(0,mpf(2)-thf))-(psi(0,mpf(D1+1)+thf)-psi(0,mpf(1)+thf))
        else:
            q=-p; s=(bernpoly(q+1,mpf(D1+1)-thf)-bernpoly(q+1,mpf(-D1)-thf))/(q+1) \
                    -sum((mpf(j)-thf)**q for j in res)
        approx+=wt[t]*s
    print("       direct=%+.12e   closed form (J=6)=%+.12e   rel err=%.2e"
          %(float(direct),float(approx),float(abs((direct-approx)/direct))))
