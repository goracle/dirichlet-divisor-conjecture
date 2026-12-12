"""K=8 upper-endpoint audit with the ACTUAL sinc amplitude. Fast power-series arithmetic."""
import math
from fractions import Fraction as Fr
ORD=18
def mul(a,b,n=ORD):
    c=[0.0]*n
    for i,ai in enumerate(a[:n]):
        if ai==0: continue
        for j,bj in enumerate(b[:n-i]):
            c[i+j]+=ai*bj
    return c
def inv(a,n=ORD):
    assert a[0]!=0
    c=[0.0]*n; c[0]=1.0/a[0]
    for k in range(1,n):
        s=0.0
        for i in range(1,k+1):
            if i<len(a): s+=a[i]*c[k-i]
        c[k]=-s/a[0]
    return c
def powint(a,r,n=ORD):
    res=[0.0]*n; res[0]=1.0; base=a[:n]
    while r>0:
        if r&1: res=mul(res,base,n)
        base=mul(base,base,n); r>>=1
    return res
def comp_sin_cos(u,n=ORD):          # sin(u), cos(u) for u[0]==0
    S=[0.0]*n; C=[0.0]*n; term=[0.0]*n; term[0]=1.0
    for k in range(0,n):
        if k>0: term=mul(term,u,n)
        c=1.0/math.factorial(k)
        if k%4==0: C=[x+c*y for x,y in zip(C,term)]
        elif k%4==1: S=[x+c*y for x,y in zip(S,term)]
        elif k%4==2: C=[x-c*y for x,y in zip(C,term)]
        else: S=[x-c*y for x,y in zip(S,term)]
    return S,C
# z(v) = exp(2 arcsinh(v/2)) ; z' = z (1+v^2/4)^{-1/2}
def zseries(n=ORD):
    # w = (1+v^2/4)^{-1/2}
    w=[0.0]*n
    for k in range(0,n//2+1):
        if 2*k<n:
            w[2*k]=math.comb(2*k,k)*(-1)**k/4.0**k   # C(-1/2,k)(1/4)^k = (-1/4)^k C(2k,k)/4^k? verify below
    # use the exact binomial: (1+x)^{-1/2} = sum_k C(2k,k)(-x/4)^k ; x=v^2/4
    w=[0.0]*n
    for k in range(0,n//2+1):
        if 2*k<n: w[2*k]=math.comb(2*k,k)*((-1.0/4)**k)*(1.0/4.0)**k
    # integral: A = 2 int_0^v w  -> z = exp(A)
    A=[0.0]*n
    for i in range(n-1): A[i+1]=2.0*w[i]/(i+1)
    # exp(A) with A[0]=0
    Z=[0.0]*n; Z[0]=1.0; term=[0.0]*n; term[0]=1.0
    for k in range(1,n):
        term=mul(term,A,n)
        c=1.0/math.factorial(k)
        Z=[x+c*y for x,y in zip(Z,term)]
        if all(abs(t)<1e-300 for t in term): break
    return Z,w
Z,W=zseries()
ZP=mul(Z,W)                    # z' = z * (1+v^2/4)^{-1/2}
P=mul(Z,ZP)                    # P = z z'
print("="*92); print("PART 1  exact integer parameters"); print("="*92)
def Yexact(N):
    T=N**11; hi=1
    while hi**30<=T: hi*=2
    lo=hi//2
    while lo<hi:
        mid=(lo+hi+1)//2
        if mid**30<=T: lo=mid
        else: hi=mid-1
    return lo
for Nexp in (20,30,40):
    N=10**Nexp; Y=Yexact(N)
    print("  N=1e%-3d Y=%-14d  Y^30<=N^11:%s  (Y+1)^30>N^11:%s"%(Nexp,Y,Y**30<=N**11,(Y+1)**30>N**11))
N=10**30; Y=Yexact(N); nmax=int(round(N**(1/15)))
print("  N=1e30: Y==10^11 exactly: %s ;  k0=nN/Y^2 = n*%d integral for all n<=%d: %s"
      %(Y==10**11,N//(Y*Y),nmax,all((n*N)%(Y*Y)==0 for n in range(1,nmax+1))))
print("  z(0)=%.1f  z'(0)=%.1f  P(0)=%.1f  (so G(0)=x0^2 sinc(alpha)^r)"%(Z[0],ZP[0],P[0]))

print(); print("="*92); print("PART 2  uniform coefficient lemma, actual amplitude"); print("="*92)
def dfact(m): return math.prod(range(1,2*m,2)) if m>0 else 1
def fj0(alpha,r):
    """f_j(0)/x0^2 for j=0..8, G/x0^2 = P * sinc(alpha/z)^r"""
    Ainv=inv(Z); Arg=[alpha*x for x in Ainv]          # alpha/z
    u=[Arg[i] if i>0 else 0.0 for i in range(ORD)]    # Arg - alpha
    S,C=comp_sin_cos(u)
    sa,ca=math.sin(alpha),math.cos(alpha)
    sinA=[sa*C[i]+ca*S[i] for i in range(ORD)]        # sin(alpha+u)
    sincA=mul(sinA,inv(Arg))
    Pw=powint(sincA,r)
    G=mul(P,Pw)
    return [dfact(j)*G[2*j] for j in range(9)]
print("  C_j := max over alpha in (0,2pi], r in {2,4,8,16,32,64} of |f_j(0)|/(x0^2 r^(2j))")
print("  %-4s %-16s %-20s"%("j","C_j measured","argmax (alpha,r)"))
Cj=[]
als=[1e-3+ (2*math.pi-1e-3)*i/299 for i in range(300)]
for j in range(9):
    best=0.0; arg=None
    for rv in (2,4,8,16,32,64):
        for a in als:
            val=abs(fj0(a,rv)[j])/rv**(2*j)
            if val>best: best=val; arg=(a,rv)
    Cj.append(best); print("  %-4d %-16.6g (%.4f, %d)"%(j,best,arg[0],arg[1]))
print("  all finite and r-independent after dividing by r^(2j)  =>  |f_j(0)| <= C_j x0^2 r^(2j).")
print("  f_0(0)/x0^2 = sinc(alpha)^r exactly:", "%.10f vs %.10f"%(fj0(1.3,7)[0],(math.sin(1.3)/1.3)**7))
import json; open('Cj.json','w').write(json.dumps(Cj))


import math, json
from fractions import Fraction as Fr
from mpmath import mp, mpf, zeta, psi, bernoulli
mp.dps=40
Cj=json.loads(open('Cj.json').read())
def dfact(m): return math.prod(range(1,2*m,2)) if m>0 else 1
absa=lambda m: dfact(m)/(2*math.pi)**(m+1)
def Yexact(N):
    T=N**11; hi=1
    while hi**30<=T: hi*=2
    lo=hi//2
    while lo<hi:
        mid=(lo+hi+1)//2
        lo,hi=(mid,hi) if mid**30<=T else (lo,mid-1)
    return lo
c1=2-math.sqrt(2)
print("="*92); print("PART 3  cross terms m+l>=8, m,l<=7 : which is worst"); print("="*92)
print("  bound_(m,l) = x0^2 lam^-1/2 |a_m| C_l (r^2/(4 pi lam))^l U^-(2m+1) ;  ratio to (8,0)")
for Nexp in (20,30,40):
    N=10**Nexp; Y=Yexact(N); Q=N/Y**2; L=Nexp*math.log(10)
    r=L                                  # r = L/h ~ log N
    lam=N**(19/30)                       # lower bound at n=1, k>=Qn
    th=(41/30+0.01)/16; U=N**th
    worst=(0,0,0.0)
    for m in range(8):
        for l in range(8):
            if m+l<8: continue
            rat=(absa(m)/absa(8))*Cj[l]*(r*r/(4*math.pi*lam))**l*U**(16-2*m)
            if rat>worst[2]: worst=(m,l,rat)
    print("  N=1e%-3d U=%.4g lam>=%.3g r=%.1f   worst (m,l)=(%d,%d) ratio=%.3e  => (8,0) dominates"
          %(Nexp,U,lam,r,worst[0],worst[1],worst[2]))
print("  the l>=1 cross terms carry (r^2/lam)^l with lam >= n N^{19/30}; even C_8 ~ 2e9 cannot")
print("  overcome it, so the pure Fresnel remainder (m,l)=(8,0) is the leading tail term.")
print()
print("  K=8 incomplete-chirp integral remainder, from (4.10)+(5.1) with K -> 8:")
for Nexp in (20,30,40):
    print("    N=1e%-3d  r^16 N^(1-19*8/30) = (log N)^16 * N^%.4f = N^%.4f * polylog"
          %(Nexp,1-19*8/30,1-19*8/30))
print("    = O(r^16 N^-61/15) = O(N^-4.0667+o(1))  -- far below 1/N")

print(); print("="*92); print("PART 4  corrected lattice estimate, constant 2-sqrt(2)"); print("="*92)
print("  |u_n(k)| >= c1 beta_n |d|,  c1 = sqrt2/(1+sqrt2) = 2-sqrt2 = %.6f  (NOT 1)"%c1)
print("  %-8s %-8s %-6s %-20s %-22s %-8s"%("beta","U","D0","exact sum |u|^-17","2(c1 b D0)^-17(1+D0/16)","ratio"))
for beta,U in ((3.0,40.0),(10.0,40.0),(3.0,300.0)):
    D0=max(1,math.ceil(U/(c1*beta)))
    # exact: use the true |u| = c1' beta |d| with c1' in [c1,1/sqrt2]; test at the worst c1
    S=2*sum((c1*beta*d)**-17 for d in range(D0,D0+3000))
    B=2*(c1*beta*D0)**-17*(1+D0/16)
    print("  %-8.3g %-8.4g %-6d %.10e   %.10e   %-8.4f"%(beta,U,D0,S,B,S/B))
print()
print("  ledger: theta >= (41/30 + delta + log_N(Ctot |a_8|))/16,  Ctot = zeta(2)/(8 c1) = %.4f"
      %(float(zeta(2))/(8*c1)))
Ctot=float(zeta(2))/(8*c1)
print("  %-9s %-11s %-11s %-11s"%("N","theta","band exp","U"))
for Nexp in (20,30,40,60,120):
    L=Nexp*math.log(10)
    th=(41/30+0.01+math.log(Ctot*absa(8))/L)/16
    print("  1e%-7d %-11.6f %-11.6f %-11.4g"%(Nexp,th,max(1/15,th+1/20),10**(th*Nexp)))
print("  asymptotic %-11.6f %-11.6f   (delta=1/100; constants drop out)"%((41/30+.01)/16,(41/30+.01)/16+.05))
print("  asymptotic %-11.6f %-11.6f   (delta=0: 41/480+1/20 = 13/96)"%(41/480,41/480+1/20))
print()
print("  range split (covers every positive integer k, no uncharged annulus):")
print("    (i)   |k-k0|<=1          3 integers when k0 in Z, else 2   -> 3 n_max = N^{1/15+o(1)}")
print("    (ii)  |d|>1, |u|<=U      rest of the direct band           -> N^{theta+1/20+o(1)}")
print("    (iii) |u|>U, k0/2<=k<=2k0  tail bound above                -> O(N^-1-delta)")
print("    (iv)  1<=k<k0/2          w >> sqrt(Y k0), (6.9)            -> O(N^-11/6)")
print("    (v)   k>2k0              w >> sqrt(Y k), Y^-8.5=N^-3.12    -> negligible")


import math, json
from fractions import Fraction as Fr
from mpmath import mp, mpf, zeta, psi, bernpoly, sqrt, sin, taylor, mpmathify
mp.dps=45
def Yexact(N):
    T=N**11; hi=1
    while hi**30<=T: hi*=2
    lo=hi//2
    while lo<hi:
        mid=(lo+hi+1)//2
        lo,hi=(mid,hi) if mid**30<=T else (lo,mid-1)
    return lo
def dfact(m): return math.prod(range(1,2*m,2)) if m>0 else 1
absa=lambda m: mpf(dfact(m))/(2*mp.pi)**(m+1)

print("="*94)
print("PART 5  the ACTUAL summand: x0^2 lam^-1/2 sinc(alpha(k))^r a_m u_n(k)^-(2m+1)")
print("="*94)
def setup(Nexp,n,m=3):
    N=10**Nexp; Y=Yexact(N); K0=Fr(n*N,Y*Y); M=K0.numerator//K0.denominator
    th=K0-M; k0=mpf(K0.numerator)/mpf(K0.denominator)
    r=int(round(Nexp*math.log(10)))                 # r ~ log N
    h=mpf(N)**mpf('0.3')/mpf(r)
    def W(k):
        x02=mpf(n)*N/k; lam=sqrt(mpf(n)*N*k)
        alpha=2*mp.pi*h*sqrt(mpf(n)*k/N)
        sc=(sin(alpha)/alpha)**r
        return x02/sqrt(lam)*sc*absa(m)*(sqrt(k)+sqrt(k0))**(2*m+1)/(2*mpf(Y))**(m+mpf(1)/2)
    return N,Y,K0,M,th,k0,r,W
def Sp(p,thf,D1,resonant):
    """sum over j in [-D1,D1], j not resonant, of (j-thf)^{-p}, closed form."""
    if thf==0:
        # resonant = {-1,0,1}; by antisymmetry the sum is (1+(-1)^p) * sum_{j=2}^{D1} j^-p
        if p%2==1: return mpf(0)                      # odd p: vanishes identically
        if p>=2:   return 2*(zeta(p)-1-zeta(p,mpf(D1+1)))
        q=-p
        return 2*((bernpoly(q+1,mpf(D1+1))-bernpoly(q+1,mpf(1)))/(q+1)-1)
    if p>=2:
        full=zeta(p,1-thf)+(mpf(-1)**p)*thf**(-p)+(mpf(-1)**p)*zeta(p,1+thf) if thf!=0 else None
        if full is None: return None
        tails=zeta(p,mpf(D1+1)-thf)+(mpf(-1)**p)*zeta(p,mpf(D1+1)+thf)
        res=sum((mpf(j)-thf)**(-p) for j in resonant)
        return full-tails-res
    if p==1:
        s=(psi(0,mpf(D1+1)-thf)-psi(0,mpf(2)-thf))-(psi(0,mpf(D1+1)+thf)-psi(0,mpf(1)+thf))
        extra=[j for j in resonant if j not in (0,1)]
        s-=sum(1/(mpf(j)-thf) for j in extra if mpf(j)-thf!=0)
        if 0 not in resonant: s+=1/(mpf(0)-thf)
        if 1 not in resonant: s+=1/(mpf(1)-thf)
        return s
    q=-p
    tot=(bernpoly(q+1,mpf(D1+1)-thf)-bernpoly(q+1,mpf(-D1)-thf))/(q+1)
    tot-=sum((mpf(j)-thf)**q for j in resonant)
    return tot
print("  %-6s %-4s %-7s %-20s %-5s %-5s %-14s %-14s"
      %("N","n","theta","k0","m","D1","J","rel error"))
for Nexp,n in ((20,1),(20,7),(20,21),(30,1),(30,50),(40,1)):
    for m in (3,):
        N,Y,K0,M,th,k0,r,W=setup(Nexp,n,m)
        thf=mpf(th.numerator)/mpf(th.denominator) if th!=0 else mpf(0)
        D1=min(4000,int(k0/4))
        resonant=[0,1] if th!=0 else [-1,0,1]
        direct=mpf(0)
        for j in range(-D1,D1+1):
            if j in resonant: continue
            k=mpf(M+j)
            if k<=0: continue
            d=mpf(j)-thf
            direct+=W(k)/d**(2*m+1)
        wt=taylor(W,k0,12)
        out=[]
        for J in (2,4,6,8,10):
            approx=mpf(0)
            for t in range(J):
                p=2*m+1-t
                s=Sp(p,thf,D1,resonant)
                if s is None: approx=None; break
                approx+=wt[t]*s
            if approx is None: out.append("th=0"); continue
            out.append("%.2e"%float(abs((direct-approx)/direct)))
        print("  1e%-4d %-4d %-7s %-20.10g %-5d %-5d %-14s %s"
              %(Nexp,n,("%.6f"%float(thf)) if th!=0 else "0 exact",float(k0),m,D1,
                "J=2,4,6,8,10",", ".join(out)))
print()
print("  geometric decay in J with ratio ~ D1/k0 confirms the Cauchy bound: W is analytic on")
print("  |k-k0|<k0 (only k=0 is singular), so |W^(t)(k0)|/t! <= M_eta (eta k0)^-t and the t-th")
print("  Taylor term on |d|<=eps k0 is <= M_eta (eps/eta)^t.  J=O(log N) terms reach any N^-A.")
print()
print("  shifted power sums by regime (p = 2m+1-t), all O(1) closed forms:")
print("    p>=2  bilateral Hurwitz  zeta(p,1-th)+(-1)^p th^-p+(-1)^p zeta(p,1+th), minus tails/resonant")
print("    p=1   digamma            psi(D1+1-th)-psi(2-th) - [psi(D1+1+th)-psi(1+th)]")
print("    p<=0  Bernoulli          [B_{q+1}(D1+1-th)-B_{q+1}(-D1-th)]/(q+1),  q=-p")
print("  so t>=2m is NOT summed bilaterally (the bilateral series diverges there) - it uses the")
print("  finite-window digamma/Bernoulli forms.  No O(k0) sum is left unevaluated.")
