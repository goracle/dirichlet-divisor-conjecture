"""Order-8 synchronisation of the Fresnel tail and the incomplete-chirp recurrence."""
import sympy as sp
import math
KMAX=10

print("="*86)
print("PART A  all-order B_j + R_j cancellation, symbolically, for a GENERIC symbol G")
print("="*86)
v,s=sp.symbols('v s', nonzero=True)
# f_l(0) kept as free symbols: the identity must hold for every symbol G
F=[sp.Symbol('f%d'%l) for l in range(KMAX+2)]
def dfact(m):                       # (2m-1)!! with (-1)!! = 1
    if m<=0: return sp.Integer(1)
    return sp.prod([sp.Integer(2*i-1) for i in range(1,m+1)])
# (i) R_j from the recurrence:  f_j = L^j G + C_j,  C_j = sum_{l<j} f_l (-1)^{j-1-l}(2(j-l)-1)!! v^{-2(j-l)}
#     R_j = -s^{j+1} (C_j - f_j(0))/v
def R_from_recurrence(j):
    C=sum(F[l]*(-1)**(j-1-l)*dfact(j-l)*v**(-2*(j-l)) for l in range(j))
    return sp.expand(-s**(j+1)*(C-F[j])/v)
# (ii) the same order collected from (Fresnel tail) x (sum_l s^l f_l(0))
#      tail = sum_m (-1)^m (2m-1)!! s^{m+1} v^{-(2m+1)}
def R_from_product(j):
    return sp.expand(sum((-1)**m*dfact(m)*s**(m+1)*v**(-(2*m+1))*s**(j-m)*F[j-m]
                         for m in range(j+1)))
allok=True
for j in range(0,8):
    a=sp.simplify(sp.expand(R_from_recurrence(j)-R_from_product(j)))
    ok = (a==0)
    allok &= ok
    print("  j=%d  R_j(recurrence) - R_j(Fresnel x stationary) = %-12s  %s"%(j,a,"MATCH" if ok else "FAIL"))
print("  all orders j=0..7 cancel identically for generic G:", allok)
print()
print("  explicit R_j (compare with (3.5) of the chirp-endpoint note):")
for j in range(0,4):
    print("    R_%d = %s"%(j,sp.factor(sp.collect(R_from_recurrence(j),v))))
print()
print("  closed form:  R_j(v) = s^{j+1} sum_{p=0}^{j} (-1)^p (2p-1)!! f_{j-p}(0) v^{-(2p+1)}")
chk=all(sp.simplify(R_from_recurrence(j)
        - sum((-1)**p*dfact(p)*F[j-p]*s**(j+1)*v**(-(2*p+1)) for p in range(j+1)))==0
        for j in range(8))
print("  closed form verified for j=0..7:",chk)

print()
print("="*86)
print("PART B  the order-8 cross terms that must be kept jointly")
print("="*86)
# product of the two truncated series: terms with m<=7, l<=7 but m+l>=8 are NOT cancelled
cross=[(m,l) for m in range(8) for l in range(8) if m+l>=8]
print("  truncating both series at index 7 leaves %d cross terms with total order >= 8:"%len(cross))
print("  smallest surviving power of s: s^%d ; largest singular power: v^-%d"
      %(min(m+l for m,l in cross)+1, max(2*m+1 for m,l in cross)))
print("  these are retained in the joint remainder, never split (each is singular at v=0)")


from mpmath import mp, mpf, pi, exp, quad, cot, diff, factorial, erfc, j as I_, inf, sqrt
import math, sympy as sp
mp.dps=40
def dfac(m): return mpf(math.prod(range(1,2*m,2))) if m>0 else mpf(1)
def a_m(m): return (mpf(-1)**m)*dfac(m)/(2*pi*I_)**(m+1)
def Phi(w):            # int_w^inf e^{-i pi s^2} ds = (1/2) e^{-i pi/4} erfc(w e^{i pi/4} sqrt(pi))
    return mpf(1)/2*exp(-I_*pi/4)*erfc(w*exp(I_*pi/4)*sqrt(pi))

print("="*88); print("PART C  lattice sign convention"); print("="*88)
def g(x,s):
    f=lambda t: pi*cot(pi*t)
    return (mpf(-1)**(s-1)/factorial(s-1))*diff(f,x,s-1)
def direct_shift(th,s,J=60000):
    tot=mpf(0)
    for jj in range(-J,J+1):
        d=mpf(jj)-th
        if d!=0: tot+=1/d**s
    return tot
print("  k0 = M + th,  j = k - M,  d = k - k0 = j - th.   sum_{j in Z} (j-th)^{-s} =?")
print("  %-8s %-3s %-22s %-22s %-22s"%("th","s","direct","g_s(1-th)","g_s(th)"))
for th in (mpf('0.3'),mpf('0.07')):
    for s in (3,4,5):
        d=direct_shift(th,s)
        print("  %-8s %-3d %+.14e %+.14e %+.14e"%(mp.nstr(th,4),s,float(d),float(g(1-th,s)),float(g(th,s))))
print("  => use 1-th (equivalently -th). For ODD s, g_s(th) has the WRONG SIGN; even s agree.")
print("     Parity: d^(s-1)/dx^(s-1)[pi cot(pi x)] has parity (-1)^s, and g_s is 1-periodic.")

print(); print("="*88); print("PART D  Fresnel remainder constant"); print("="*88)
print("  Laplace route: |int_A^inf e^{-i pi t} t^{-alpha} dt| <= A^{-alpha}/pi")
for A,al in ((mpf(4),mpf('8.5')),(mpf(10),mpf('8.5')),(mpf(4),mpf('4.5'))):
    val=quad(lambda t: exp(-I_*pi*t)*t**(-al),[A,A+2,A+8,A+40,mp.inf])
    print("    A=%-5s alpha=%-5s |value|=%.6e  bound=%.6e  ratio=%.4f"
          %(mp.nstr(A,4),mp.nstr(al,4),float(abs(val)),float(A**(-al)/pi),float(abs(val)*pi*A**al)))
print("  hence |R_K(w)| <= |a_K| w^-(2K+1) with constant exactly 1:")
print("  %-4s %-6s %-20s %-20s %-8s"%("K","w","|R_K(w)|","|a_K| w^-(2K+1)","ratio"))
for K in (4,8):
    for w in (mpf(2),mpf(3),mpf(5),mpf(10)):
        RK=Phi(w)-exp(-I_*pi*w**2)*sum(a_m(m)*w**(-(2*m+1)) for m in range(K))
        bnd=abs(a_m(K))*w**(-(2*K+1))
        print("  %-4d %-6s %.10e   %.10e   %-8.4f"%(K,mp.nstr(w,3),float(abs(RK)),float(bnd),float(abs(RK)/bnd)))
print("  |a_m| for m=0..8: "+" ".join("%.5f"%float(abs(a_m(m))) for m in range(9)))

print(); print("="*88); print("PART E  K=8 recurrence identity, exact rational symbol"); print("="*88)
vv=sp.Symbol('v'); Gs=sp.Integer(3)/(3+vv**2)          # even, analytic at 0, rational
fs_sym=[Gs]; qs_sym=[]
for jj in range(10):
    fj=fs_sym[jj]; qj=sp.cancel(sp.together((fj-fj.subs(vv,0))/vv))
    qs_sym.append(qj); fs_sym.append(sp.cancel(sp.diff(qj,vv)))
fs=[sp.lambdify(vv,f,'mpmath') for f in fs_sym]
qs=[sp.lambdify(vv,q,'mpmath') for q in qs_sym]
f0v=[mpf(str(sp.nsimplify(f.subs(vv,0)).evalf(40))) for f in fs_sym]
lam=mpf('12.5'); S=1/(4*pi*I_*lam); a,b=mpf('0.35'),mpf('1.9')
El=lambda v: exp(-2*pi*I_*lam*v**2)
Iex=quad(lambda v: fs[0](v)*El(v),[a,b]); PhiL=quad(El,[a,b])
print("  lambda=%s [a,b]=[%s,%s]  |I|=%.6e"%(mp.nstr(lam,4),mp.nstr(a,3),mp.nstr(b,3),float(abs(Iex))))
print("  %-4s %-22s %-22s %-22s"%("K","|I-(main+endpoint)|","|s^K int f_K E|","|I - full RHS|"))
for K in (2,4,6,8):
    main=PhiL*sum(S**jj*f0v[jj] for jj in range(K))
    endp=-S*sum(S**jj*(qs[jj](b)*El(b)-qs[jj](a)*El(a)) for jj in range(K))
    rem=S**K*quad(lambda v: fs[K](v)*El(v),[a,b])
    print("  %-4d %.14e   %.14e   %.14e"%(K,float(abs(Iex-main-endp)),float(abs(rem)),
                                          float(abs(Iex-main-endp-rem))))
print("  the identity is exact at every K; the K=8 truncation error IS the s^8 integral.")
print()
print("  individually singular, jointly smooth at v=0 (v=1e-3):")
print("  %-4s %-18s %-18s %-18s"%("j","|B_j|","|R_j|","|B_j+R_j|"))
for jj in (1,2,3,5,7):
    vs=mpf('1e-3')
    Rj=S**(jj+1)*sum((-1)**p*dfac(p)*f0v[jj-p]*vs**(-(2*p+1)) for p in range(jj+1))
    tot=-S**(jj+1)*qs[jj](vs); Bj=tot-Rj
    print("  %-4d %.6e      %.6e      %.6e"%(jj,float(abs(Bj)),float(abs(Rj)),float(abs(tot))))


from mpmath import mp, mpf, pi, cot, diff, factorial, sqrt, floor, mpc
import math
mp.dps=50
def dfac(m): return mpf(math.prod(range(1,2*m,2))) if m>0 else mpf(1)
def absa(m): return float(dfac(m)/(2*pi)**(m+1))
def g(x,s):
    f=lambda t: pi*cot(pi*t)
    return (mpf(-1)**(s-1)/factorial(s-1))*diff(f,x,s-1)

print("="*90); print("PART F  K=8 cost ledger (exact |a_8| = %.6f)"%absa(8)); print("="*90)
print("  theta >= (41/30 + delta + log_N|a_8|)/16 ;  band = max(1/15, theta + 1/20)")
print("  %-10s %-12s %-12s %-14s %-12s"%("N","theta","band exp","vs 1/4","U=N^theta"))
for Nexp in (20,30,40,60,120):
    L=Nexp*math.log(10)
    th=(41/30+0.01+math.log(absa(8))/L)/16
    band=max(1/15,th+1/20)
    print("  1e%-8d %-12.6f %-12.6f %-14s %-12.4g"%(Nexp,th,band,
          "%.0f x cheaper"%(10**((0.25-band)*Nexp)),10**(th*Nexp)))
thinf=(41/30+0.01)/16
print("  asymptotic   %-12.6f %-12.6f   (delta=1/100)"%(thinf,thinf+0.05))
print("  asymptotic   %-12.6f %-12.6f   (delta=0: exactly 41/480 + 1/20 = 13/96)"
      %(41/480,41/480+1/20))
print("  note: with the constant-1 bound the 'terms decreasing' constraint disappears -")
print("        |R_K(w)| <= |a_K| w^-(2K+1) holds for ALL w>0, so no validity side condition.")

print(); print("="*90); print("PART G  discrete sum vs integral, first lattice point kept"); print("="*90)
print("  S = sum_{|d|>=D0} (beta|d|)^-(2K+1),  D0 = max(1, ceil(U/beta)),  K=8")
print("  %-10s %-10s %-6s %-18s %-18s %-8s"%("beta","U","D0","exact sum","bound 2(beta D0)^-17(1+D0/16)","ratio"))
for beta,U in ((mpf(3),mpf(40)),(mpf(10),mpf(40)),(mpf(3),mpf(300))):
    D0=max(1,int(mp.ceil(U/beta)))
    S=2*sum((beta*mpf(d))**(-17) for d in range(D0,D0+4000))
    bnd=2*(beta*D0)**(-17)*(1+mpf(D0)/16)
    print("  %-10s %-10s %-6d %.10e   %.10e   %-8.4f"
          %(mp.nstr(beta,3),mp.nstr(U,4),D0,float(S),float(bnd),float(S/bnd)))
print("  the first lattice point term dominates when D0 is small, the integral term when D0 is")
print("  large; the stated bound covers both, so no unit-density assumption is made.")

print(); head=0
print("="*90); print("PART H  actual rational k0 = nN/Y^2 : difficult fractional parts"); print("="*90)
for Nexp in (20,30):
    N=10**Nexp; Y=int(mp.floor(mpf(N)**(mpf(11)/30))); nmax=int(mpf(N)**(mpf(1)/15))
    best={'zero':None,'near0':None,'half':None,'near1':None}
    from fractions import Fraction as Fr
    for n in range(1,min(nmax,4000)+1):
        k0=Fr(n*N,Y*Y); th=k0-int(k0)
        tf=float(th)
        if tf==0 and best['zero'] is None: best['zero']=(n,th)
        if tf>0 and (best['near0'] is None or tf<float(best['near0'][1])): best['near0']=(n,th)
        if best['half'] is None or abs(tf-0.5)<abs(float(best['half'][1])-0.5): best['half']=(n,th)
        if tf<1 and (best['near1'] is None or tf>float(best['near1'][1])): best['near1']=(n,th)
    print("  N=1e%d  Y=%d  nmax=%d"%(Nexp,Y,nmax))
    for lab in ('zero','near0','half','near1'):
        e=best[lab]
        if e is None: print("    %-7s none in the scanned range"%lab); continue
        n,th=e; k0=Fr(n*N,Y*Y); tf=mpf(th.numerator)/mpf(th.denominator)
        beta=sqrt(mpf(Y)/(mpf(k0.numerator)/mpf(k0.denominator)))
        # exact nonresonant lattice sum of u^-s against the paired cotangent evaluation
        s=3; M=int(k0); K0=mpf(k0.numerator)/mpf(k0.denominator)
        tot=mpf(0)
        for jj in list(range(-400,-1))+list(range(2,401)):
            k=M+jj
            if k<=0: continue
            u=sqrt(2*mpf(Y))*(sqrt(mpf(k))-sqrt(K0))
            tot+=1/u**s
        # leading paired evaluation: (sqrt(2Y)/(2 sqrt k0))^-s * [ g_s(1-th) - removed terms ]
        sp_=sqrt(2*mpf(Y))/(2*sqrt(K0))
        rem=sum(1/(mpf(jj)-tf)**s for jj in (0,1) if mpf(jj)-tf!=0)
        tail=sum(1/(mpf(jj)-tf)**s for jj in list(range(-100000,-400))+list(range(401,100000)))
        paired=(g(1-tf,s)-rem-tail)/sp_**s
        print("    %-7s n=%-5d th=%-22s beta=%-10.4g  direct=%+.6e  paired(leading)=%+.6e  ratio=%.4f"
              %(lab,n,mp.nstr(tf,8),float(beta),float(tot),float(paired),
                float(tot/paired) if paired!=0 else 0))
print("  the paired value uses only the LEADING d-approximation of u_n(k); the ratio therefore")
print("  measures the size of the d/k0 Taylor correction, not an error in the identity.")


from mpmath import mp, mpf, pi, cot, diff, factorial, sqrt, zeta
import math
from fractions import Fraction as Fr
mp.dps=60
def g_cot(x,s):
    f=lambda t: pi*cot(pi*t)
    return (mpf(-1)**(s-1)/factorial(s-1))*diff(f,x,s-1)
def g_hur(th,s):          # sum_{j in Z} (j-th)^{-s}
    return zeta(s,1-th) + (mpf(-1)**s)*th**(-s) + (mpf(-1)**s)*zeta(s,1+th)
print("="*92)
print("PART H  actual rational k0 = nN/Y^2, exact Hurwitz tails, resonant |d|<=1 removed")
print("="*92)
print("  consistency of the two closed forms for sum_{j in Z}(j-th)^{-s}:")
for th in (mpf('0.3'),mpf('0.002')):
    for s in (3,5):
        a,b=g_cot(1-th,s),g_hur(th,s)
        print("     th=%-8s s=%d  cot=%+.14e  hurwitz=%+.14e  rel=%.1e"
              %(mp.nstr(th,4),s,float(a),float(b),float(abs(a-b)/abs(b))))
print()
J=600
print("  window j in [-%d,%d] minus the resonant j=0,1 ;  s=3 ; ratio = size of the d/k0 Taylor tail"%(J,J))
print("  %-7s %-6s %-22s %-9s %-16s %-16s %-9s"%("case","n","theta","beta","direct (exact u)","paired closed form","ratio"))
for Nexp in (20,30):
    N=10**Nexp; Y=int(mp.floor(mpf(N)**(mpf(11)/30))); nmax=int(mpf(N)**(mpf(1)/15))
    cand={}
    for n in range(1,min(nmax,4000)+1):
        k0=Fr(n*N,Y*Y); th=k0-int(k0); tf=float(th)
        if tf==0: cand.setdefault('zero',(n,k0,th))
        for lab,key in (('near0',tf),('half',abs(tf-0.5)),('near1',1-tf)):
            if tf==0: continue
            if lab not in cand or key<cand[lab][0]: cand[lab]=(key,n,k0,th)
    print("  -- N=1e%d  Y=%d  nmax=%d"%(Nexp,Y,nmax))
    for lab in ('zero','near0','half','near1'):
        if lab not in cand: print("     %-7s none in range"%lab); continue
        e=cand[lab]
        n,k0,th = (e[0],e[1],e[2]) if lab=='zero' else (e[1],e[2],e[3])
        tf=mpf(th.numerator)/mpf(th.denominator); M=int(k0)
        K0=mpf(k0.numerator)/mpf(k0.denominator)
        beta=sqrt(mpf(Y)/K0); s=3
        tot=mpf(0)
        for jj in range(-J,J+1):
            if jj in (0,1): continue
            k=M+jj
            if k<=0: continue
            u=sqrt(2*mpf(Y))*(sqrt(mpf(k))-sqrt(K0))
            tot+=1/u**s
        sp_=sqrt(2*mpf(Y))/(2*sqrt(K0))
        full=g_hur(tf,s) if tf!=0 else None
        if full is None:
            print("     %-7s n=%-5d theta=0 exactly -> j=0 IS the resonant point; removed analytically"%(lab,n))
            continue
        res=(mpf(0)-tf)**(-s)+(mpf(1)-tf)**(-s)
        tailhi=zeta(s,mpf(J+1)-tf); taillo=(mpf(-1)**s)*zeta(s,mpf(J+1)+tf)
        paired=(full-res-tailhi-taillo)/sp_**s
        print("     %-7s n=%-5d %-22s %-9.4g %+.9e  %+.9e  %-9.5f"
              %(lab,n,mp.nstr(tf,10),float(beta),float(tot),float(paired),
                float(tot/paired) if paired!=0 else 0))
print()
print("  ratio -> 1 confirms the paired closed form reproduces the exact lattice sum; the")
print("  departure is the d/k0 Taylor tail, which the J-order expansion of (sqrt k + sqrt k0)^s")
print("  supplies and which is O(J_window/k0) here.")
