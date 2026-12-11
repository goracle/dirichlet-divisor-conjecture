"""Euler-Maclaurin audit for the ACTUAL compact-bump correction.
Weight: c(m) = (xbar-m)_+ - E[(X-m)_+]  = -defect(psi)(N-m), X = N+T, T~psi mean 0, |T|<=L.
With psi = uniform[-L,L] every object is piecewise-rational, so (2.1)-(2.5) are checked EXACTLY.
"""
from fractions import Fraction as Fr
import math

N=100000; L=Fr(60); n0=N-L; n1=N+L; xbar=Fr(N)
xmax=math.isqrt(N); xmin=100; I=list(range(xmin,xmax+1))
HI=sum(Fr(1,x) for x in I); nI=len(I); SX=sum(Fr(x) for x in I)
VarX=L*L/3                                   # uniform on [-L,L]
print("N=%d L=%s band=(%s,%s) I=[%d,%d] |I|=%d  Var(X)=%s  -Var/2=%s"%(
    N,L,n0,n1,xmin,xmax,nI,VarX,-VarX/2))

# ---- the weight, exactly ----
def c(m):                      # m rational, on the band
    m=Fr(m)
    a=(Fr(N)-m) if m<N else Fr(0)            # (xbar-m)_+
    if m<=n0: b=Fr(N)-m                      # E[(X-m)_+] = xbar-m below support
    elif m>=n1: b=Fr(0)
    else: b=(n1-m)**2/(4*L)
    return a-b
def cp(m):                     # c'(m) = (1-F_X(m)) - 1_{m<xbar}
    m=Fr(m)
    if m<=n0: F=Fr(0)
    elif m>=n1: F=Fr(1)
    else: F=(m-n0)/(2*L)
    return (1-F) - (1 if m<N else 0)
print("c(n0)=%s c(n1)=%s   c'(n0)=%s c'(n1)=%s   integral(c) check:"%(c(n0),c(n1),cp(n0),cp(n1)),end=" ")
# exact integral of c over the band: piecewise quadratic, break at N
def integ_c():
    # int (xbar-m)_+ dm on [n0,N] = L^2/2 ;  int (n1-m)^2/(4L) on [n0,n1] = 2L^2/3
    return L*L/2 - 2*L*L/3
print(integ_c(), "  == -Var/2:", integ_c()==-VarX/2)

# ---- direct lattice sum ----
S_direct=Fr(0); npts=0
for x in I:
    y=int(n0)//x+1
    while x*y<n1:
        if x*y>n0: S_direct+=c(x*y); npts+=1
        y+=1
print("\n(direct)  S_I = %s   (%d lattice points)"%(S_direct,npts))

# ---- (2.1)  S_I = -Var/2 * H_I + int c'(m) E_I(m) dm ----
def int_cp_E():
    tot=Fr(0)
    for x in I:
        brk={n0,n1,Fr(N)}
        k=int(n0)//x
        while k*x<=n1:
            if n0<k*x<n1: brk.add(Fr(k*x))
            k+=1
        pts=sorted(brk)
        for a,b in zip(pts,pts[1:]):
            if b<=a: continue
            mid=(a+b)/2; q=(mid/x).__floor__()
            # c' is linear on the piece: c'(m) = A1 + B1*m
            if mid<=n0: A1,B1=Fr(1),Fr(0)
            elif mid>=n1: A1,B1=Fr(0),Fr(0)
            else:
                A1=1+n0/(2*L); B1=Fr(-1,1)/(2*L)
                if mid<N: A1-=1
            # psi(m/x) = m/x - q - 1/2
            A2=-q-Fr(1,2); B2c=Fr(1,1)/x
            p=[A1*A2, A1*B2c+B1*A2, B1*B2c]
            tot+=sum(p[j]*(b**(j+1)-a**(j+1))/Fr(j+1) for j in range(3))
    return tot
S_21 = -VarX/2*HI + int_cp_E()
print("(2.1)     S_I = %s   EXACT MATCH: %s"%(S_21, S_21==S_direct))

# ---- (2.3) Bernoulli form of Etilde, and (2.2) ----
def B2f(z): z=z-z.__floor__(); return z*z-z+Fr(1,6)
def Etil_bern(m): return Fr(1,2)*sum(Fr(x)*(B2f(Fr(m,1)/x)-B2f(n0/x)) for x in I)
def Etil_direct(m):
    tot=Fr(0)
    for x in I:
        pts=[n0]; k=int(n0)//x+1
        while k*x<m: pts.append(Fr(k*x)); k+=1
        pts.append(Fr(m))
        for u0,u1 in zip(pts,pts[1:]):
            q=((u0+(u1-u0)/2)/x).__floor__()
            tot+=(u1*u1-u0*u0)/(2*x)-(q+Fr(1,2))*(u1-u0)
    return tot
print("(2.3)     Etilde(xbar): Bernoulli=%s  direct=%s  EXACT MATCH: %s"%(
    Etil_bern(N),Etil_direct(N),Etil_bern(N)==Etil_direct(N)))
# (2.2): f_X = 1/(2L) constant on the band -> int f_X Etilde = (1/(2L)) int Etilde
def int_Etil():
    tot=Fr(0)
    for x in I:   # int_{n0}^{n1} (x/2)[B2({m/x}) - B2({n0/x})] dm, break at multiples of x
        pts=[n0]; k=int(n0)//x+1
        while k*x<n1: pts.append(Fr(k*x)); k+=1
        pts.append(n1)
        off=B2f(n0/x)
        for u0,u1 in zip(pts,pts[1:]):
            q=((u0+(u1-u0)/2)/x).__floor__()
            # B2({m/x}) with {m/x}=m/x-q : quadratic in m
            A=q*q-(-q)+Fr(1,6)  # placeholder, recompute properly below
            # (m/x-q)^2-(m/x-q)+1/6
            p=[q*q+q+Fr(1,6), Fr(-2*q-1,1)/x, Fr(1,1)/(x*x)]
            p[0]-=off
            tot+=Fr(x,2)*sum(p[j]*(u1**(j+1)-u0**(j+1))/Fr(j+1) for j in range(3))
    return tot
S_22 = -VarX/2*HI - Etil_bern(N) + int_Etil()/(2*L)
print("(2.2)     S_I = %s   EXACT MATCH: %s"%(S_22, S_22==S_direct))

# ---- (2.4)/(2.5) partial Riesz ----
def R_I(t):
    t=Fr(t); tot=Fr(0)
    for x in I:
        q=(t/x).__floor__()
        if q>=1: tot+=q*t-Fr(x)*q*(q+1)/2
    return tot
def Etil_riesz(t):
    t=Fr(t)
    return (t*t-n0*n0)/2*HI - Fr(nI,2)*(t-n0) - (R_I(t)-R_I(n0))
print("(2.4)     Etilde(xbar) via Riesz=%s  EXACT MATCH: %s"%(
    Etil_riesz(N), Etil_riesz(N)==Etil_bern(N)))
def ER_I():            # E[R_I(X)] = (1/(2L)) int_{n0}^{n1} R_I(t) dt, R_I piecewise quadratic
    tot=Fr(0)
    brk={n0,n1}
    for x in I:
        k=int(n0)//x+1
        while k*x<n1: brk.add(Fr(k*x)); k+=1
    pts=sorted(brk)
    for a,b in zip(pts,pts[1:]):
        mid=(a+b)/2
        A=Fr(0);Bc=Fr(0);C=Fr(0)
        for x in I:
            q=(mid/x).__floor__()
            if q>=1: Bc+=q; C-=Fr(x)*q*(q+1)/2      # R_I = q*t - x q(q+1)/2
        tot+=Bc*(b*b-a*a)/2 + C*(b-a)
    return tot/(2*L)
S_25 = R_I(N)-ER_I()
print("(2.5)     S_I = R_I(xbar)-E[R_I(X)] = %s   EXACT MATCH: %s"%(S_25, S_25==S_direct))

# ---- the B2 / R_I constant: 1/6 or 1/2? ----
lhs=sum(Fr(x)*B2f(Fr(N,1)/x) for x in I)
rhs_sixth = Fr(N)**2*HI - Fr(N)*nI + Fr(1,6)*SX - 2*R_I(N)
rhs_half  = Fr(N)**2*HI - Fr(N)*nI + Fr(1,2)*SX - 2*R_I(N)
print("\n(4D)      sum x B2({xbar/x}) = %s"%lhs)
print("          with constant 1/6: %s   MATCH: %s"%(rhs_sixth, lhs==rhs_sixth))
print("          with constant 1/2: %s   MATCH: %s"%(rhs_half,  lhs==rhs_half))

# ============ section 3/4: Poisson per column, and the frequency count ============
import cmath
print("\n--- (3.1) Poisson per column, uniform psi: psihat(xi)=sinc(2 pi xi L) ---")
Lf=float(L); Nf=float(N); Vf=float(VarX)
def col_direct(x):
    s=0.0; y=int(n0)//x+1
    while x*y<n1:
        if x*y>n0: s+=float(c(x*y))
        y+=1
    return s
def col_poisson(x,H0):
    # -Var/(2x) + (x/2pi^2) sum_h [Re fXhat(h/x) - cos(2pi h xbar/x)]/h^2
    tot=0.0
    for h in range(1,H0+1):
        xi=h/x; z=2*math.pi*xi*Lf
        sinc=1.0 if abs(z)<1e-14 else math.sin(z)/z
        ph=2*math.pi*h*Nf/x
        tot+=(math.cos(ph)*sinc - math.cos(ph))/(h*h)
    return -Vf/(2*x) + x/(2*math.pi**2)*tot
def col_kinkonly(x):
    z=(Nf/x)%1.0
    return -Vf/(2*x) - x/2*(z*z-z+1/6)
for x in (100,150,217,316):
    d=col_direct(x)
    print("  x=%-4d direct=%+.9f   poisson H0=50: %+.9f  H0=400: %+.9f  H0=3000: %+.9f   kink-only: %+.9f"
          %(x,d,col_poisson(x,50),col_poisson(x,400),col_poisson(x,3000),col_kinkonly(x)))

print("\n--- frequency cutoff: |psihat(h/x)| for uniform vs Gevrey psi ---")
gx,gw=None,None
import numpy as np
gx,gw=np.polynomial.legendre.leggauss(6000)
def eta(u):  return math.exp(-1.0/(1-u*u)) if abs(u)<1 else 0.0
Z=float(np.sum(gw*np.array([eta(float(t)) for t in gx])))
def psihat_gev(xi):
    th=2*math.pi*xi*Lf
    f=np.array([eta(float(t)) for t in gx])
    return abs(complex(np.sum(gw*f*np.exp(-1j*th*gx)))/Z)
def psihat_unif(xi):
    z=2*math.pi*xi*Lf
    return abs(1.0 if abs(z)<1e-14 else math.sin(z)/z)
print("   x/L ratio at x=316 is %.2f ; h_max ~ x/L"%(316/Lf))
for x in (100,316):
    print("   x=%-4d  h: "%x + "  ".join("%d:unif %.1e gev %.1e"%(h,psihat_unif(h/x),psihat_gev(h/x))
          for h in (1,2,4,8,16,32)))
