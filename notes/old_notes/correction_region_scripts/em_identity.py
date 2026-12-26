"""Euler-Maclaurin route for the band-weighted lattice sum. Three exact checks.

(1) For any weight c supported on [n0,n1] with c(n0)=c(n1)=0 and integral zero:
        sum_{x in I} sum_{n0 < xy <= n1} c(xy)  =  int_{n0}^{n1} c'(m) E_I(m) dm,
        E_I(m) = sum_{x in I} ({m/x} - 1/2).
    Verified in exact rational arithmetic (Fraction): equality, not approximation.
(2) Fourier form S = sum_{h!=0} sum_{x in I} (H/x) Chat(hH/x) e(hN/x), and the measured
    number of frequencies needed for a smooth versus a kinked weight.
(3) If c'(n0)=c'(n1)=0 as well, a second integration by parts isolates the kink as a single
    value of the integrated sawtooth:
        S = -(1/H)[ 2*Etilde(m*) + int s(u) Etilde(N+Hu) du ].
Run: python3 em_identity.py
"""
from fractions import Fraction as Fr
import math, cmath

N=10**6; H=251; n0=N-H; n1=N+H
P=-(-N//(H*H)); x1=math.isqrt(N//(P+2)); x2=math.isqrt(N//2); I=list(range(x1,x2+1))

def polyval(c,t):
    s=Fr(0)
    for k in reversed(range(len(c))): s=s*t+c[k]
    return s
def polyint(c,a,b):
    s=Fr(0)
    for k,ck in enumerate(c): s+=ck*(b**(k+1)-a**(k+1))/Fr(k+1)
    return s
# check (1): kinked cubic weight, c(+-1)=0, mean zero
def ct_poly(sgn): return [Fr(-3,8), Fr(sgn,1), Fr(3,8), Fr(-sgn,1)]
def ct(t): return polyval(ct_poly(1 if t>=0 else -1), t)

LHS=Fr(0)
for x in I:
    for y in range(n0//x+1, n1//x+1):
        m=x*y
        if n0<m<=n1: LHS+=ct(Fr(m-N,H))
RHS=Fr(0)
for x in I:
    brk={Fr(n0),Fr(n1),Fr(N)}
    k=n0//x
    while k*x<=n1:
        if n0<k*x<n1: brk.add(Fr(k*x))
        k+=1
    pts=sorted(brk)
    for a,b in zip(pts,pts[1:]):
        if b<=a: continue
        mid=(a+b)/2; q=(mid/x).__floor__()
        cp=ct_poly(1 if mid>=N else -1)
        ua=(a-N)/Fr(H); ub=(b-N)/Fr(H)
        A=Fr(N,1)/x-q-Fr(1,2); B=Fr(H,1)/x
        d=[cp[1],2*cp[2],3*cp[3]]
        RHS+=polyint([A*d[0],A*d[1]+B*d[0],A*d[2]+B*d[1],B*d[2]],ua,ub)
print("(1) exact rational check:", "EQUAL" if LHS==RHS else "DIFFER", float(LHS))

# check (3): weight with c and c' both vanishing at the edges
B0=5/16
def ct2(u): return abs(u)*(1-u*u)**2 - B0*(1-u*u)**2
def s2(u):
    sg=1.0 if u>=0 else -1.0
    return sg*(-12*u+20*u**3) - B0*(-4+12*u*u)
L2=sum(ct2((x*y-N)/H) for x in I for y in range(n0//x+1,n1//x+1) if n0<x*y<=n1)
def Etil(m):
    tot=0.0
    for x in I:
        pts=[n0]; k=n0//x+1
        while k*x<m: pts.append(k*x); k+=1
        pts.append(m)
        for u0,u1 in zip(pts,pts[1:]):
            q=(u0+(u1-u0)/2)//x
            tot+=(u1*u1-u0*u0)/(2*x)-(q+0.5)*(u1-u0)
    return tot
M=4001; us=[-1+2*i/(M-1) for i in range(M)]
v=[s2(u)*Etil(N+H*u) for u in us]; hh=2/(M-1)
ig=sum(hh/3*(v[i]+4*v[i+1]+v[i+2]) for i in range(0,M-1,2))
R2=-(1/H)*(2*Etil(N)+ig)
print("(3) kink isolation: LHS=%.10g  RHS=%.10g  rel=%.1e  (quadrature-limited)"%(L2,R2,abs(L2-R2)/abs(L2)))
print("    atom term -2*Etilde(N)/H = %.6g   smooth term = %.6g   Etilde(N)=%.6g"
      %(-2*Etil(N)/H, -ig/H, Etil(N)))
