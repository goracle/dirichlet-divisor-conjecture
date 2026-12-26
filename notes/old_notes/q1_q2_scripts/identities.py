#!/usr/bin/env python3
"""
Exact verification of the two foundational identities of the 3/10 route
(notes/3-10_conditional_case.md).

(B) Bernoulli expansion (3.1), exact rational arithmetic:
    R_Y(N) = N^2/2 sum_{a<=Y} 1/a - NY/2 + Y(Y+1)/24 - (1/2) sum_{a<=Y} a B_2({N/a}),
    B_2(x)=x^2-x+1/6,   R_Y(N)=sum_{a<=Y} sum_{b>=1}(N-ab)_+.

(S) Smoothing correction (2.2):
    R_Y(N) - S_{Y,L}(N) = - sum_m d_Y(m) E_L(N-m) = sum_{|v|<=L} c_L(v) d_Y(N+v),
    with S_{Y,L}(N)=int R_Y(N+t) dpsi_L(t), psi_L = r-fold conv of U[-h/2,h/2],
    h=2L/r, and E_L(u)=int (u+t)_+ dpsi_L - u_+ supported on [-L,L].
    We compute S by INDEPENDENT fine-grid quadrature (not via E_L) and check the
    identity, pinning the sign/constant of c_L.
"""
from fractions import Fraction as Fr
import numpy as np

# ---------- (B) Bernoulli expansion, exact ----------
def RY_direct(N, Y):
    tot = 0
    for a in range(1, Y+1):
        Ba = N // a
        # sum_{b=1}^{Ba} (N - a b)
        tot += N*Ba - a*Ba*(Ba+1)//2
    return tot  # integer

def RY_bernoulli(N, Y):
    term = Fr(N*N,2)*sum(Fr(1,a) for a in range(1,Y+1))
    term -= Fr(N*Y,2)
    term += Fr(Y*(Y+1),24)
    s = Fr(0)
    for a in range(1, Y+1):
        f = Fr(N % a, a)              # {N/a}
        B2 = f*f - f + Fr(1,6)
        s += a*B2
    term -= Fr(1,2)*s
    return term

print("(B) Bernoulli expansion of the partial Riesz mean (exact):")
ok_all = True
for (N,Y) in [(100,10),(1000,30),(997,31),(5000,70),(123456,222)]:
    lhs = RY_direct(N,Y); rhs = RY_bernoulli(N,Y)
    ok = (Fr(lhs) == rhs)
    ok_all &= ok
    print(f"   N={N:>7} Y={Y:>4}: R_Y={lhs:>14}  Bernoulli={rhs}  match={ok}")
print(f"   => all exact matches: {ok_all}\n")

# ---------- (S) smoothing correction identity ----------
def dY(m, Y):
    return sum(1 for a in range(1, Y+1) if m % a == 0)

def box_spline_density(L, r, dx):
    """density of r-fold convolution of U[-h/2,h/2], h=2L/r, on grid step dx."""
    h = 2.0*L/r
    half = int(round((h/2)/dx))
    base = np.ones(2*half+1); base /= base.sum()     # discrete U[-h/2,h/2]
    dens = base.copy()
    for _ in range(r-1):
        dens = np.convolve(dens, base)
    dens = dens/ dens.sum()                            # normalize to prob
    # grid of centers
    ncen = (len(dens)-1)//2
    t = (np.arange(len(dens)) - ncen)*dx
    return t, dens/dx                                  # return density (per unit t)

def RY_cont(x, Y, dvals, Nref):
    """R_Y(x) for real x>=0 via R_Y(x)=sum_m d_Y(m)(x-m)_+, m up to x."""
    # dvals[m] = d_Y(m); only m<=x contribute
    s = 0.0
    mmax = int(np.floor(x))
    for m in range(1, mmax+1):
        s += dvals[m]*(x-m)
    return s

print("(S) smoothing correction identity (independent quadrature of S):")
okS = True
for (N,Y,L,r) in [(400,12,20,4),(600,16,24,6),(500,14,18,8)]:
    # precompute d_Y(m) up to N+L
    dvals = [0]*(N+L+2)
    for m in range(1, N+L+1): dvals[m]=dY(m,Y)
    # density
    dx = (2.0*L/r)/400.0                # fine step
    t, dens = box_spline_density(L, r, dx)
    # S = int R_Y(N+t) dens(t) dt   (trapz)
    RYvals = np.array([RY_cont(N+tt, Y, dvals, N) for tt in t])
    S = np.trapezoid(RYvals*dens, t)
    RYN = RY_direct(N,Y)
    lhs = RYN - S
    # E_L(u)=int (u+tt)_+ dens dtt - u_+  ; RHS = -sum_m d_Y(m) E_L(N-m)
    def EL(u):
        val = np.trapezoid(np.maximum(u+t,0.0)*dens, t) - max(u,0.0)
        return val
    rhs = -sum(dvals[m]*EL(N-m) for m in range(N-L, N+L+1) if 1<=m<=N+L)
    # support check: E_L(u)=0 for |u|>L
    supp_ok = abs(EL(L+0.5*dx*0)) < 1e-6 and abs(EL(-L-0))<1e-9
    rel = abs(lhs-rhs)/max(1.0,abs(lhs))
    okS &= (rel < 2e-3)
    nterms = sum(1 for m in range(N-L,N+L+1) if 1<=m<=N+L and abs(EL(N-m))>1e-9)
    print(f"   N={N} Y={Y} L={L} r={r}: R_Y-S={lhs:.4f}  -sum d_Y E_L={rhs:.4f}  "
          f"rel.err={rel:.1e}  #nonzero terms={nterms} (<=2L+1={2*L+1})")
print(f"   => identity holds (sign c_L(v) = -E_L(-v)); correction has O(L) terms: {okS}")
