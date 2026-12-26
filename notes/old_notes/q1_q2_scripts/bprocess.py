#!/usr/bin/env python3
"""
Verify the B-process (Poisson-in-a) transform of the smoothed reciprocal sum into
the restricted-divisor dual sum (notes/3-10_conditional_case.md (3.2)-(3.7)), and
measure the a=Y incomplete-Fresnel endpoint residual.

Primal:  O(N) = sum_{a<=Y} sum_{n>=1} (a/n^2) cos(2 pi n N/a) sinc(h n/a)^r.
Dual  :  D(N) = sum_{n>=1} sum_{k>=Qn} (1/sqrt2) N^{3/4}(nk)^{-5/4} sinc(h sqrt(nk/N))^r
                           cos(4 pi sqrt(N n k) + pi/4),     Q=N/Y^2.
"""
import numpy as np

def sinc(x):
    x = np.asarray(x, float); out = np.ones_like(x); nz = x != 0
    out[nz] = np.sin(np.pi*x[nz])/(np.pi*x[nz]); return out

CUT = 1e-11          # drop |sinc^r| below this
def primal(N, Y, h, r):
    O = 0.0
    for a in range(1, Y+1):
        nmax = int(np.ceil(6.5*a/h))+3
        n = np.arange(1, nmax+1)
        W = sinc(h*n/a)**r
        O += np.sum((a/n**2.0)*np.cos(2*np.pi*n*(N/ a))*W)
    return O

def dual(N, Y, h, r, drop_lo=0, nkcap=25.0):
    Q = N/Y**2; M = N/h**2
    D = 0.0
    nmax = int(np.ceil(np.sqrt((nkcap*M)/max(Q,1e-9))))+2
    for n in range(1, nmax+1):
        klo = max(1, int(np.ceil(Q*n)))
        kmax = int(np.floor(nkcap*M/n))
        if kmax < klo: continue
        k = np.arange(klo+drop_lo, kmax+1)
        if k.size == 0: continue
        m = n*k.astype(float)
        W = sinc(h*np.sqrt(m/N))**r
        amp = (1/np.sqrt(2))*N**0.75*m**(-1.25)*W
        D += np.sum(amp*np.cos(4*np.pi*np.sqrt(N*m)+np.pi/4))
    return D

if __name__ == "__main__":
    r = 6
    print(f"B-process transform: primal O vs derived dual D (amp 1/sqrt2, phase +pi/4), r={r}")
    print(f"{'N':>9} {'Y':>5} {'h':>4} {'Q':>7} {'O':>12} {'D':>12} {'O/D':>8} {'|O-D|/|O|':>10}")
    for (N, Y, h) in [(200_000,250,2.0),(500_000,350,2.0),
                      (1_000_000,500,2.0),(2_000_000,700,2.0)]:
        O = primal(N,Y,h,r); D = dual(N,Y,h,r)
        print(f"{N:>9} {Y:>5} {h:>4} {N/Y**2:>7.2f} {O:>12.3f} {D:>12.3f} "
              f"{(O/D if D else float('nan')):>8.4f} {abs(O-D)/max(1e-9,abs(O)):>10.4f}")

    print("\nEndpoint probe (N=10^6, Y=500, h=2): drop lowest k (a_*~Y) per n from D")
    N,Y,h = 1_000_000,500,2.0; O = primal(N,Y,h,r)
    for d in [0,1,2,4]:
        D = dual(N,Y,h,r,drop_lo=d)
        print(f"   drop {d} endpoint k/n: D={D:>11.3f}  |O-D|/|O|={abs(O-D)/abs(O):>7.4f}")
