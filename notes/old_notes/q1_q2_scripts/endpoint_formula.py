#!/usr/bin/env python3
"""
Exact finite-interval B-process with the a=Y endpoint, and its numerical test.

Per Fourier row n, the sharp sum is  S_n = sum_{a=1}^{Y} phi(a) cos(2 pi n N/a),
phi(a)=a*sinc(h n/a)^r.  Truncated Poisson + quadratic (incomplete) stationary phase:

  sum_a phi(a) e(-nN/a) = sum_{nu} phi(x_nu) e(g(x_nu)) (1/sqrt(kappa)) [Phi(u_-)-Phi(u_+)]
                          + (IBP / higher-order error),
with x_nu=sqrt(nN/nu), g(x_nu)=-2 sqrt(nN nu), kappa=|g''(x_nu)|=2 nu^{3/2}/sqrt(nN),
u_-=(1-x_nu)sqrt(kappa), u_+=(Y-x_nu)sqrt(kappa), and the Fresnel tail
  Phi(w)=int_w^infty e^{-i pi u^2} du = e^{-i pi/4}/2 - (C(w sqrt2) - i S(w sqrt2))/sqrt2.

In the smoothing-admissible range (n nu <~ M) one has x_nu >~ N^{3/10} >> 1, so u_- -> -inf
and Phi(u_-)=e^{-i pi/4}: the a=1 endpoint never activates (smoothing kills it). Hence

  D_full = sum_{n,nu>=1} (1/n^2) phi(x_nu) (1/sqrt kappa) Re[ e(-2 sqrt(nN nu)) (e^{-i pi/4} - Phi(u_+)) ]

and the a=Y endpoint correction is  - sum (1/n^2) phi/sqrt(kappa) Re[e(...) Phi(u_+)],
which is non-negligible only for nu with u_+ = O(1), i.e. a thin band around nu=Qn (x_nu~Y).

Test: compare the exact sharp primal O to (i) the interior dual D_int (sharp nu>=Qn,
factor e^{-i pi/4}) and (ii) the full formula D_full with the Fresnel factor.  If D_full
closes the ~20% residual that D_int leaves, the endpoint formula is verified.
"""
import numpy as np
from scipy.special import fresnel

def sinc(x):
    x=np.asarray(x,float);o=np.ones_like(x);nz=x!=0
    o[nz]=np.sin(np.pi*x[nz])/(np.pi*x[nz]);return o

def Phi(w):                      # int_w^inf e^{-i pi u^2} du, w real array
    S,C = fresnel(w*np.sqrt(2.0))
    return np.exp(-1j*np.pi/4)/2 - (C - 1j*S)/np.sqrt(2.0)

E8 = np.exp(-1j*np.pi/4)         # e(-1/8)

def primal(N,Y,h,r):
    O=0.0
    for a in range(1,Y+1):
        nmax=int(np.ceil(6.5*a/h))+3; n=np.arange(1,nmax+1)
        O+= a*np.sum(sinc(h*n/a)**r*np.cos(2*np.pi*n*(N/a)))/1.0 * 1.0
        # note: include 1/n^2 here
    return O

def primal_correct(N,Y,h,r):
    O=0.0
    for a in range(1,Y+1):
        nmax=int(np.ceil(6.5*a/h))+3; n=np.arange(1,nmax+1.0)
        O+= a*np.sum((sinc(h*n/a)**r/n**2)*np.cos(2*np.pi*n*(N/a)))
    return O

def duals(N,Y,h,r,nkcap=9.0,chunk=400000):
    Q=N/Y**2; M=N/h**2; Dint=0.0; Dfull=0.0
    nmax=int(np.ceil(np.sqrt((nkcap*M)/max(Q*0.3,1e-9))))+2
    for n in range(1,nmax+1):
        numax=int(np.floor(nkcap*M/n))
        lo=1
        while lo<=numax:
            hi=min(numax, lo+chunk-1)
            nu=np.arange(lo, hi+1, dtype=float)
            xnu=np.sqrt(N*n/nu)
            kappa=2*nu**1.5/np.sqrt(N*n)
            phi=xnu*sinc(h*np.sqrt(n*nu/N))**r
            amp=(1.0/n**2)*phi/np.sqrt(kappa)
            osc=np.exp(-1j*4*np.pi*np.sqrt(N*n*nu))
            up=(Y-xnu)*np.sqrt(kappa)
            Dint += np.sum(amp*np.real(osc*np.where(nu>=Q*n, E8, 0.0)))
            Dfull+= np.sum(amp*np.real(osc*(E8 - Phi(up))))
            lo=hi+1
    return Dint, Dfull

if __name__=="__main__":
    r=6
    print("Endpoint formula test (sharp cutoff 1_{a<=Y}): does the Fresnel factor close the gap?")
    print(f"{'N':>9} {'Y':>5} {'O(primal)':>12} {'D_int':>12} {'D_full':>12} "
          f"{'|O-Dint|/O':>11} {'|O-Dfull|/O':>12}")
    for (N,Y,h) in [(1_000_000,500,2.0),(2_000_000,700,2.0),(4_000_000,1000,2.0),
                    ]:
        O=primal_correct(N,Y,h,r)
        Dint,Dfull=duals(N,Y,h,r)
        ri=abs(O-Dint)/max(1e-9,abs(O)); rf=abs(O-Dfull)/max(1e-9,abs(O))
        print(f"{N:>9} {Y:>5} {O:>12.3f} {Dint:>12.3f} {Dfull:>12.3f} {ri:>11.4f} {rf:>12.5f}")
    print("\nIf |O-D_full|/O << |O-D_int|/O, the explicit a=Y Fresnel endpoint term is correct.")
