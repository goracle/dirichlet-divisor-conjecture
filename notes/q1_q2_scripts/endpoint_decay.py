#!/usr/bin/env python3
"""Does the residual O - D_full (after the Fresnel endpoint term) shrink with N?
If it decays, the leading Fresnel endpoint formula is asymptotically exact and the
remainder is a genuine higher-order term (for the error ledger). Cheap config:
Y=floor(sqrt(N)/5) (Q=25), h=3."""
import numpy as np
from scipy.special import fresnel
def sinc(x):
    x=np.asarray(x,float);o=np.ones_like(x);nz=x!=0
    o[nz]=np.sin(np.pi*x[nz])/(np.pi*x[nz]);return o
def Phi(w):
    S,C=fresnel(w*np.sqrt(2.0)); return np.exp(-1j*np.pi/4)/2-(C-1j*S)/np.sqrt(2.0)
E8=np.exp(-1j*np.pi/4)
def primal(N,Y,h,r):
    O=0.0
    for a in range(1,Y+1):
        nmax=int(np.ceil(7*a/h))+3; n=np.arange(1,nmax+1.0)
        O+=a*np.sum((sinc(h*n/a)**r/n**2)*np.cos(2*np.pi*n*(N/a)))
    return O
def duals(N,Y,h,r,nkcap=9.0,chunk=400000):
    Q=N/Y**2;M=N/h**2;Dint=0.0;Dfull=0.0
    nmax=int(np.ceil(np.sqrt((nkcap*M)/max(Q*0.3,1e-9))))+2
    for n in range(1,nmax+1):
        numax=int(np.floor(nkcap*M/n));lo=1
        while lo<=numax:
            hi=min(numax,lo+chunk-1);nu=np.arange(lo,hi+1,dtype=float)
            xnu=np.sqrt(N*n/nu);kappa=2*nu**1.5/np.sqrt(N*n)
            amp=(1.0/n**2)*xnu*sinc(h*np.sqrt(n*nu/N))**r/np.sqrt(kappa)
            osc=np.exp(-1j*4*np.pi*np.sqrt(N*n*nu));up=(Y-xnu)*np.sqrt(kappa)
            Dint+=np.sum(amp*np.real(osc*np.where(nu>=Q*n,E8,0.0)))
            Dfull+=np.sum(amp*np.real(osc*(E8-Phi(up))))
            lo=hi+1
    return Dint,Dfull
if __name__=="__main__":
    r=6;h=3.0
    print(f"{'N':>10} {'Y':>5} {'O':>12} {'|O-Dint|/O':>11} {'|O-Dfull|/O':>12}")
    for N in [250_000,1_000_000,4_000_000,16_000_000]:
        Y=int(np.sqrt(N)/5)
        O=primal(N,Y,h,r);Di,Df=duals(N,Y,h,r)
        print(f"{N:>10} {Y:>5} {O:>12.3f} {abs(O-Di)/abs(O):>11.4f} {abs(O-Df)/abs(O):>12.5f}")
    print("decreasing |O-Dfull|/O with N  => leading Fresnel endpoint is asymptotically exact.")
