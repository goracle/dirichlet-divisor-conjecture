# Exact-ish O(1)-per-block evaluation of S=sum_{j<g} e(a0 - c1 j + c2 j^2) (c2 tiny, ~1/v0) via Poisson + Fresnel.
import numpy as np, sys
from scipy.special import fresnel
def brute(a0,c1,c2,g):
    j=np.arange(g,dtype=np.float64); return np.exp(2j*np.pi*(a0-c1*j+c2*j*j)).sum()
def fres_int(c2,f,g):
    # I=int_0^g e(c2 x^2 - f x) dx ; complete square: c2 (x-x0)^2 - c2 x0^2, x0=f/(2c2)
    s=2*np.sqrt(c2); x0=f/(2*c2)
    u1=s*(0-x0); u2=s*(g-x0)
    S2,C2=fresnel(u2); S1,C1=fresnel(u1)
    I=(C2-C1)+1j*(S2-S1)  # int e^{i pi u^2/2} du
    return np.exp(-2j*np.pi*c2*x0*x0)*I/s*1.0
def poisson(a0,c1,c2,g,M=40):
    # sum_{j=0}^{g-1} h(j) = sum_m int_{-1/2}^{g-1/2} h(x) e(-m x)dx  (Euler midpoint Poisson), h(x)=e(a0-c1 x+c2 x^2)
    tot=0
    lo=-0.5; hi=g-0.5
    # shift origin to lo: x=lo+y
    for m in range(-M,M+1):
        f=c1+m
        # int_0^g e(a0 - f (lo+y)+c2 (lo+y)^2) dy ; expand c2 lo^2 + (2c2 lo - f) y + c2 y^2
        ph=a0-f*lo+c2*lo*lo; ff=f-2*c2*lo
        tot+=np.exp(2j*np.pi*ph)*fres_int(c2,ff,g)
    return tot
if __name__=="__main__":
    r=np.random.default_rng(0); g=16384
    for t in range(6):
        N=int(10**r.uniform(18,18.9)); v0=int(np.sqrt(N)*r.uniform(.5,1))
        c1=(N%(v0*v0))/(v0*v0); c2=N/v0**3; a0=(N%v0)/v0
        b=brute(a0,c1,c2,g)
        for M in (2,20,200):
            p=poisson(a0,c1,c2,g,M); print(t,M,abs(b-p)/np.sqrt(g),abs(b)/np.sqrt(g))
