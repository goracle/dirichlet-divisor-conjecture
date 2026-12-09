#!/usr/bin/env python3
"""
Isolate the SP constant from the endpoint.
 (A) SMOOTH a-cutoff w(a)=exp(-(a/Y)^6): no summation endpoint, so if the derived
     dual matches the primal, the stationary-phase constant (1/sqrt2) and phase
     (+pi/4) are correct.
 (B) SHARP a-cutoff 1_{a<=Y}: the primal differs from the same dual by the a=Y
     endpoint (incomplete-Fresnel) term; we measure its size.

primal_w = sum_a w(a) sum_n (a/n^2) cos(2 pi nN/a) sinc(h n/a)^r
dual_w   = sum_{n,k>=1} (1/sqrt2) N^{3/4}(nk)^{-5/4} sinc(h sqrt(nk/N))^r
                        w(sqrt(Nn/k)) cos(4 pi sqrt(Nnk)+pi/4)
"""
import numpy as np
def sinc(x):
    x=np.asarray(x,float);o=np.ones_like(x);nz=x!=0
    o[nz]=np.sin(np.pi*x[nz])/(np.pi*x[nz]);return o

def primal(N,Y,h,r,sharp):
    O=0.0; amax = Y if sharp else int(np.ceil(1.9*Y))
    for a in range(1,amax+1):
        w = 1.0 if sharp else np.exp(-(a/Y)**6)
        nmax=int(np.ceil(6.5*a/h))+3; n=np.arange(1,nmax+1)
        W=sinc(h*n/a)**r
        O+= w*np.sum((a/n**2.0)*np.cos(2*np.pi*n*(N/a))*W)
    return O

def dual(N,Y,h,r,sharp,nkcap=25.0):
    Q=N/Y**2; M=N/h**2; D=0.0
    nmax=int(np.ceil(np.sqrt((nkcap*M)/max(Q*0.02,1e-9))))+2
    for n in range(1,nmax+1):
        if sharp: klo=max(1,int(np.ceil(Q*n)))
        else:     klo=max(1,int(np.ceil(0.02*Q*n)))   # w(a_*) handles low-k
        kmax=int(np.floor(nkcap*M/n))
        if kmax<klo: continue
        k=np.arange(klo,kmax+1); m=n*k.astype(float)
        astar=np.sqrt(N*n/k)
        w = np.ones_like(astar) if sharp else np.exp(-(astar/Y)**6)
        W=sinc(h*np.sqrt(m/N))**r
        amp=(1/np.sqrt(2))*N**0.75*m**(-1.25)*W*w
        D+=np.sum(amp*np.cos(4*np.pi*np.sqrt(N*m)+np.pi/4))
    return D

if __name__=="__main__":
    r=6
    print("(A) SMOOTH cutoff w(a)=exp(-(a/Y)^6): tests the SP constant/phase (no endpoint)")
    print(f"{'N':>9} {'Y':>5} {'h':>4} {'primal_w':>12} {'dual_w':>12} {'ratio':>8}")
    for (N,Y,h) in [(1_000_000,500,2.0),(2_000_000,700,2.0),(4_000_000,1000,2.0)]:
        O=primal(N,Y,h,r,sharp=False); D=dual(N,Y,h,r,sharp=False)
        print(f"{N:>9} {Y:>5} {h:>4} {O:>12.3f} {D:>12.3f} {(O/D if D else float('nan')):>8.4f}")
    print("\n(B) SHARP cutoff 1_{a<=Y}: primal - dual = a=Y endpoint (incomplete Fresnel)")
    print(f"{'N':>9} {'Y':>5} {'primal':>12} {'dual':>12} {'endpoint=O-D':>13} {'|O-D|/|O|':>10}")
    for (N,Y,h) in [(1_000_000,500,2.0),(2_000_000,700,2.0),(4_000_000,1000,2.0)]:
        O=primal(N,Y,h,r,sharp=True); D=dual(N,Y,h,r,sharp=True)
        print(f"{N:>9} {Y:>5} {O:>12.3f} {D:>12.3f} {O-D:>13.3f} {abs(O-D)/max(1e-9,abs(O)):>10.4f}")
