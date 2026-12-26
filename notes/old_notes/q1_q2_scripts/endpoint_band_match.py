import math
from mpmath import mp, mpf, mpc, pi, sin, cos, sqrt, factorial
# Lemma-A coefficients C_{j,m} and Q_j^{+-} at a given k, vs the (8.1) subtracted term.
def run(DPS=120,ORD=14,JM=8):
    mp.dps=DPS; c0=2*pi*1j
    def cmul(a,b,n=ORD):
        c=[mpc(0)]*n
        for i,ai in enumerate(a[:n]):
            if ai==0: continue
            for j,bj in enumerate(b[:n-i]): c[i+j]=c[i+j]+ai*bj
        return c
    def inv(a,n=ORD):
        c=[mpc(0)]*n; c[0]=1/a[0]
        for k in range(1,n):
            s=mpc(0)
            for i in range(1,k+1):
                if i<len(a): s+=a[i]*c[k-i]
            c[k]=-s/a[0]
        return c
    def dser(a): return [(k+1)*a[k+1] for k in range(len(a)-1)]+[mpc(0)]
    def setup(T0,c,n,h,r):
        xs=[mpc(c)/T0**2*(i+1)*(-1)**i/T0**i for i in range(ORD)]
        w0=2*pi*mpf(n)*h/T0; ws=[w0*(-1)**i/T0**i for i in range(ORD)]
        dw=[mpc(0)]+ws[1:]
        S=[mpc(0)]*ORD; C=[mpc(0)]*ORD
        for k in range(ORD):
            cc=mpf(1)/factorial(k)
            if k%4==0: C[k]=cc
            elif k%4==1: S[k]=cc
            elif k%4==2: C[k]=-cc
            else: S[k]=-cc
        sn=[sin(w0)*C[k]+cos(w0)*S[k] for k in range(ORD)]
        den=[mpc(0)]*ORD; den[0]=w0; den[1]=mpc(1)
        sinc=cmul(sn,inv(den))
        res=[mpc(0)]*ORD; p=[mpc(0)]*ORD; p[0]=mpc(1)
        for k in range(ORD):
            if k>0: p=cmul(p,dw)
            if sinc[k]!=0: res=[a+sinc[k]*b for a,b in zip(res,p)]
        pw=[mpc(0)]*ORD; pw[0]=mpc(1); b=res[:]; rr=r
        while rr>0:
            if rr&1: pw=cmul(pw,b)
            b=cmul(b,b); rr>>=1
        ts=[mpc(0)]*ORD; ts[0]=mpc(T0); ts[1]=mpc(1)
        return cmul(ts,pw),xs
    def Qj(A,xs,k,sign,J):
        D=[a for a in xs]; D[0]=xs[0]+(-k if sign>0 else k)
        iD=inv(D); Q=[z/c0 for z in cmul(A,iD)]; out=[Q[0]]
        for j in range(J): Q=[-z/c0 for z in cmul(dser(Q),iD)]; out.append(Q[0])
        return out
    T0=mpf(1000); n=5; h=mpf('2.5'); r=6; c=mpf('7340.3')*T0**2
    A,xs=setup(T0,c,n,h,r); x=xs[0].real
    Cj={(0,1):[a/c0 for a in A]}; xp=dser(xs)
    for j in range(JM):
        for m in range(j+2,2*j+4):
            t1=[-a/c0 for a in dser(Cj.get((j,m-1),[mpc(0)]*ORD))]
            t2=[(m-2)*a/c0 for a in cmul(xp,Cj.get((j,m-2),[mpc(0)]*ORD))]
            v=[a+b for a,b in zip(t1,t2)]
            if any(abs(z)>0 for z in v): Cj[(j+1,m)]=v
    # the transition band around k0 = x (|u_Y| <= U  <=>  |sqrt k - sqrt k0| small)
    k0=int(mp.floor(x)); band=list(range(k0-3,k0+4))
    print("  x = f'(Y) = %.6f,  k0 = %d,  band = %s"%(float(x),k0,band))
    print("  %-5s %-4s %-26s %-26s %-10s"%("k","j","Q_j^+ + Q_j^-","sum_m C_{j,m} pairTerm","rel err"))
    worst=mpf(0)
    for k in band:
        qp=Qj(A,xs,k,+1,JM); qm=Qj(A,xs,k,-1,JM)
        for j in (0,3,7):
            lhs=qp[j]+qm[j]
            rhs=sum(Cj[(j,m)][0]*((x-mpf(k))**(-m)+(x+mpf(k))**(-m))
                    for m in range(j+1,2*j+2))
            rel=abs(lhs-rhs)/abs(lhs) if lhs!=0 else abs(rhs)
            worst=max(worst,rel)
            if k in (k0-3,k0,k0+3):
                print("  %-5d %-4d %-26.16e %-26.16e %-10.2e"%(k,j,abs(lhs),abs(rhs),float(rel)))
    print()
    print("  worst relative error over all %d band points x {j=0..7}: %.3e"%(len(band),float(worst)))
print("TERM-BY-TERM MATCH on the transition band:")
print("the quantity the band evaluator forms (Q_j^+ + Q_j^- from the IBP recurrence)")
print("vs the quantity (8.1) subtracts (sum_m C_{j,m} pairTerm).  Must be identical.")
print()
run()
