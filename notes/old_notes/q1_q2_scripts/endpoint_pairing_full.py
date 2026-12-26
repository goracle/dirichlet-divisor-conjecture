import math
from mpmath import mp, mpf, mpc, pi, sin, cos, cot, diff, factorial, zeta, psi
def run(DPS,BAND=2,KD=6000):
    mp.dps=DPS; c0=2*pi*1j; ORD=12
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
    def Qvals(A,xs,k,sign,J):
        D=[a for a in xs]; D[0]=xs[0]+(-k if sign>0 else k)
        iD=inv(D); Q=[z/c0 for z in cmul(A,iD)]; out=[Q[0]]
        for j in range(J): Q=[-z/c0 for z in cmul(dser(Q),iD)]; out.append(Q[0])
        return out
    # ---- full-range S_m, and the integer-resonance regularisation ----
    def S_full(x,m,M,th):
        if th!=0:
            if m>=2: return zeta(m,x+1)+zeta(m,th)-zeta(m,th+M)+(mpf(-1)**m)*zeta(m,1-th)
            f=lambda t: pi*cot(pi*t)-1/t
            return f(x)
        # x = M integer: drop ONLY the singular D_+ term.  S_m^reg = (1+(-1)^m) zeta(m) - M^-m,
        # S_1^reg = -1/M.  The finite D_- piece (2M)^-m is KEPT; the band subtraction removes it.
        if m==1: return -1/mpf(M)          # lim_{x->M} [pi cot pi x - 1/x - 1/(x-M)]
        return (1+(mpf(-1)**m))*zeta(m) - mpf(M)**(-m)
    def S_tail(x,m,M,th,K):          # sum over k>K  (K>M), exact
        if m==1: return psi(0,mpf(K+1)-x)-psi(0,mpf(K+1)+x)   # paired: only the sum converges
        return zeta(m,x+K+1)+(mpf(-1)**m)*zeta(m,mpf(K+1)-x)
    T0=mpf(1000); n=7; h=mpf('3.5'); r=6; JM=8
    out={}
    for xt,lab in ((mpf('7.3'),"generic"),(mpf(7)+mpf('1e-6'),"th->0+"),
                   (mpf(8)-mpf('1e-6'),"th->1-"),(mpf(7),"th=0")):
        c=xt*T0**2; A,xs=setup(T0,c,n,h,r)
        x=xs[0].real; M=int(mp.floor(x)); th=x-M
        band=[k for k in range(max(1,M-BAND),M+BAND+1)]
        Cj={(0,1):[a/c0 for a in A]}; xp=dser(xs)
        for j in range(JM):
            for m in range(j+2,2*j+4):
                t1=[-a/c0 for a in dser(Cj.get((j,m-1),[mpc(0)]*ORD))]
                t2=[(m-2)*a/c0 for a in cmul(xp,Cj.get((j,m-2),[mpc(0)]*ORD))]
                v=[a+b for a,b in zip(t1,t2)]
                if any(abs(z)>0 for z in v): Cj[(j+1,m)]=v
        # direct: partial sum over 1<=k<=KD minus band, plus exact analytic tail
        direct=[mpc(0)]*(JM+1)
        for k in range(1,KD+1):
            if k in band: continue
            qp=Qvals(A,xs,k,+1,JM); qm=Qvals(A,xs,k,-1,JM)
            for j in range(JM+1): direct[j]+=qp[j]+qm[j]
        for j in range(JM):
            direct[j]+=sum(Cj[(j,m)][0]*S_tail(x,m,M,th,KD) for m in range(j+1,2*j+2))
        rows=[]
        for j in range(JM):
            offband=sum(Cj[(j,m)][0]*(S_full(x,m,M,th)
                        -sum((1/(x-mpf(k))**m if x-k!=0 else mpf(0))+1/(x+mpf(k))**m for k in band))
                        for m in range(j+1,2*j+2))
            rel=abs(direct[j]-offband)/abs(direct[j]) if direct[j]!=0 else abs(offband)
            rows.append((j,2*j+1,float(abs(direct[j])),float(abs(offband)),float(rel)))
        out[lab]=(float(th),rows)
    return out
print("="*100)
print("FULL-RANGE evaluator: S_m(x) over ALL k>=1 minus the finite band, vs")
print("  direct partial sum over 1<=k<=4000 (band removed) plus the exact analytic tail")
print("="*100)
for DPS in (220,):
    print("  --- %d digits ---"%DPS); r=run(DPS)
    print("  %-9s %-9s %-4s %-5s %-21s %-21s %-10s"%("case","theta","j","m_max","|direct+tail|","|S_full - band|","rel err"))
    for lab in ("generic","th->0+","th->1-","th=0"):
        th,rows=r[lab]
        for j,mm,a,b,rel in rows:
            if True: print("  %-9s %-9.1e %-4d %-5d %-21.13e %-21.13e %-10.2e"%(lab,th,j,mm,a,b,rel))
    print()
# integer regularisation check, including m=1
mp.dps=60
print("="*100); print("INTEGER RESONANCE  S_m^reg(M) = (1+(-1)^m) zeta(m) - M^-m   (m>=2),  S_1^reg = -1/M")
print("="*100)
for M in (7,40):
    print("  M=%d"%M)
    for m in (1,2,3,15):
        zz=zeta(m) if m>=2 else mpf(0)
        cf=(-1/mpf(M) if m==1 else (1+(mpf(-1)**m))*zeta(m)-mpf(M)**(-m))
        dr=sum((1/(mpf(M-k))**m if k!=M else mpf(0))+(1/mpf(M+k))**m for k in range(1,400001))
        if m==1: dr=sum(1/(mpf(M-k))+1/mpf(M+k) for k in range(1,400001) if k!=M)+1/mpf(2*M)
        print("     m=%-3d closed=%+.16e  direct(4e5 terms)=%+.16e  rel=%.2e"
              %(m,float(cf),float(dr),float(abs(cf-dr)/abs(cf))))
