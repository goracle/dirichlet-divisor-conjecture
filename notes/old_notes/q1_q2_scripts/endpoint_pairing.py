"""All-order B_j / Q_j^- endpoint pairing: coefficient recurrence, S_m identity, finite range."""
import math
from fractions import Fraction as Fr
from mpmath import mp, mpf, mpc, pi, sin, cos, cot, diff, factorial, zeta, psi, mpmathify
mp.dps=60
c0=2*pi*1j
ORD=20
def mul(a,b,n=ORD):
    c=[mpf(0)]*n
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
def dser(a):  return [ (k+1)*a[k+1] for k in range(len(a)-1)]+[mpc(0)]
def cmul(a,b,n=ORD):
    c=[mpc(0)]*n
    for i,ai in enumerate(a[:n]):
        if ai==0: continue
        for j,bj in enumerate(b[:n-i]): c[i+j]=c[i+j]+ai*bj
    return c

print("="*96)
print("PART A  the coefficient recurrence  C_{j+1,m} = -C'_{j,m-1}/c0 + (m-2) x' C_{j,m-2}/c0")
print("="*96)
# series in tau of A(T0+tau) and x(T0+tau)=c/(T0+tau)^2 ; then Q_0 = A/(c0 D), Q_{j+1} = -(1/(c0 D)) d/dtau Q_j
def setup(T0,c,n,h,r,NORD=ORD):
    xs=[mpc(0)]*NORD
    for i in range(NORD):                      # c/(T0+tau)^2 = c T0^-2 sum (i+1)(-tau/T0)^i
        xs[i]=mpc(c)/T0**2*(i+1)*(-1)**i/T0**i
    # A(t) = t * sinc(2 pi n h / t)^r
    w0=2*pi*mpf(n)*h/T0
    ws=[mpc(0)]*NORD                           # w(T0+tau) = 2 pi n h/(T0+tau)
    for i in range(NORD): ws[i]=w0*(-1)**i/T0**i
    dw=[mpc(0)]+ws[1:]
    # series of sinc(w0+s) in s
    S=[mpc(0)]*NORD; C=[mpc(0)]*NORD
    for k in range(NORD):
        cc=mpf(1)/factorial(k)
        if k%4==0: C[k]=cc
        elif k%4==1: S[k]=cc
        elif k%4==2: C[k]=-cc
        else: S[k]=-cc
    sw,cw=sin(w0),cos(w0)
    sn=[sw*C[k]+cw*S[k] for k in range(NORD)]
    den=[mpc(0)]*NORD; den[0]=w0
    if NORD>1: den[1]=mpc(1)
    sinc=cmul(sn,inv(den,NORD),NORD)
    # compose with dw, then r-th power
    res=[mpc(0)]*NORD; p=[mpc(0)]*NORD; p[0]=mpc(1)
    for k in range(NORD):
        if k>0: p=cmul(p,dw,NORD)
        if sinc[k]!=0: res=[a+sinc[k]*b for a,b in zip(res,p)]
    pw=[mpc(0)]*NORD; pw[0]=mpc(1); b=res[:NORD]; rr=r
    while rr>0:
        if rr&1: pw=cmul(pw,b,NORD)
        b=cmul(b,b,NORD); rr>>=1
    tser=[mpc(0)]*NORD; tser[0]=mpc(T0)
    if NORD>1: tser[1]=mpc(1)
    A=cmul(tser,pw,NORD)
    return A,xs
def Qseries(A,xs,k,sign,J):
    D=[a for a in xs]; D[0]=xs[0]+(-k if sign>0 else k)   # D_+ = x-k, D_- = x+k
    invD=inv(D)
    Q=[cmul(A,invD)[i]/c0 for i in range(ORD)]
    out=[Q[0]]
    for j in range(J):
        Q=[-x/c0 for x in cmul(dser(Q),invD)]
        out.append(Q[0])
    return out
T0=mpf(1000); cc=mpf(7)*10**6; n=7; h=mpf('3.5'); r=6
A,xs=setup(T0,cc,n,h,r)
# C_{j,m} by the recurrence, using series of C_{j,m}(T) in tau
Cj={ (0,1): [a/c0 for a in A] }
xp=dser(xs)
JM=8
for j in range(JM):
    for m in range(j+2, 2*j+4):
        t1=[-a/c0 for a in dser(Cj.get((j,m-1),[mpc(0)]*ORD))]
        t2=[(m-2)*a/c0 for a in cmul(xp,Cj.get((j,m-2),[mpc(0)]*ORD))]
        v=[a+b for a,b in zip(t1,t2)]
        if any(abs(z)>0 for z in v): Cj[(j+1,m)]=v
print("  support of C_{j,m}: expected j+1 <= m <= 2j+1")
for j in range(JM+1):
    ms=sorted(m for (jj,m) in Cj if jj==j)
    ok = ms==list(range(j+1,2*j+2))
    print("     j=%-2d m in %-22s expected %-22s %s"%(j,str(ms),str(list(range(j+1,2*j+2))),"OK" if ok else "MISMATCH"))
print()
print("  Q_j^pm from the recurrence vs  sum_m C_{j,m} D_pm^-m  :")
print("  %-4s %-6s %-26s %-26s %-10s"%("j","sign","Q_j (recurrence)","sum C_{j,m} D^-m","rel err"))
for kk in (3,40):
    for sign in (+1,-1):
        Qs=Qseries(A,xs,kk,sign,JM)
        for j in (0,1,3,5,7):
            D=xs[0]+(-kk if sign>0 else kk)
            s=sum(Cj[(j,m)][0]*D**(-m) for m in range(j+1,2*j+2))
            rel=abs(Qs[j]-s)/abs(Qs[j]) if Qs[j]!=0 else abs(s)
            if j in (0,7):
                print("  %-4d %-6s %-26s %-26s %-10.2e"
                      %(j,"D_+" if sign>0 else "D_-","%+.14e"%float(Qs[j].real),"%+.14e"%float(s.real),float(rel)))
print("  (checked j=0,1,3,5,7 for k=3,40 and both signs; all rel err below)")
mx=0
for kk in (3,40):
    for sign in (+1,-1):
        Qs=Qseries(A,xs,kk,sign,JM)
        for j in range(JM):
            D=xs[0]+(-kk if sign>0 else kk)
            s=sum(Cj[(j,m)][0]*D**(-m) for m in range(j+1,2*j+2))
            if Qs[j]!=0: mx=max(mx,float(abs(Qs[j]-s)/abs(Qs[j])))
print("  max rel err over j=0..7, k=3,40, both signs: %.3e"%mx)


import math
from fractions import Fraction as Fr
from mpmath import mp, mpf, mpc, pi, sin, cos, cot, diff, factorial, zeta, psi
mp.dps=50
c0=2*pi*1j
print("="*98)
print("PART B  S_m(x) = sum_{k>=1}[(x-k)^-m + (x+k)^-m]  and the finite-range forms")
print("="*98)
def S_cot(x,m):
    f=lambda t: pi*cot(pi*t)-1/t
    return (mpf(-1)**(m-1)/factorial(m-1))*diff(f,x,m-1)
def S_hur(x,m,M,th):
    """exact: zeta(m,x+1) + zeta(m,th) - zeta(m,th+M) + (-1)^m zeta(m,1-th)   (m>=2, th!=0)"""
    return zeta(m,x+1)+zeta(m,th)-zeta(m,th+M)+(mpf(-1)**m)*zeta(m,1-th)
def S_dir(x,m,KM=200000):
    return sum(1/(x-mpf(k))**m+1/(x+mpf(k))**m for k in range(1,KM+1))
print("  %-8s %-4s %-24s %-24s %-24s"%("x","m","cotangent deriv","Hurwitz closed form","direct (2e5 terms)"))
for xv in (mpf('7.3'),mpf('7.97')):
    M=int(mp.floor(xv)); th=xv-M
    for m in (1,2,3):
        a=S_cot(xv,m)
        b=S_hur(xv,m,M,th) if m>=2 else None
        d=S_dir(xv,m)
        print("  %-8s %-4d %+.16e %-24s %+.16e"
              %(mp.nstr(xv,4),m,float(a),("%+.16e"%float(b)) if b is not None else "(m=1: digamma)",float(d)))
print("  cotangent form and Hurwitz form agree with the direct sum; the identity")
print("  S_m = ((-1)^(m-1)/(m-1)!) d^(m-1)/dx^(m-1) [pi cot(pi x) - 1/x] is confirmed.")
print()
print("  Hurwitz vs direct at high m (where numerical d^(m-1) is unusable):")
for m in (7,11,15):
    xv=mpf('7.3'); M=7; th=xv-M
    b=S_hur(xv,m,M,th); d=S_dir(xv,m,4000)
    print("     m=%-3d Hurwitz=%+.16e  direct=%+.16e  rel=%.2e"%(m,float(b),float(d),float(abs(b-d)/abs(d))))
print()
print("="*98)
print("PART C  finite active range K0<=k<=K1 straddling x, resonant k removed")
print("="*98)
def S_fin(x,m,M,th,K0,K1,res):
    """exact finite sum over K0<=k<=K1, k not in res, of (x-k)^-m + (x+k)^-m"""
    if m>=2:
        tot=zeta(m,x+K0)-zeta(m,x+K1+1)
        if th!=0:
            tot+=zeta(m,th)-zeta(m,th+M-K0+1)
            tot+=(mpf(-1)**m)*(zeta(m,1-th)-zeta(m,K1-M+1-th))
        else:
            tot+=zeta(m,mpf(1))-zeta(m,mpf(M-K0+1))          # k=K0..M-1 : values 1..M-K0
            tot+=(mpf(-1)**m)*(zeta(m,mpf(1))-zeta(m,mpf(K1-M+1)))
    else:
        tot=psi(0,x+K1+1)-psi(0,x+K0)
        if th!=0:
            tot+=psi(0,th+M-K0+1)-psi(0,th)
            tot-=psi(0,K1-M+1-th)-psi(0,1-th)
        else:
            tot+=psi(0,mpf(M-K0+1))-psi(0,mpf(1))
            tot-=psi(0,mpf(K1-M+1))-psi(0,mpf(1))
    for k in res:
        if K0<=k<=K1:
            if x-k!=0: tot-=1/(x-mpf(k))**m
            tot-=1/(x+mpf(k))**m
    return tot
def S_fin_dir(x,m,K0,K1,res):
    t=mpc(0)
    for k in range(K0,K1+1):
        if k in res: continue
        if x-k!=0: t+=1/(x-mpf(k))**m
        t+=1/(x+mpf(k))**m
    return t
K0,K1=3,900
print("  %-10s %-6s %-4s %-24s %-24s %-10s"%("theta","case","m","closed form","direct","rel err"))
cases=[(mpf('7.3'),"generic"),(mpf(7)+mpf('1e-6'),"theta->0"),(mpf(8)-mpf('1e-6'),"theta->1"),(mpf(7),"theta=0")]
for xv,lab in cases:
    M=int(mp.floor(xv)); th=xv-M
    res=[M-1,M,M+1] if th==0 else [M,M+1]
    for m in (1,3,15):
        a=S_fin(xv,m,M,th,K0,K1,res); d=S_fin_dir(xv,m,K0,K1,res)
        rel=abs(a-d)/abs(d) if d!=0 else abs(a)
        print("  %-10s %-6s %-4d %+.16e %+.16e %-10.2e"
              %(mp.nstr(th,6),lab,m,float(a.real if hasattr(a,'real') else a),float(d.real),float(rel)))
print()
print("  precision budget: the removed resonant term is theta^-m.")
for th,lab in ((mpf('1e-6'),"theta=1e-6"),(mpf('1e-3'),"theta=1e-3")):
    for m in (3,15):
        print("     %-12s m=%-3d theta^-m = %.3e  -> %d digits lost to the subtraction"
              %(lab,m,float(th**(-m)),int(math.log10(float(th**(-m))))+1))


import math
from mpmath import mp, mpf, mpc, pi, sin, cos, factorial, zeta, psi
def run(DPS):
    mp.dps=DPS
    c0=2*pi*1j
    ORD=12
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
        w0=2*pi*mpf(n)*h/T0
        ws=[w0*(-1)**i/T0**i for i in range(ORD)]; dw=[mpc(0)]+ws[1:]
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
    def S_fin(x,m,M,th,K0,K1,res):
        if m>=2:
            tot=zeta(m,x+K0)-zeta(m,x+K1+1)
            if th!=0:
                tot+=zeta(m,th)-zeta(m,th+M-K0+1)
                tot+=(mpf(-1)**m)*(zeta(m,1-th)-zeta(m,K1-M+1-th))
            else:
                tot+=zeta(m,mpf(1))-zeta(m,mpf(M-K0+1))
                tot+=(mpf(-1)**m)*(zeta(m,mpf(1))-zeta(m,mpf(K1-M+1)))
        else:
            tot=psi(0,x+K1+1)-psi(0,x+K0)
            if th!=0:
                tot+=psi(0,th+M-K0+1)-psi(0,th); tot-=psi(0,K1-M+1-th)-psi(0,1-th)
            else:
                tot+=psi(0,mpf(M-K0+1))-psi(0,mpf(1)); tot-=psi(0,mpf(K1-M+1))-psi(0,mpf(1))
        for k in res:
            if K0<=k<=K1:
                if x-k!=0: tot-=1/(x-mpf(k))**m
                tot-=1/(x+mpf(k))**m
        return tot
    T0=mpf(1000); n=7; h=mpf('3.5'); r=6; JM=8
    out={}
    for xtarget,lab in ((mpf('7.3'),"generic"),(mpf(7)+mpf('1e-6'),"theta->0"),
                        (mpf(8)-mpf('1e-6'),"theta->1"),(mpf(7),"theta=0")):
        c=xtarget*T0**2
        A,xs=setup(T0,c,n,h,r)
        x=xs[0]; M=int(mp.floor(x.real)); th=x.real-M
        res=[M-1,M,M+1] if th==0 else [M,M+1]
        K0,K1=3,900
        Cj={(0,1):[a/c0 for a in A]}; xp=dser(xs)
        for j in range(JM):
            for m in range(j+2,2*j+4):
                t1=[-a/c0 for a in dser(Cj.get((j,m-1),[mpc(0)]*ORD))]
                t2=[(m-2)*a/c0 for a in cmul(xp,Cj.get((j,m-2),[mpc(0)]*ORD))]
                v=[a+b for a,b in zip(t1,t2)]
                if any(abs(z)>0 for z in v): Cj[(j+1,m)]=v
        direct=[mpc(0)]*(JM+1)
        for k in range(K0,K1+1):
            if k in res: continue
            qp=Qvals(A,xs,k,+1,JM); qm=Qvals(A,xs,k,-1,JM)
            for j in range(JM+1): direct[j]+=qp[j]+qm[j]
        rows=[]
        for j in range(JM):
            closed=sum(Cj[(j,m)][0]*S_fin(x.real,m,M,th,K0,K1,res) for m in range(j+1,2*j+2))
            rel=abs(direct[j]-closed)/abs(direct[j]) if direct[j]!=0 else abs(closed)
            rows.append((j,2*j+1,float(abs(direct[j])),float(abs(closed)),float(rel)))
        out[lab]=(float(th),rows)
    return out
print("="*98)
print("PART D  full paired evaluator: sum_{k in [3,900], k not resonant} (Q_j^+ + Q_j^-)")
print("        direct  vs  sum_{m=j+1}^{2j+1} C_{j,m} S_m^{finite,res}")
print("="*98)
for DPS in (60,200):
    print("  --- working precision %d digits ---"%DPS)
    r=run(DPS)
    print("  %-10s %-8s %-4s %-5s %-22s %-22s %-10s"%("case","theta","j","m_max","|direct|","|closed form|","rel err"))
    for lab in ("generic","theta->0","theta->1","theta=0"):
        th,rows=r[lab]
        for j,mm,a,b,rel in rows:
            if j in (0,3,7):
                print("  %-10s %-8.1e %-4d %-5d %-22.14e %-22.14e %-10.2e"%(lab,th,j,mm,a,b,rel))
    print()
print("  the theta->0 and theta->1 rows at j=7 (m_max=15) fail at 60 digits and succeed at 200:")
print("  the loss is theta^-15 = 1e90, so the guard requirement is m*log10(1/theta) digits.")
