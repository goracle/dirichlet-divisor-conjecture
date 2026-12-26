"""Brute-force verification of the branch-partition overlay identity,
in the common Farey chart, on real paired states."""
import sladkey_model as P
from math import sqrt

def Hts(f,t,s): return f.K*t*s - f.q*t*t - f.p*s*s

def rect(N): return (N.c1+1, N.c1+N.w, N.c2+1, N.c2+N.h)

def pieces(N,U,V0,V1):
    """global-chart predicates for Pi_L, Pi_R, G1, G2 on post-strip node N."""
    T0,T1,S0,S1 = rect(N)
    A = U+V0; B = U+1+V1
    outL = T0+S1-1     # left child's r-ceiling  (u+v <= h)
    outR = T1+S0-1     # right child's r-ceiling (u+v <= w)
    def inR(t,s): return T0<=t<=T1 and S0<=s<=S1
    def piL(t,s): return inR(t,s) and t<=U and t+s<=A
    def piR(t,s): return inR(t,s) and t>U and s<=V1 and t+s<=B
    def g1(t,s):  return inR(t,s) and t<=U and A<t+s<=outL
    def g2(t,s):  return inR(t,s) and s<=V1 and B<t+s<=outR
    return dict(T0=T0,T1=T1,S0=S0,S1=S1,A=A,B=B,U=U,V0=V0,V1=V1,
                outL=outL,outR=outR,inR=inR,piL=piL,piR=piR,g1=g1,g2=g2)

def collect(Nbig, maxcells=400000, want=40):
    hw=int(round(Nbig**0.4)); n0=Nbig-hw; n1=Nbig+hw+1
    r0={a:N for a,N in P.roots(n0)}; r1={a:N for a,N in P.roots(n1)}
    out=[]; stack=[(r0[a],r1[a]) for a in sorted(set(r0)&set(r1))]
    while stack and len(out)<want:
        N0,N1=stack.pop()
        if N0.f.key()!=N1.f.key(): continue
        g0,st0=P.global_split(n0,N0); g1_,st1=P.global_split(n1,N1)
        if g0 is None or g1_ is None: continue
        M0=st0[1]; M1=st1[1]
        if M0.w*M0.h<=maxcells and M1.w*M1.h<=maxcells:
            out.append((n0,n1,M0,M1,g0,g1_))
        stack.append((st0[5],st1[5])); stack.append((st0[6],st1[6]))
    return out

def check(n0,n1,M0,M1,g0,g1_):
    f=M0.f
    U0,A0,B0,S0_,u40,v40,v50,_=g0
    U1,A1,B1,S1_,u41,v41,v51,_=g1_
    V0_0,V1_0 = v40+M0.c2, v50+M0.c2
    V0_1,V1_1 = v41+M1.c2, v51+M1.c2
    p0=pieces(M0,U0,V0_0,V1_0); p1=pieces(M1,U1,V0_1,V1_1)
    tlo=min(p0['T0'],p1['T0']); thi=max(p0['T1'],p1['T1'])
    slo=min(p0['S0'],p1['S0']); shi=max(p0['S1'],p1['S1'])
    errs=[]; rext=[]
    cover0=cover1=0; band_in_pi1=0
    for t in range(tlo,thi+1):
        for s in range(slo,shi+1):
            Hv=Hts(f,t,s)
            # (i) cover-cone identity at each endpoint
            for (pp,n) in ((p0,n0),(p1,n1)):
                lhs = pp['inR'](t,s) and Hv<=n
                rhs = (pp['piL'](t,s) or pp['piR'](t,s) or pp['g1'](t,s) or pp['g2'](t,s)) and Hv<=n
                if lhs!=rhs: errs.append(('cover',t,s,n))
            inband = n0<Hv<=n1
            pi1 = p1['piL'](t,s) or p1['piR'](t,s)
            if pi1 and inband:
                band_in_pi1+=1
                # (ii) within R_0, Pi^1 cap band must sit in G1^0 or G2^0
                if p0['inR'](t,s):
                    if not (p0['g1'](t,s) or p0['g2'](t,s)):
                        errs.append(('overlay',t,s))
                rext.append(t+s)
    # (iii) predicted r-strip width for Pi^1 cap band
    gam0 = V0_0-V1_0-1
    pred = max(A1,B1) - min(A0,B0) + 1
    got = (max(rext)-min(rext)+1) if rext else 0
    return dict(errs=errs,npi1band=band_in_pi1,r_extent=got,pred_r=pred,
                dU=U1-U0,dA=A1-A0,dB=B1-B0,gam0=gam0,gam1=V0_1-V1_1-1,
                D=f.D,p=f.p,q=f.q,w=M1.w,h=M1.h)

tot=0; bad=0
print("%-6s %-6s %-6s %-5s %-5s %-5s %-5s %-7s %-8s %-6s"
      %("D","w","h","dU","dA","dB","gam","|Pi1^b|","r-extent","pred"))
for Nbig in (10**8, 10**9, 10**10):
    for args in collect(Nbig):
        r=check(*args); tot+=1
        if r['errs']: bad+=1; print("  ERRORS:", r['errs'][:3], r)
        print("%-6d %-6d %-6d %-5d %-5d %-5d %-5d %-7d %-8d %-6d"
              %(r['D'],r['w'],r['h'],r['dU'],r['dA'],r['dB'],r['gam0'],
                r['npi1band'],r['r_extent'],r['pred_r']))
print("\nstates checked:", tot, " with identity violations:", bad)
