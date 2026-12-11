"""Integer-only form of the two inequalities, for direct Lean transcription:
   (i)  4*D*H(u,v) <= (t+s)^2                            [AM-GM, unconditional]
   (ii) max(A,B)   <= isqrt(4*D*n) + 1                   [intercept bound]
   (iii) #mediant lines meeting Pi(n1) cap band
           <= isqrt(4*D*n1) - isqrt(4*D*n0) + 2"""
import sladkey_model as P
from math import isqrt

def Hts(f,t,s): return f.K*t*s - f.q*t*t - f.p*s*s

bad_i=bad_ii=bad_iii=0; tot=0; worst_ii=-10; worst_iii=-10
for Nbig in (10**9,10**11,10**13):
    hw=int(round(Nbig**0.4)); n0=Nbig-hw; n1=Nbig+hw+1
    r0={a:N for a,N in P.roots(n0)}; r1={a:N for a,N in P.roots(n1)}
    stack=[(r0[a],r1[a]) for a in sorted(set(r0)&set(r1))]
    cnt=0
    while stack and cnt<2500:
        N0,N1=stack.pop()
        if N0.f.key()!=N1.f.key(): continue
        g0,st0=P.global_split(n0,N0); g1,st1=P.global_split(n1,N1)
        if g0 is None or g1 is None: continue
        cnt+=1; tot+=1
        M1=st1[1]; f=M1.f; U,A,B,_,u4,v4,v5,_=g1
        # (i) on a sample of lattice points of the node
        T0,T1,S0,S1=M1.c1+1,M1.c1+M1.w,M1.c2+1,M1.c2+M1.h
        for t in (T0,(T0+T1)//2,T1):
            for s in (S0,(S0+S1)//2,S1):
                if 4*f.D*Hts(f,t,s) > (t+s)**2: bad_i+=1
        # (ii)
        slack = isqrt(4*f.D*n1)+1 - max(A,B)
        worst_ii=max(worst_ii,-slack)
        if slack<0: bad_ii+=1
        # (iii) exact line count, only when the node is small enough to enumerate
        if M1.w*M1.h<=200000:
            V1=v5+M1.c2
            rs=set()
            for t in range(T0,T1+1):
                for s in range(S0,S1+1):
                    if ((t<=U and t+s<=A) or (t>U and s<=V1 and t+s<=B)) and n0<Hts(f,t,s)<=n1:
                        rs.add(t+s)
            bound = isqrt(4*f.D*n1)-isqrt(4*f.D*n0)+2
            worst_iii=max(worst_iii,len(rs)-bound)
            if len(rs)>bound: bad_iii+=1
        stack.append((st0[5],st1[5])); stack.append((st0[6],st1[6]))
print("paired branch states examined:", tot)
print("  (i)   4*D*H <= (t+s)^2                      violations:", bad_i)
print("  (ii)  max(A,B) <= isqrt(4*D*n1)+1           violations:", bad_ii,
      "  worst overshoot:", worst_ii)
print("  (iii) #lines <= isqrt(4D n1)-isqrt(4D n0)+2 violations:", bad_iii,
      "  worst overshoot:", worst_iii)
