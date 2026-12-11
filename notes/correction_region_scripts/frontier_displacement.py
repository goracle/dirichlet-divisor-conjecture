"""Does min(p,q) <= P control the displacement, or only D?"""
import sladkey_model as P
from math import sqrt

def Hw(N): return int(round(N**0.4))

def paired(Nbig, C=P.C2DEF):
    hw=Hw(Nbig); n0=Nbig-hw; n1=Nbig+hw+1; dn=n1-n0
    Pf=-(-Nbig//(hw*hw))
    r0={a:N for a,N in P.roots(n0)}; r1={a:N for a,N in P.roots(n1)}
    rows=[]; stack=[(r0[a],r1[a]) for a in sorted(set(r0)&set(r1))]
    while stack:
        N0,N1=stack.pop()
        if N0.f.key()!=N1.f.key(): continue
        g0,st0=P.global_split(n0,N0,C); g1,st1=P.global_split(n1,N1,C)
        if g0 is None or g1 is None: continue
        f=N0.f
        rows.append(dict(dmax=max(abs(g1[0]-g0[0]),abs(g1[1]-g0[1]),
                                 abs(g1[2]-g0[2]),abs(g1[3]-g0[3])),
                         p=f.p,q=f.q,D=f.D,m=min(f.p,f.q),Mx=max(f.p,f.q),
                         w=N0.w,h=N0.h))
        stack.append((st0[5],st1[5])); stack.append((st0[6],st1[6]))
    return Nbig,hw,dn,Pf,rows

print("%-14s %6s %8s | states with min(p,q)<=P : %s"%("N","P","dn","max displacement, max D/P, max maxp/P"))
for Nbig in (10**10,10**12,10**14,10**15):
    Nb,hw,dn,Pf,rows=paired(Nbig)
    sub=[x for x in rows if x['m']<=Pf]
    subD=[x for x in rows if x['D']<=Pf]
    subM=[x for x in rows if x['Mx']<=Pf]
    def rep(s,lab):
        if not s: print("   %-18s (none)"%lab); return
        print("   %-18s n=%-6d max|disp|=%-4d  max D/P=%8.1f  max(p,q)/P=%8.1f"
              %(lab,len(s),max(x['dmax'] for x in s),
                max(x['D'] for x in s)/Pf, max(x['Mx'] for x in s)/Pf))
    print("N=%-13d P=%-7d dn=%-9d  all states=%d"%(Nb,Pf,dn,len(rows)))
    rep(sub,"min(p,q) <= P"); rep(subD,"D <= P"); rep(subM,"max(p,q) <= P")
    rep(rows,"all paired states")
