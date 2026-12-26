from mpmath import mp, mpf, sqrt, sin, diff, quad
mp.dps=40
def g(v,al,r):
    zz=((v+sqrt(v*v+4))/2)**2
    t=al/zz
    return zz*(2*zz/sqrt(v*v+4))*(sin(t)/t)**r
def L1(al,r,m):
    al=mpf(al)
    vt=max(mpf(40),20*sqrt(1/al) if al<1 else 30*sqrt(al))
    pts=[-vt,-mpf(8),-mpf(2),mpf(0),mpf(2),mpf(8),vt]
    return float(quad(lambda v: abs(diff(lambda t: g(t,al,r),v,m)), pts))
print("CLAIM:  ||g_{alpha,r}^{(m)}||_1  <=  C_m r^m * min(alpha^2, alpha^{2-m/2})")
print("  i.e. ~alpha^2 for alpha<=1 (bounded case) and ~alpha^{2-m/2} for alpha>=1 (section 21)")
print()
for m in (4,6):
    r=2*m
    print("  m=%d, r=%d   predicted slope in log-log: +2 below alpha=1, %+.1f above"%(m,r,2-m/2.))
    print("    %-10s %-16s %-14s %-14s"%("alpha","L1","L1/alpha^2","L1/alpha^{2-m/2}"))
    prev=None
    for al in ('0.01','0.1','0.3','1','3','10','100'):
        a=mpf(al); v=L1(a,r,m)
        print("    %-10s %-16.6g %-14.6g %-14.6g"%(al,v,v/float(a)**2,v/float(a)**(2-m/2.)))
    print()
