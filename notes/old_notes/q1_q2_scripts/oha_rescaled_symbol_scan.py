import time, math
from mpmath import mp, mpf, sqrt, sin, diff, quad
mp.dps=50
def norm1(eps,r,m):
    eps=mpf(eps)
    def Z(y): return ((y+sqrt(y*y+4*eps))/2)**2
    def g(y):
        t=1/Z(y)
        return 2*Z(y)**2/sqrt(y*y+4*eps)*(sin(t)/t)**r
    ytop=max(mpf(25),10*mpf(r)**mpf('0.25'))
    pts=[mpf('1e-9'),mpf('0.05'),mpf('0.3'),mpf(1),mpf(3),mpf(8),ytop]
    return float(quad(lambda y: abs(diff(g,y,m)), pts))
print("=== no interior spike in eps?  (m=4, r=8) ===")
print("  %-9s %-12s"%("eps","L1"))
for eps in ('1','0.5','0.2','0.08','0.03','0.01','0.003','1e-4','1e-9'):
    print("  %-9s %-12.6g"%(eps,norm1(eps,8,4)))
print()
print("=== m=8 (needs r>=16) ===")
print("  %-9s %-12s %-12s %-12s"%("eps","r=16","r=24","r=32"))
for eps in ('1','0.01','1e-8'):
    print("  %-9s %-12.5g %-12.5g %-12.5g"%(eps,norm1(eps,16,8),norm1(eps,24,8),norm1(eps,32,8)))
print()
print("=== r-growth at eps=1 (the worst case for r), fitted exponent ===")
for m in (4,6):
    rs=[2*m,3*m,4*m,6*m,8*m]
    vs=[norm1('1',r,m) for r in rs]
    # least-squares slope of log v vs log r
    n=len(rs); lx=[math.log(r) for r in rs]; ly=[math.log(v) for v in vs]
    mx=sum(lx)/n; my=sum(ly)/n
    slope=sum((a-mx)*(b-my) for a,b in zip(lx,ly))/sum((a-mx)**2 for a in lx)
    print("  m=%d  r=%s"%(m,rs))
    print("        L1=%s"%["%.4g"%v for v in vs])
    print("        fitted exponent p in L1 ~ r^p : %.3f   (claim needs p <= %d)"%(slope,m))
