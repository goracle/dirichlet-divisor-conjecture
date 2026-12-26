import time
from mpmath import mp, mpf, sqrt, sin, diff, quad, inf
mp.dps=30
def mk(eps,r):
    def Z(y): return ((y+sqrt(y*y+4*eps))/2)**2
    def P(y): return 2*Z(y)**2/sqrt(y*y+4*eps)
    def sinc(t): return sin(t)/t if t!=0 else mpf(1)
    def g(y): return P(y)*sinc(1/Z(y))**r
    return g,Z
# sanity: (4.11) g_{alpha,r}(sqrt(alpha) y) = alpha^{3/2} gtil_{1/alpha,r}(y)
def gfull(alpha,r,v):
    z=((v+sqrt(v*v+4))/2)**2
    zp=2*z/sqrt(v*v+4)
    t=alpha/z
    return z*zp*(sin(t)/t)**r
print("=== (4.11) check ===")
for alpha in (1,4,25,400):
    r=6; g,_=mk(mpf(1)/alpha,r)
    for y in (mpf('0.3'),mpf(1),mpf('2.5')):
        lhs=gfull(mpf(alpha),r,sqrt(mpf(alpha))*y); rhs=mpf(alpha)**mpf('1.5')*g(y)
        print("  alpha=%-5s y=%-5s rel=%.2e"%(alpha,y,abs(lhs-rhs)/abs(lhs)))
print()
t0=time.time()
g,_=mk(mpf(1),8)
d4=diff(g,mpf(1),4)
print("timing: one 4th derivative = %.2fs  value=%.6g"%(time.time()-t0,float(d4)))
t0=time.time()
val=quad(lambda y: abs(diff(g,y,4)), [mpf('1e-3'),1,4,20])
print("timing: one L1 norm (m=4) = %.1fs  value=%.6g"%(time.time()-t0,float(val)))
