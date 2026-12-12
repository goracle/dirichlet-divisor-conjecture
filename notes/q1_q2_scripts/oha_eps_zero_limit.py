from mpmath import mp, mpf, sqrt, sin, diff, quad
mp.dps=50
def norm1(eps,r,m):
    eps=mpf(eps)
    def Z(y): return ((y+sqrt(y*y+4*eps))/2)**2
    def g(y):
        t=1/Z(y)
        return 2*Z(y)**2/sqrt(y*y+4*eps)*(sin(t)/t)**r
    ytop=max(mpf(30),12*mpf(r)**mpf('0.25'))
    return float(quad(lambda y: abs(diff(g,y,m)),
        [mpf('1e-9'),mpf('0.05'),mpf('0.3'),mpf(1),mpf(3),mpf(8),ytop]))
def norm1_eps0(r,m):
    # the eps = 0 profile in closed form: gtil = 2 y^3 sinc(1/y^2)^r
    def g(y):
        t=1/(y*y)
        return 2*y**3*(sin(t)/t)**r
    ytop=max(mpf(30),12*mpf(r)**mpf('0.25'))
    return float(quad(lambda y: abs(diff(g,y,m)),
        [mpf('1e-9'),mpf('0.05'),mpf('0.3'),mpf(1),mpf(3),mpf(8),ytop]))
print("=== eps->0 saturation against the exact eps=0 profile  2y^3 sinc(1/y^2)^r ===")
print("  %-4s %-4s %-14s %-14s %-9s"%("m","r","eps=1e-9","eps=0 exactly","rel diff"))
for m,r in ((4,8),(4,24),(6,12),(8,16)):
    a=norm1('1e-9',r,m); b=norm1_eps0(r,m)
    print("  %-4d %-4d %-14.7g %-14.7g %-9.1e"%(m,r,a,b,abs(a-b)/abs(b)))
print()
print("=== at the sup (eps->0): is it bounded in r? ===")
print("  %-4s %-6s %-14s"%("m","r","L1 at eps=0"))
for m in (4,6):
    for r in (2*m,4*m,8*m,16*m):
        print("  %-4d %-6d %-14.6g"%(m,r,norm1_eps0(r,m)))
