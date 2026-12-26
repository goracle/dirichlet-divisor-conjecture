from mpmath import mp, mpf, exp, quad, gamma, sqrt
mp.dps=30
print("=== Gamma formula:  int_0^inf u^b e^{-u^-4} du = (1/4) Gamma((-b-1)/4),  b < -1 ===")
for b in (-2,-3,mpf('-1.5'),-9,-17):
    lhs=quad(lambda u: u**mpf(b)*exp(-u**(-4)),[mpf('1e-8'),mpf('0.5'),1,mpf(4),mpf(80)])
    rhs=gamma(mpf(-b-1)/4)/4
    print("   b=%-6s lhs=%-18.10g rhs=%-18.10g rel=%.2e"%(b,float(lhs),float(rhs),abs(lhs-rhs)/abs(rhs)))
print()
print("=== Lemma 3:  y^2 <= Z_eps(y) <= y^2 (1 + eps/y^2)^2 ===")
def Z(y,eps): return ((y+sqrt(y*y+4*eps))/2)**2
bad=0; worst=mpf(0)
for eps in ('1','0.5','0.1','0.01','1e-6'):
    e=mpf(eps)
    for y in ('0.1','0.5','1','2','5','20'):
        yy=mpf(y); z=Z(yy,e); lo=yy**2; hi=yy**2*(1+e/yy**2)**2
        if not (lo<=z<=hi): bad+=1
        worst=max(worst,(z-lo)/lo)
print("   violations over 30 (eps,y) pairs: %d"%bad)
print("   max relative excess of Z over y^2 on that grid: %.4g"%float(worst))
print()
print("   at y >= y_* = (r/6)^{1/4} with eps <= 1, the slack eps/y^2 <= (6/r)^{1/2}:")
for r in (8,32,128,512):
    ys=(mpf(r)/6)**mpf('0.25')
    print("     r=%-5d y_*=%-8.4f  bound (6/r)^(1/2)=%-10.5f  actual eps/y_*^2 at eps=1: %.5f"
          %(r,float(ys),float(sqrt(mpf(6)/r)),float(1/ys**2)))
