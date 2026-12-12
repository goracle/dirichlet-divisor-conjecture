from mpmath import mp, mpf, sqrt, sin, exp, diff, quad
mp.dps=40
# scaling function:  gtil_{0,r}(y) = 2 y^3 sinc(1/y^2)^r,  y = y_* u,  y_* = (r/6)^{1/4}
# small-t:  sinc(t)^r ~ exp(-r t^2/6),  t=1/y^2  =>  exp(-1/u^4)
def F(u): return u**3*exp(-u**(-4))
def intF(m):
    return float(quad(lambda u: abs(diff(F,u,m)), [mpf('1e-6'),mpf('0.3'),mpf('0.8'),1,mpf(2),mpf(6),mpf(40)]))
def norm0(r,m):
    def g(y):
        t=1/(y*y); return 2*y**3*(sin(t)/t)**r
    ytop=max(mpf(30),12*mpf(r)**mpf('0.25'))
    return float(quad(lambda y: abs(diff(g,y,m)),
        [mpf('1e-9'),mpf('0.05'),mpf('0.3'),mpf(1),mpf(3),mpf(8),ytop]))
print("Mechanism:  ||gtil_{0,r}^{(m)}||_1  ~  2 (r/6)^{(4-m)/4} * I_m,   I_m = int |F^{(m)}|")
print()
for m in (4,6,8):
    Im=intF(m)
    print("  m=%d   I_m = %.6g     predicted exponent of r: %+.3f"%(m,Im,(4-m)/4))
    print("     %-6s %-14s %-14s %-8s"%("r","measured","predicted","ratio"))
    for r in (8,16,32,64,128) if m==4 else ((12,24,48,96) if m==6 else (16,32,64)):
        meas=norm0(r,m); pred=2*(mpf(r)/6)**(mpf(4-m)/4)*Im
        print("     %-6d %-14.6g %-14.6g %-8.4f"%(r,meas,float(pred),meas/float(pred)))
    print()
