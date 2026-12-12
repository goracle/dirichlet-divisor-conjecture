from mpmath import mp, mpf, sqrt, sin, diff, quad
mp.dps=40
def norm1(eps,r,m):
    eps=mpf(eps)
    def Z(y): return ((y+sqrt(y*y+4*eps))/2)**2
    def g(y):
        t=1/Z(y); return 2*Z(y)**2/sqrt(y*y+4*eps)*(sin(t)/t)**r
    ytop=max(mpf(40),14*mpf(r)**mpf('0.25'))
    return float(quad(lambda y: abs(diff(g,y,m)),
        [mpf('1e-9'),mpf('0.05'),mpf('0.3'),mpf(1),mpf(3),mpf(8),mpf(18),ytop]))
print("Is the eps=0 law universal in eps?  m=4, predicted limit 2*(r/6)^0*I_4 = 231.84")
print("  %-6s %-13s %-13s %-13s %-13s"%("r","eps=1","eps=0.3","eps=0.05","eps=0"))
for r in (16,32,64,128,256):
    print("  %-6d %-13.6g %-13.6g %-13.6g %-13.6g"%(r,
        norm1('1',r,4),norm1('0.3',r,4),norm1('0.05',r,4),norm1('1e-12',r,4)))
