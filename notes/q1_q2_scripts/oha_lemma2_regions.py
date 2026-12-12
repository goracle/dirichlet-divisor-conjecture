from mpmath import mp, mpf, sqrt, sin, diff, factorial
mp.dps=30
def Zf(y,eps): return ((y+sqrt(y*y+4*eps))/2)**2
def S(y,eps):
    t=1/Zf(y,eps); return sin(t)/t
print("=== constants:  |S^(s)| y^{4+s} -> (s+3)!/36 ? ===")
for s in (1,2,3,4,6,8):
    print("   s=%d  (s+3)!/36 = %-12s  measured limit = (see prior run)"%(s,factorial(s+3)/36))
print()
print("=== INNER region: sup |S| over y in (0,1], eps in (0,1] ===")
print("   Z is increasing in y and eps, so max Z on the region is at (y,eps)=(1,1):")
print("   Z(1,1) = ((1+sqrt5)/2)^2 = %.6f   -> t_min = 1/Z = %.6f"%(float(Zf(1,1)),float(1/Zf(1,1))))
print("   sinc(t_min) = %.6f"%float(sin(1/Zf(1,1))/(1/Zf(1,1))))
worst=mpf(0); arg=None
for i in range(0,41):
    y=mpf(i)/40+mpf('1e-9')
    for j in range(0,41):
        e=mpf(j)/40+mpf('1e-9')
        v=abs(S(y,e))
        if v>worst: worst,arg=v,(float(y),float(e))
print("   measured sup over a 41x41 grid: %.6f at (y,eps)=%s"%(float(worst),arg))
print("   => |S^r| <= %.4f^r on the inner region: exponentially small in r"%float(worst))
print()
print("=== OUTER region: |P_eps^(i)(y)| <= D_i y^{3-i} for y>=1, eps in (0,1] ? ===")
def P(y,eps): return 2*Zf(y,eps)**2/sqrt(y*y+4*eps)
print("   %-3s %-11s %-11s %-11s %-11s"%("i","y=1","y=3","y=10","y=100"))
for i in (0,1,2,3,4,6):
    row=[]
    for y in (1,3,10,100):
        yy=mpf(y)
        m=max(abs(diff(lambda t: P(t,mpf(j)/8+mpf('1e-9')), yy, i))/yy**(3-i)
              for j in range(1,9))
        row.append(float(m))
    print("   %-3d %-11.5g %-11.5g %-11.5g %-11.5g"%(i,*row))
