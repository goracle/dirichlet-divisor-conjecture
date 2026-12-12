from mpmath import mp, mpf, sqrt, sin, diff
mp.dps=40
# S(y) = sinc(1/Z_eps(y));  claim |S^{(s)}(y)| <= C_s y^{-4-s} for y>=1, uniformly in eps in (0,1]
def S(y,eps):
    Z=((y+sqrt(y*y+4*eps))/2)**2
    t=1/Z
    return sin(t)/t
print("sup over eps in (0,1] of |S^(s)(y)| * y^(4+s)   (want: bounded in y and eps)")
print("  %-3s %-9s %-11s %-11s %-11s %-11s %-11s"%("s","eps\\y","1","2","5","20","100"))
for s in (1,2,3,4,6,8):
    for eps in ('1','0.1','1e-3','1e-8'):
        e=mpf(eps); row=[]
        for y in (1,2,5,20,100):
            yy=mpf(y)
            v=diff(lambda t: S(t,e), yy, s)
            row.append(float(abs(v)*yy**(4+s)))
        print("  %-3d %-9s %-11.5g %-11.5g %-11.5g %-11.5g %-11.5g"%(s,eps,*row))
    print()
