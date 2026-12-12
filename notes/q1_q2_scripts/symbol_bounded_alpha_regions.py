from mpmath import mp, mpf, sqrt, sin, diff, factorial
mp.dps=40
def z(v): return ((v+sqrt(v*v+4))/2)**2
def zzp(v): return z(v)*(2*z(v)/sqrt(v*v+4))
def S(v,al):
    t=al/z(v); return sin(t)/t
print("REGION A  (v >= 1):  |S^(s)(v)| * v^{4+s} / alpha^2   -> (s+3)!/36 ?")
print("  %-3s %-9s %-11s %-11s %-11s %-11s  %-10s"%("s","alpha","v=1","v=3","v=10","v=100","(s+3)!/36"))
for s in (1,2,4,6):
    for al in ('1','0.3','0.01'):
        a=mpf(al); row=[]
        for v in (1,3,10,100):
            vv=mpf(v)
            row.append(float(abs(diff(lambda t: S(t,a),vv,s))*vv**(4+s)/a**2))
        print("  %-3d %-9s %-11.5g %-11.5g %-11.5g %-11.5g  %-10.5g"%(s,al,*row,float(factorial(s+3)/36)))
    print()
print("REGION A:  |(zz')^(i)(v)| / v^{3-i}  bounded? (-> 2,6,12,12,0)")
print("  %-3s %-11s %-11s %-11s"%("i","v=1","v=10","v=100"))
for i in (0,1,2,3,4):
    print("  %-3d %-11.5g %-11.5g %-11.5g"%(i,
      *[float(abs(diff(zzp,mpf(v),i))/mpf(v)**(3-i)) for v in (1,10,100)]))
print()
print("REGION B/C  (v <= -1):  |(zz')^(i)(v)| * |v|^{5+i}  bounded?")
print("  %-3s %-11s %-11s %-11s"%("i","v=-1","v=-10","v=-100"))
for i in (0,1,2,4,6):
    print("  %-3d %-11.5g %-11.5g %-11.5g"%(i,
      *[float(abs(diff(zzp,mpf(v),i))*abs(mpf(v))**(5+i)) for v in (-1,-10,-100)]))
print()
print("REGION B  (v <= -1, z >= alpha):  |S^(s)(v)| / (alpha^2 |v|^{4-s})  bounded?")
print("  %-3s %-9s %-11s %-11s %-11s"%("s","alpha","v=-1","v=-10","v=-100"))
for s in (1,2,4):
    for al in ('1','0.01','1e-4'):
        a=mpf(al); row=[]
        for v in (-1,-10,-100):
            vv=mpf(v)
            if z(vv)<a: row.append(float('nan')); continue
            row.append(float(abs(diff(lambda t: S(t,a),vv,s))/(a**2*abs(vv)**(4-s))))
        print("  %-3d %-9s %-11.5g %-11.5g %-11.5g"%(s,al,*row))
    print()
