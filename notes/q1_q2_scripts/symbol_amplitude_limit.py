from mpmath import mp, mpf, sqrt, sin, diff, quad
mp.dps=40
def zzp(v): return ((v+sqrt(v*v+4))/2)**2*(2*((v+sqrt(v*v+4))/2)**2/sqrt(v*v+4))
def g(v,al,r):
    zz=((v+sqrt(v*v+4))/2)**2; t=al/zz
    return zz*(2*zz/sqrt(v*v+4))*(sin(t)/t)**r
pts=[-mpf(60),-mpf(8),-mpf(2),mpf(0),mpf(2),mpf(8),mpf(60)]
print("I'_m = int_R |(zz')^(m)| dv   (the alpha->0 limit of the symbol norm)")
for m in (4,5,6,8):
    print("   m=%d   I'_m = %.6g"%(m,float(quad(lambda v: abs(diff(zzp,v,m)), pts))))
print()
print("at small alpha the norm is r-INDEPENDENT (it is just the amplitude's):")
print("   %-5s %-8s %-14s %-14s %-14s"%("m","alpha","r=2m","r=4m","r=8m"))
for m in (4,6):
    for al in ('0.01','0.1'):
        a=mpf(al); row=[]
        for mult in (2,4,8):
            r=mult*m
            row.append(float(quad(lambda v: abs(diff(lambda t: g(t,a,r),v,m)), pts)))
        print("   %-5d %-8s %-14.6g %-14.6g %-14.6g"%(m,al,*row))
print()
print("so for alpha<=1 the bound is  ||g^(m)||_1 <= I'_m + C_m alpha^2 r^m <= C'_m r^m,")
print("and the first term alone is the whole story until alpha ~ r^{-m/2}.")
