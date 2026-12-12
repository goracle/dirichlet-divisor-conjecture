from mpmath import mp, mpf, exp, diff, quad, gamma
from fractions import Fraction as Fr
mp.dps=40
# F^(m)(u) = e^{-u^-4} * sum_j c[m][j] u^{3-m-4j}
def coeffs(M):
    c={0:{0:Fr(1)}}
    for m in range(M):
        nxt={}
        for j,v in c[m].items():
            a=3-m-4*j
            nxt[j]=nxt.get(j,Fr(0))+Fr(a)*v
            nxt[j+1]=nxt.get(j+1,Fr(0))+Fr(4)*v
        c[m+1]={j:v for j,v in nxt.items() if v!=0}
    return c
C=coeffs(9)
def F(u): return u**3*exp(-u**(-4))
def Fm_formula(u,m):
    return exp(-u**(-4))*sum(mpf(int(v.numerator))/int(v.denominator)*u**(3-m-4*j)
                             for j,v in C[m].items())
print("=== c_{m,0} (the pure-power term) ===")
for m in range(7): print("   m=%d  c_{m,0}=%s"%(m,C[m].get(0,0)))
print("   -> vanishes from m=4 on, which IS the m>=4 threshold")
print()
print("=== formula vs mp.diff ===")
for m in (4,6,8):
    for u in (mpf('0.7'),mpf(2)):
        a=Fm_formula(u,m); b=diff(F,u,m)
        print("   m=%d u=%-5s rel=%.2e"%(m,u,abs(a-b)/abs(b)))
print()
print("=== explicit bound  I_m <= (1/4) sum_{j>=1} |c_{m,j}| Gamma((m+4j-4)/4) ===")
print("   %-4s %-16s %-16s %-8s"%("m","I_m (measured)","bound B_m","B/I"))
for m in (4,5,6,7,8):
    Im=float(quad(lambda u: abs(diff(F,u,m)),
        [mpf('1e-6'),mpf('0.3'),mpf('0.8'),1,mpf(2),mpf(6),mpf(60)]))
    B=sum(abs(mpf(int(v.numerator))/int(v.denominator))*gamma(mpf(m+4*j-4)/4)
          for j,v in C[m].items() if j>=1)/4
    print("   %-4d %-16.7g %-16.7g %-8.3f"%(m,Im,float(B),float(B)/Im))
print()
print("=== exact signed integral: int F^(m) = F^(m-1)(inf) - F^(m-1)(0) = 0 for m>=5 ===")
for m in (5,6,8):
    s=float(quad(lambda u: diff(F,u,m),[mpf('1e-6'),mpf('0.3'),1,mpf(2),mpf(6),mpf(60)]))
    print("   m=%d  signed = %.3e   (so F^(m) changes sign; |.| integral is strictly larger)"%(m,s))
