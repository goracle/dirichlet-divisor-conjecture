from fractions import Fraction as F
import math
def err(N,v0,d,g):
    full=F(N,v0+g); tr=sum(F((-1)**k*N*g**k, v0**(k+1)) for k in range(d+1)); return abs(float(full-tr))
def gmax(N,v0,d,tol=0.1):
    lo,hi=1,v0
    while lo<hi:
        mid=(lo+hi+1)//2
        if err(N,v0,d,mid)<tol: lo=mid
        else: hi=mid-1
    return lo
Ns=[10**k for k in range(12,31,3)]
for d in (2,3,4,5):
    rows=[(N,gmax(N,math.isqrt(N),d)) for N in Ns]
    slopes=[math.log(rows[i+1][1]/rows[i][1])/math.log(rows[i+1][0]/rows[i][0]) for i in range(len(rows)-1)]
    print(f"d={d} predicted exponent {d/(2*(d+1)):.4f}  measured local exponents {[round(s,4) for s in slopes]}  g at N=1e30: {rows[-1][1]:.3g}")
