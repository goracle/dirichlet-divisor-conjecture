from fractions import Fraction as F
from math import isqrt, floor
# EXACT check of the inner-sum identity:
#   sum_{Y < b <= T} (T - b) = (T-Y)^2/2 - (T-Y)/2 + theta(1-theta)/2,  theta = {T}
print("inner-sum identity check (exact rationals):")
bad=0
for Yv in (3,7,20):
    for num,den in ((123,7),(400,13),(99,4),(1000,3),(57,1)):
        T=F(num,den)
        if T<=Yv: continue
        lhs=sum(T-b for b in range(Yv+1, floor(T)+1))
        th=T-floor(T)
        rhs=(T-Yv)**2/2 - (T-Yv)/2 + th*(1-th)/2
        if lhs!=rhs: bad+=1; print("   MISMATCH Y=%s T=%s lhs=%s rhs=%s"%(Yv,T,lhs,rhs))
print("   mismatches:",bad)
print()
print("so  Mid = sum_{Y<a<N/Y} a * [ (T_a-Y)^2/2 - (T_a-Y)/2 + 1/12 - (1/(2pi^2)) sum_h cos(2 pi h N/a)/h^2 ]")
print("   first three terms: explicit smooth functions of a -> Euler-Maclaurin, polylog cost")
print("   only nontrivial piece: E = -(1/(2pi^2)) sum_{h>=1} h^-2 sum_{Y<a<N/Y} a cos(2 pi h N/a)")
print()
print("Fourier coefficients decay like 1/h^2 (Bernoulli B_2), not 1/h: the ramp IS the smoothing.")
print("  check B_2({t}) = (1/pi^2) sum_{h>=1} cos(2 pi h t)/h^2  at t=0: 1/6 vs",end=" ")
import math
print("%.10f"%( (1/math.pi**2)*sum(1.0/h**2 for h in range(1,200000)) ))
