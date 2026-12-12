import math
from fractions import Fraction as F
# blocks in b:  b = B + K t,  a*B ~ X,  B ~ sqrt(X);  phase phi(t) = 2 sqrt(N a (B+Kt))
# gamma_j = 2 sqrt(NaB) * binom(1/2,j) * (K/B)^j
from math import comb, sqrt, floor
def binom_half(j):
    # coefficient of u^j in (1+u)^{1/2}
    c=F(1)
    for i in range(j):
        c*= (F(1,2)-i)
    from math import factorial
    return c/factorial(j)
print("coefficient of u^j in (1+u)^(1/2):", [str(binom_half(j)) for j in range(6)])
print()
for e in (30,60):
    N=10.0**e
    X=N**(5/14.); K=max(2,round(N**(1/28.)))
    A=lambda j: sqrt(N)*K**j*X**(-(j-1)/2.)
    print("N=1e%d: X=M=N^(5/14)=%.4g  K=N^(1/28)=%d"%(e,X,K))
    print("   A_j = sqrt(N) K^j X^{-(j-1)/2}:", " ".join("A%d=%.4g"%(j,A(j)) for j in range(1,7)))
    print("   K^j:                           ", " ".join("K%d=%.4g"%(j,K**j) for j in range(1,7)))
    # sample admissible blocks: aB in [X,2X], B in [sqrt(X), sqrt(2X)]
    g4=[]; g5=[]
    nb=0
    Bs=int(sqrt(X))
    for i in range(400):
        B=Bs*(1+0.4142*i/399.)                  # B over [sqrt X, sqrt 2X]
        for j in range(400):
            r=X*(1+1.0*j/399.)                  # aB over [X,2X]
            a=r/B
            if a<1: continue
            pre=2*sqrt(N*a*B)
            g4.append(pre*float(binom_half(4))*(K/B)**4)
            g5.append(pre*float(binom_half(5))*(K/B)**5)
            nb+=1
    r4=(min(g4),max(g4)); r5=(min(g5),max(g5))
    d4=len(set(int(floor(v)) for v in g4)); d5=len(set(int(floor(v)) for v in g5))
    print("   sampled %d blocks"%nb)
    print("   gamma_4 range [%.4g, %.4g]  width %.4g   distinct floor() = %d   (A_4=%.4g, K^4=%.4g)"
          %(r4[0],r4[1],r4[1]-r4[0],d4,A(4),K**4))
    print("   gamma_5 range [%.4g, %.4g]  width %.4g   distinct floor() = %d   (A_5=%.4g)"
          %(r5[0],r5[1],r5[1]-r5[0],d5,A(5)))
    print("   => 4th coord count ~ A_4 (not K^4): %s ;  5th coord count = 1 (not A_5<1): %s"
          %(d4<=K**4, d5==1))
    print("   table K^6 * (4th count) * (5th count) = %.4g ; block count X/K = %.4g ; N^(9/28)=%.4g"
          %(K**6*d4*d5, X/K, N**(9/28.)))
    print()
