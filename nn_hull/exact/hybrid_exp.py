# Exponent model of Li's ledger at the near-diagonal shell X=N^x, a~B~sqrt(X), block length K=N^k, Taylor degree R.
# table exponent = sum_j min(j k, max(0, 1/2+(1-j)x/2 + j k)); blocks = x-k; smoothing cost h with x=1-2h; curvature (2R+2)k <= R x - 1.
import numpy as np
def best(R):
    b=(9,None)
    for h in np.arange(0.20,0.34,0.0005):
        x=1-2*h
        for k in np.arange(0.001,0.2,0.0005):
            if (2*R+2)*k > R*x-1+1e-12: continue
            t=max(sum(min(j*k,max(0.0,0.5+(1-j)*x/2+j*k)) for j in range(1,R+1)) if False else 0,0)
            tab=max(min(j*k,max(0.0,0.5+(1-j)*x/2+j*k)) for j in range(1,R+1)) # placeholder
            tab=sum(min(j*k,max(0.0,0.5+(1-j)*x/2+j*k)) for j in range(1,R+1))
            c=max(h,x-k,tab)
            if c<b[0]: b=(c,(h,x,k,tab))
    return b
for R in (3,4,5,6,7,8): print(R,best(R))
