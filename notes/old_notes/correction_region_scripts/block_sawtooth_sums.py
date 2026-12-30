import numpy as np
N=10**12; m0c=10**6
rng=np.random.default_rng(1)
m=np.arange(1,2*10**6+1,dtype=np.int64)
# psi(N/m) = (N mod m)/m - 1/2, over m near sqrt N
psi=(N%m)/m-0.5
cs=np.concatenate([[0],np.cumsum(psi)])
print("L, rms block sum, rms/sqrt(L), max, hull-sliver~L^2/16/ (pts)")
for L in [10,30,100,300,1000,3000,10000,30000,100000]:
    st=rng.integers(m0c//2,m0c*3//2,size=4000)
    s=cs[st+L]-cs[st]
    print(L, round(np.sqrt((s**2).mean()),2), round(np.sqrt((s**2).mean())/np.sqrt(L),3), round(np.abs(s).max(),1))
