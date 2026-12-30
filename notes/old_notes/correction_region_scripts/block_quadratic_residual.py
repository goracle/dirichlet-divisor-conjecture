import numpy as np
N=10**12; rng=np.random.default_rng(2)
print("L  rms|S|  rms|S-S_quad|  ratio  frac(blocks with err<0.1|S| )")
for L in [100,1000,3000,10000,20000,30000,100000,300000]:
    ex=[];er=[];ok=0;T=300
    for _ in range(T):
        c=int(rng.integers(5*10**5,15*10**5)); t=np.arange(-L//2,L//2+1,dtype=np.int64); m=c+t
        ph=((N%m)/m)               # exact frac(N/m)
        S=np.exp(2j*np.pi*ph).sum()
        tf=t.astype(float)
        # Taylor of N/m about c: N/c - N t/c^2 + N t^2/c^3 ; frac(N/c) exact
        q=(N%c)/c - (N*tf/c**2) + N*tf**2/c**3
        Sq=np.exp(2j*np.pi*q).sum()
        ex.append(abs(S)**2); er.append(abs(S-Sq)**2); ok+= abs(S-Sq)<0.1*abs(S)
    print(L, round(np.sqrt(np.mean(ex)),1), round(np.sqrt(np.mean(er)),1), round(np.sqrt(np.mean(er)/np.mean(ex)),2), ok/T)
