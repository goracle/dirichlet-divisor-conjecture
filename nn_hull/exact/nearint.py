import numpy as np, time, sys
from sympy import divisors, factorint
N=10**16+12345; lo,hi=50_000_000,100_000_000; d=1e-4
t=time.time(); v=np.arange(lo,hi,dtype=np.int64); r=N%v
up=np.where(r<d*v)[0]; dn=np.where(v-r<d*v)[0]   # N/v just above / below an integer
scan=set(v[up].tolist())|set(v[dn].tolist()); print("scan of %d v: %d exceptional v (delta=%g, expected ~%.0f) in %.1fs"%(len(v),len(scan),d,2*d*(hi-lo),time.time()-t))
# find the same v by factoring integers N-r (r<d*v) and N+r
t=time.time(); found=set(); R=int(d*hi)+1
for rr in range(0,R+1):
    for M in ((N-rr,) if rr==0 else (N-rr,N+rr)):
        for dv in divisors(M):
            if lo<=dv<hi:
                rem=N%dv; 
                if rem<d*dv or dv-rem<d*dv: found.add(dv)
print("factoring %d integers near N: %d exceptional v found, equal to scan: %s, %.1fs"%(2*R,len(found),found==scan,time.time()-t))
