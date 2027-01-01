import numpy as np, time
from cubic2 import block2 as block
from cubic import brute
N=3*10**18
res=[]
for base,g in ((1500000000,2000000),(1500000000,200000),(300000000,200000),(120000000,100000)):
    found=0; v0=base
    while found<3:
        v0+=1; vc=v0+g//2; p1=(N%(vc*vc))/(vc*vc); q=min(p1,1-p1)
        if q<1e-4 or (found>=2 and q<3e-3) :
            t=time.time(); B=brute(N,v0,g); P,nn,nev=block(N,v0,g); dt=time.time()-t
            print(f"v0={v0} g={g} q={q:.1e} |S|/sqrt(g)={abs(B)/np.sqrt(g):.3f} err/sqrt(g)={abs(P-B)/np.sqrt(g):.2e} near={nn} nodes={nev} t={dt:.2f}",flush=True); found+=1
        if v0>base+5*10**7: break
