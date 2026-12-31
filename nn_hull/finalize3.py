# concatenate raw shards f3raw{g}_{seed}, normalise with train stats, write four{g}x
import numpy as np, sys, json, glob
g=int(sys.argv[1]); shards=sorted(glob.glob(f"data/f3raw{g}_*_meta.json")); FP=128; V=64
tags=[p.split("/")[-1][:-10] for p in shards]
ld=lambda t,n,k,dt: np.fromfile(f"data/{t}_{n}_{k}.bin",dt)
import os
sz=[os.path.getsize(f"data/{t}_train_x.bin")//(4*FP) for t in tags]; tot=sum(sz)
X=np.empty((tot,FP),np.float32); T=np.empty((tot,V),np.float32); o=0
for t,k in zip(tags,sz):
    X[o:o+k]=np.fromfile(f"data/{t}_train_x.bin",np.float32).reshape(-1,FP); T[o:o+k]=np.fromfile(f"data/{t}_train_t.bin",np.float32).reshape(-1,V); o+=k
nf=120; s1=np.zeros(nf); s2=np.zeros(nf)
for i in range(0,tot,200000):
    c=X[i:i+200000,:nf].astype(np.float64); s1+=c.sum(0); s2+=(c*c).sum(0)
mu=(s1/tot).astype(np.float32); sd=(np.sqrt(np.maximum(s2/tot-(s1/tot)**2,0))+1e-6).astype(np.float32)
def norm(a):
    for i in range(0,len(a),200000): a[i:i+200000,:nf]=(a[i:i+200000,:nf]-mu)/sd
    return a
out=f"four3X{g}"; perm=np.random.default_rng(0).permutation(len(X)); n=len(X)//4096*4096
norm(X)
with open(f"data/{out}_train_x.bin","wb") as fx, open(f"data/{out}_train_t.bin","wb") as ft:
    for i in range(0,n,200000):
        idx=perm[i:min(i+200000,n)]; X[idx].tofile(fx); T[idx].tofile(ft)
np.zeros(n,np.uint32).tofile(f"data/{out}_train_y.bin")
for name in ("e20","e21"):
    Xe=np.concatenate([ld(t,name,"x",np.float32).reshape(-1,FP) for t in tags]); Te=np.concatenate([ld(t,name,"t",np.float32).reshape(-1,V) for t in tags])
    m=len(Xe)//4096*4096; norm(Xe)[:m].tofile(f"data/{out}_{name}_x.bin"); Te[:m].tofile(f"data/{out}_{name}_t.bin"); np.zeros(m,np.uint32).tofile(f"data/{out}_{name}_y.bin")
json.dump({"mode":97,"Fp":FP,"V":V,"sets":{}},open(f"data/{out}_meta.json","w")); print(out,len(X),"train rows")
