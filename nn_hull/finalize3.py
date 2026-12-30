# concatenate raw shards f3raw{g}_{seed}, normalise with train stats, write four{g}x
import numpy as np, sys, json, glob
g=int(sys.argv[1]); shards=sorted(glob.glob(f"data/f3raw{g}_*_meta.json")); FP=128; V=64
tags=[p.split("/")[-1][:-10] for p in shards]
ld=lambda t,n,k,dt: np.fromfile(f"data/{t}_{n}_{k}.bin",dt)
X=np.concatenate([ld(t,"train","x",np.float32).reshape(-1,FP) for t in tags]); T=np.concatenate([ld(t,"train","t",np.float32).reshape(-1,V) for t in tags])
nf=120; mu=X[:,:nf].mean(0,dtype=np.float64).astype(np.float32); sd=(X[:,:nf].std(0,dtype=np.float64)+1e-6).astype(np.float32)
def norm(a): a[:,:nf]=(a[:,:nf]-mu)/sd; return a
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
