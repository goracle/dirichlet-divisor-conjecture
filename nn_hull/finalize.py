# concatenate raw shards fraw{g}_{seed}, normalise with train stats, write four{g}x
import numpy as np, sys, json, glob
g=int(sys.argv[1]); shards=sorted(glob.glob(f"data/fraw{g}_*_meta.json")); FP=128; V=64
tags=[p.split("/")[-1][:-10] for p in shards]
ld=lambda t,n,k,dt: np.fromfile(f"data/{t}_{n}_{k}.bin",dt)
X=np.concatenate([ld(t,"train","x",np.float32).reshape(-1,FP) for t in tags]); T=np.concatenate([ld(t,"train","t",np.float32).reshape(-1,V) for t in tags])
nf=70; mu=X[:,:nf].mean(0); sd=X[:,:nf].std(0)+1e-6
def norm(a): a=a.copy(); a[:,:nf]=(a[:,:nf]-mu)/sd; return a
out=f"fourX{g}"; perm=np.random.default_rng(0).permutation(len(X)); n=len(X)//4096*4096
norm(X)[perm[:n]].tofile(f"data/{out}_train_x.bin"); T[perm[:n]].tofile(f"data/{out}_train_t.bin"); np.zeros(n,np.uint32).tofile(f"data/{out}_train_y.bin")
for name in ("e20","e21"):
    Xe=np.concatenate([ld(t,name,"x",np.float32).reshape(-1,FP) for t in tags]); Te=np.concatenate([ld(t,name,"t",np.float32).reshape(-1,V) for t in tags])
    m=len(Xe)//4096*4096; norm(Xe)[:m].tofile(f"data/{out}_{name}_x.bin"); Te[:m].tofile(f"data/{out}_{name}_t.bin"); np.zeros(m,np.uint32).tofile(f"data/{out}_{name}_y.bin")
json.dump({"mode":97,"Fp":FP,"V":V,"sets":{}},open(f"data/{out}_meta.json","w")); print(out,len(X),"train rows")
