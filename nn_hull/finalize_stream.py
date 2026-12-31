# streaming finalize: memory-bounded (mmap shards, chunked stats, interleaved output). args: g
import numpy as np, sys, json, glob, os
g=int(sys.argv[1]); FP=128; V=64; nf=120
tags=sorted(p.split("/")[-1][:-10] for p in glob.glob(f"data/f3raw{g}_*_meta.json"))
mm=lambda t,k: np.memmap(f"data/{t}_train_{k}.bin",np.float32,"r").reshape(-1,FP if k=="x" else V)
X=[mm(t,"x") for t in tags]; T=[mm(t,"t") for t in tags]; sz=[len(x) for x in X]; tot=sum(sz)
s1=np.zeros(nf); s2=np.zeros(nf)
for x in X:
    for i in range(0,len(x),100000):
        c=np.asarray(x[i:i+100000,:nf],np.float64); s1+=c.sum(0); s2+=(c*c).sum(0)
mu=(s1/tot).astype(np.float32); sd=(np.sqrt(np.maximum(s2/tot-(s1/tot)**2,0))+1e-6).astype(np.float32)
np.save(f"data/four3X{g}_musd.npy",np.stack([mu,sd]))
out=f"four3X{g}"; rng=np.random.default_rng(0); perms=[rng.permutation(k) for k in sz]; n=tot//4096*4096; per=min(sz); K=10000
written=0
with open(f"data/{out}_train_x.bin","wb") as fx, open(f"data/{out}_train_t.bin","wb") as ft:
    for c in range(0,per,K):
        xs=[];ts=[]
        for x,t,p in zip(X,T,perms):
            idx=np.sort(p[c:c+K]); xs.append(np.asarray(x[idx])); ts.append(np.asarray(t[idx]))
        xc=np.concatenate(xs); tc=np.concatenate(ts); sel=rng.permutation(len(xc)); xc=xc[sel]; tc=tc[sel]
        xc[:,:nf]=(xc[:,:nf]-mu)/sd; xc.tofile(fx); tc.tofile(ft); written+=len(xc)
# remainder rows beyond per (uneven shards) are dropped; round down to batch multiple
n=written//4096*4096
os.truncate(f"data/{out}_train_x.bin",n*FP*4); os.truncate(f"data/{out}_train_t.bin",n*V*4)
np.zeros(n,np.uint32).tofile(f"data/{out}_train_y.bin")
ld=lambda t,nm,k: np.fromfile(f"data/{t}_{nm}_{k}.bin",np.float32)
for name in ("e20","e21"):
    Xe=np.concatenate([ld(t,name,"x").reshape(-1,FP) for t in tags]); Te=np.concatenate([ld(t,name,"t").reshape(-1,V) for t in tags])
    Xe[:,:nf]=(Xe[:,:nf]-mu)/sd; m=len(Xe)//4096*4096
    Xe[:m].tofile(f"data/{out}_{name}_x.bin"); Te[:m].tofile(f"data/{out}_{name}_t.bin"); np.zeros(m,np.uint32).tofile(f"data/{out}_{name}_y.bin")
json.dump({"mode":97,"Fp":FP,"V":V,"sets":{}},open(f"data/{out}_meta.json","w")); print(out,n,"train rows")
