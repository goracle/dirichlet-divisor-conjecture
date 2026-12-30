import numpy as np, json, sys
import nn  # loads D, vocab; defines feats
mode=int(sys.argv[1]); sh=int(sys.argv[2]) if len(sys.argv)>2 else 1; D=nn.D; tag=f'm{mode}' if sh==1 else f'm{mode}s{sh}'
def shifted(F,y): return (F[:-(sh-1)],y[sh-1:]) if sh>1 else (F,y)
tr=[shifted(*nn.feats(d,mode)) for d in D if d["e"]<=19]
Xs=np.concatenate([f for f,_ in tr]); ys=np.concatenate([y for _,y in tr]).astype(np.uint32)
mu=Xs.mean(0); sd=Xs.std(0)+1e-6
Fp=((Xs.shape[1]+63)//64)*64
def pad(a):
    a=((a-mu)/sd).astype(np.float32); out=np.zeros((len(a),Fp),np.float32); out[:,:a.shape[1]]=a; return out
perm=np.random.default_rng(0).permutation(len(ys))
meta={"mode":mode,"Fp":Fp,"V":nn.V,"sets":{}}
def dump(name,X,y):
    X.tofile(f"data/{tag}_{name}_x.bin"); y.astype(np.uint32).tofile(f"data/{tag}_{name}_y.bin"); meta["sets"][name]=len(y)
dump("train",pad(Xs)[perm],ys[perm])
for e in (20,21):
    F,y=shifted(*nn.feats([d for d in D if d["e"]==e and d["r"]==0][0],mode)); dump(f"e{e}",pad(F),y.astype(np.uint32))
for e in (16,19):  # held-out-N style check set from a second sample is in training; also export file r=1 of e=19 and 16 is in train -> skip
    pass
json.dump(meta,open(f"data/{tag}_meta.json","w")); print(meta)
