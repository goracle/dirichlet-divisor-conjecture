import numpy as np, torch, torch.nn as nn, sys, time, collections, math
torch.set_num_threads(20); torch.manual_seed(0)
D=np.load("data/proc.npy",allow_pickle=True)
K=12; V=512; C=48
allc=collections.Counter()
for d in D:
    if d["e"]<=19: allc.update(zip(d["A"].tolist(),d["B"].tolist()))
vocab=[k for k,_ in allc.most_common(V-1)]; vid={k:i for i,k in enumerate(vocab)}
cand=np.array(vocab[:C],dtype=np.int64)
slog=lambda z: np.sign(z)*np.log1p(np.abs(z))
def feats(d,mode):
    n=len(d["A"]); N=float(d["N"]); X=d["X"].astype(np.float64); P=d["P"]
    A,B,G=d["A"],d["B"],d["G"]
    y=np.array([vid.get((a,b),V-1) for a,b in zip(A.tolist(),B.tolist())])
    idx=np.arange(K,n)
    cols=[]
    for j in range(K):
        k=idx-1-j   # code of edge k+1 is known when predicting k+1? row k target is edge k+1 -> history rows k-1,... targets
        cols+=[slog(A[k]),np.log(B[k]),np.log(G[k])]
    kap=2*N/X**3; sc=kap**(-1/3)
    dxk=d["dx"].astype(np.float64)
    feats_list=[np.stack(cols,1)]
    if mode>=1:
        R=d["R"].astype(np.float64); dd=(X-R)/X
        feats_list.append(np.stack([dd,np.log(dxk/sc),np.log(d["dx"]*0+X/np.sqrt(N)),np.log(sc)],1)[idx])
    if mode>=2:
        xP=d["X"];yP=d["Y"];R=d["R"]
        base=(xP-R)
        h=[]
        for (a,b) in cand:
            ex=a*P[:,0]+b*P[:,2]; ey=a*P[:,1]+b*P[:,3]
            m=base+yP*ex+xP*ey+ex*ey   # y_Q x_Q - N
            xQ=(xP+ex).astype(np.float64)
            hq=m/xQ/(kap*np.maximum(ex,1)**2*0.5+1e-30)   # height above curve in curvature units of edge length
            hq=np.where(ex<=0,-50.0,hq)
            h.append(slog(hq))
        feats_list.append(np.stack(h,1)[idx])
    F=np.concatenate([f if f.shape[0]==len(idx) else f[idx] for f in feats_list],1).astype(np.float32)
    return F,y[idx]
def run(mode,ep=6,H=1024,L=4):
    tr=[feats(d,mode) for d in D if d["e"]<=19]; 
    Xs=np.concatenate([f for f,_ in tr]); ys=np.concatenate([y for _,y in tr])
    m=len(ys); hold=np.zeros(m,bool); hold[(np.arange(m)%10)==0]=True   # interleaved hold-out is leaky; also use extrap
    mu=Xs.mean(0); sd=Xs.std(0)+1e-6
    nr=lambda a: torch.tensor((a-mu)/sd)
    te={f"e{e}":feats([d for d in D if d["e"]==e and d["r"]==0][0],mode) for e in (20,21)}
    # block holdout: last 10% of each file
    net=nn.Sequential(nn.Linear(Xs.shape[1],H),nn.GELU(),*[m_ for _ in range(L) for m_ in (nn.Linear(H,H),nn.GELU())],nn.Linear(H,V))
    opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4)
    Xt=nr(Xs); yt=torch.tensor(ys); n=len(yt); bs=4096; steps=ep*(n//bs); sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=steps)
    t0=time.time()
    for e in range(ep):
        perm=torch.randperm(n)
        for i in range(n//bs):
            b=perm[i*bs:(i+1)*bs]; loss=nn.functional.cross_entropy(net(Xt[b]),yt[b]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out={}
    with torch.no_grad():
        for k,(F,y) in te.items():
            lg=net(nr(F)); ce=nn.functional.cross_entropy(lg,torch.tensor(y)).item()/math.log(2)
            out[k]=(round(ce,3),round((lg.argmax(1).numpy()==y).mean(),4))
    print(f"mode {mode} feats {Xs.shape[1]} train_ce {loss.item()/math.log(2):.2f} bits; test (bits/corner, top1 acc): {out}; {time.time()-t0:.0f}s",flush=True)
    return out
if __name__=="__main__":
    for mode in map(int,sys.argv[1:]): run(mode)
