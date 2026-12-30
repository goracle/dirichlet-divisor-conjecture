import sys, time, numpy as np, jax, jax.numpy as jnp, optax
from prep import feats, K
from sklearn.ensemble import HistGradientBoostingRegressor
look=int(sys.argv[1]); H=int(sys.argv[2]); L=int(sys.argv[3]); EP=int(sys.argv[4])
def get(e):
    F,y,dx,dy=feats(e,look); return F,y-np.log(10.0**e)/6,dx,dy
D={e:get(e) for e in (12,14,16,18)}
def split(e,f=0.8):
    F,y,dx,dy=D[e]; m=int(len(y)*f); return (F[:m],y[:m]),(F[m:],y[m:])
tr14,va14=split(16); tr16,va16=split(18)
Xtr=np.concatenate([tr14[0],tr16[0]]); ytr=np.concatenate([tr14[1],tr16[1]])
mu,sd=Xtr.mean(0),Xtr.std(0)+1e-6; nrm=lambda a:(a-mu)/sd
tests={"val(N=1e18 held-out x)":va16,"val(N=1e16 held-out x)":va14,"EXTRAPOLATE N=1e14":(D[14][0],D[14][1]),"EXTRAPOLATE N=1e12":(D[12][0],D[12][1])}
print("variant look=",look,"train",Xtr.shape,"hidden",H,"layers",L,flush=True)
def rep(name,pred,y):
    e=pred-y; v=np.var(y)
    print(f"  {name:28s} rms log err {np.sqrt(np.mean(e**2)):.3f} (const-baseline {np.std(y):.3f})  R2 {1-np.mean(e**2)/v:.3f}  within10% {np.mean(np.abs(e)<0.1):.3f}  within1% {np.mean(np.abs(e)<0.01):.4f}",flush=True)
# GBM baseline
g=HistGradientBoostingRegressor(max_iter=400,learning_rate=0.1).fit(Xtr,ytr)
print("GBM baseline",flush=True)
for k,(F,y) in tests.items(): rep(k,g.predict(F),y)
# MLP
key=jax.random.PRNGKey(0); din=Xtr.shape[1]
def init(key):
    ks=jax.random.split(key,L+2); p={"in":(jax.random.normal(ks[0],(din,H))*np.sqrt(2/din),jnp.zeros(H))}
    for i in range(L): p[f"h{i}"]=(jax.random.normal(ks[i+1],(H,H))*np.sqrt(1/H)*0.5,jnp.zeros(H))
    p["out"]=(jax.random.normal(ks[-1],(H,1))*np.sqrt(1/H),jnp.zeros(1)); return p
def fwd(p,x):
    h=jax.nn.gelu(x@p["in"][0]+p["in"][1])
    for i in range(L): h=h+jax.nn.gelu(h@p[f"h{i}"][0]+p[f"h{i}"][1])
    return (h@p["out"][0]+p["out"][1])[:,0]
params=init(key); nparam=sum(a.size+b.size for a,b in params.values()); print("MLP params",nparam,flush=True)
bs=2048; steps=EP*(len(ytr)//bs)
opt=optax.chain(optax.clip_by_global_norm(1.0),optax.adamw(optax.cosine_decay_schedule(1e-3,steps),weight_decay=1e-4)); st=opt.init(params)
loss=lambda p,x,y:jnp.mean((fwd(p,x)-y)**2)
@jax.jit
def step(p,s,x,y):
    l,gr=jax.value_and_grad(loss)(p,x,y); u,s=opt.update(gr,s,p); return optax.apply_updates(p,u),s,l
Xn=nrm(Xtr).astype(np.float32); t0=time.time(); rng=np.random.default_rng(0)
pred=jax.jit(fwd)
for ep in range(EP):
    perm=rng.permutation(len(ytr)); ls=[]
    for i in range(len(ytr)//bs):
        b=perm[i*bs:(i+1)*bs]; params,st,l=step(params,st,Xn[b],ytr[b]); ls.append(float(l))
    vF,vy=va16; vp=np.array(pred(params,nrm(vF).astype(np.float32)))
    print(f"ep{ep} train mse {np.mean(ls):.4f} val16 rms {np.sqrt(np.mean((vp-vy)**2)):.3f} time {time.time()-t0:.0f}s",flush=True)
print("MLP final",flush=True)
for k,(F,y) in tests.items():
    p=np.concatenate([np.array(pred(params,nrm(F[i:i+200000]).astype(np.float32))) for i in range(0,len(F),200000)]); rep(k,p,y)
