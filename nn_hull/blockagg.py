# Block aggregate: S = sum_{j<g} psi(N/(v0+j)), psi(t)=frac(t)-1/2 (the sawtooth sum the column-grouping method evaluates).
# Features = local Taylor data of F(v)=N/v at v0.  N < 9.2e18 so (N mod v) is exact in int64.
import numpy as np, sys, json
g=int(sys.argv[1]); CF=int(sys.argv[3]) if len(sys.argv)>3 else 0; B=int(sys.argv[2]) if len(sys.argv)>2 else 1_200_000
rng=np.random.default_rng(g)
def make(n,Nlo,Nhi,seed):
    r=np.random.default_rng(seed)
    N=(10**r.uniform(np.log10(Nlo),np.log10(Nhi),n)).astype(np.int64)
    sq=np.sqrt(N.astype(np.float64)); v0=(sq*r.uniform(0.5,1.0,n)).astype(np.int64)
    S=np.zeros(n); 
    for j in range(g):
        v=v0+j; S+=(N%v).astype(np.float64)/v-0.5
    Nf=N.astype(np.float64); v0f=v0.astype(np.float64)
    alpha=(N%v0).astype(np.float64)/v0f; s=Nf/v0f**2; beta=Nf/v0f**3
    sf=s-np.floor(s)
    two=2*np.pi
    F=np.stack([alpha,sf,np.sin(two*alpha),np.cos(two*alpha),np.sin(two*sf),np.cos(two*sf),
                np.log(beta*g*g+1e-30),np.log(v0f/sq),np.log(s),np.log10(Nf)-18],1)
    if CF:
        x=sf.copy(); qm,q=np.zeros(n),np.ones(n); dl=np.ones(n); cols=[]
        for k in range(10):
            x=np.where(x<1e-15,1e-15,x); inv=1.0/x; a=np.floor(inv); x=inv-a
            qn=a*q+qm; qm,q=q,qn; dl=dl*np.where(k==0,sf,0)+0  # placeholder replaced below
            cols.append((a,q))
        # recompute deltas as |q s - p| exactly via product of remainders
        x=sf.copy(); dl=np.ones(n); qm,q=np.zeros(n),np.ones(n); cols=[]
        dl=sf.copy()  # delta_0 = |s - a0| with a0=0 -> frac(s)
        x0=sf.copy()
        for k in range(10):
            x0=np.where(x0<1e-15,1e-15,x0); inv=1.0/x0; a=np.floor(inv); xr=inv-a
            qn=a*q+qm; qm,q=q,qn
            dl=dl if k==0 else dl*x0
            cols+= [np.log(a), np.log(q/g), np.log(dl*g+1e-30), np.sin(2*np.pi*((q*alpha)%1.0)), np.cos(2*np.pi*((q*alpha)%1.0))]
            x0=xr
        F=np.concatenate([F,np.stack(cols,1)],1)
    return F.astype(np.float32),S/np.sqrt(g)
Ftr,Str=make(B,1e16,4e18,1); Fe20,Se20=make(400000,5e18,9e18,2); Fe21,Se21=make(400000,1e16,4e18,3)
bins=np.quantile(Str,np.linspace(0,1,257)[1:-1]); V=256
lab=lambda S: np.searchsorted(bins,S).astype(np.uint32)
mu=Ftr.mean(0); sd=Ftr.std(0)+1e-6
def pad(F): o=np.zeros((len(F),64),np.float32); o[:,:F.shape[1]]=(F-mu)/sd; return o
tag=f"agg{g}" if not CF else f"aggcf{g}"
for name,F,S in (("train",Ftr,Str),("e20",Fe20,Se20),("e21",Fe21,Se21)):
    n=len(F)//4096*4096; pad(F[:n]).tofile(f"data/{tag}_{name}_x.bin"); lab(S[:n]).tofile(f"data/{tag}_{name}_y.bin")
json.dump({"mode":99,"Fp":64,"V":V,"sets":{}},open(f"data/{tag}_meta.json","w"))
print(tag,"std of S/sqrt(g):",Str.std())
