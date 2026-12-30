# Fourier-side block targets: T_h = g^{-1/2} sum_{j<g} e(h N/(v0+j)), h=1..H (Re,Im), plus S = g^{-1/2} sum psi(N/(v0+j)).
# Features: local Taylor data + continued-fraction structure of the slope + quadratic-term scales beta*q_k^2.
import numpy as np, sys, json
g=int(sys.argv[1]); B=int(sys.argv[2]); H=4; K=2*H+1; SEED=int(sys.argv[3]) if len(sys.argv)>3 else 0; RAW=len(sys.argv)>3
def make(n,Nlo,Nhi,seed):
    r=np.random.default_rng(seed)
    N=(10**r.uniform(np.log10(Nlo),np.log10(Nhi),n)).astype(np.int64)
    sq=np.sqrt(N.astype(np.float64)); v0=(sq*r.uniform(0.5,1.0,n)).astype(np.int64)
    S=np.zeros(n); T=np.zeros((n,H),np.complex128)
    for j in range(g):
        v=v0+j; rem=N%v; S+=rem.astype(np.float64)/v-0.5
        for h in range(1,H+1): T[:,h-1]+=np.exp(2j*np.pi*(((h*rem)%v).astype(np.float64)/v))
    Nf=N.astype(np.float64); v0f=v0.astype(np.float64)
    alpha=(N%v0).astype(np.float64)/v0f; s=Nf/v0f**2; beta=Nf/v0f**3; sf=s-np.floor(s); two=2*np.pi
    F=[alpha,sf,np.sin(two*alpha),np.cos(two*alpha),np.sin(two*sf),np.cos(two*sf),np.log(beta*g*g+1e-30),np.log(v0f/sq),np.log(s),np.log10(Nf)-18]
    x0=sf.copy(); qm,q=np.zeros(n),np.ones(n); dl=np.ones(n)
    for k in range(10):
        x0=np.where(x0<1e-15,1e-15,x0); inv=1.0/x0; a=np.floor(inv); xr=inv-a
        qn=a*q+qm; qm,q=q,qn; dl=dl if k==0 else dl*x0
        F+=[np.log(a),np.log(q/g),np.log(dl*g+1e-30),np.sin(two*((q*alpha)%1.0)),np.cos(two*((q*alpha)%1.0)),np.log(beta*q*q+1e-30)]
        x0=xr
    # Euclid / reciprocity recursion on the linear part: (alpha, sigma, g) -> (frac(-alpha/sigma), frac(1/sigma), floor(sigma(g-1)+alpha))
    a_=alpha.copy(); sg=np.where(1-sf<1e-12,1e-12,1-sf); gk=np.full(n,float(g))
    for k in range(10):
        M=np.floor(sg*(gk-1)+a_); alive=(gk>1)
        F+=[np.where(alive,np.log(gk+1),0.0),np.where(alive,a_,0.0),np.where(alive,sg,0.0),np.where(alive,np.sin(two*a_),0.0),np.where(alive,np.log(1/np.maximum(sg,1e-9)),0.0)]
        inv=1.0/np.maximum(sg,1e-9); a_=np.where(alive,(-a_*inv)%1.0,0.0); sg=np.where(alive,np.where(inv%1.0<1e-12,1e-12,inv%1.0),0.5); gk=np.where(alive,np.maximum(M,0.0),0.0)
    F=np.stack(F,1).astype(np.float32)
    Y=np.concatenate([T.real,T.imag,(S)[:,None]],1)/np.sqrt(g)
    return F,Y.astype(np.float32)
NT=int(sys.argv[4]) if len(sys.argv)>4 else 200000
Ftr,Ytr=make(B,1e16,4e18,1+10*SEED); Fe20,Ye20=make(NT,5e18,9e18,2+10*SEED); Fe21,Ye21=make(NT,1e16,4e18,3+10*SEED)
mu=Ftr.mean(0); sd=Ftr.std(0)+1e-6; FP=128; V=64
if RAW: mu=np.zeros(Ftr.shape[1],np.float32); sd=np.ones(Ftr.shape[1],np.float32)
def padx(F): o=np.zeros((len(F),FP),np.float32); o[:,:F.shape[1]]=(F-mu)/sd; return o
def padt(Y): o=np.zeros((len(Y),V),np.float32); o[:,:K]=Y; return o
tag=f"four3{g}" if not RAW else f"f3raw{g}_{SEED}"
for name,F,Y in (("train",Ftr,Ytr),("e20",Fe20,Ye20),("e21",Fe21,Ye21)):
    n=len(F)//4096*4096; padx(F[:n]).tofile(f"data/{tag}_{name}_x.bin"); padt(Y[:n]).tofile(f"data/{tag}_{name}_t.bin"); np.zeros(n,np.uint32).tofile(f"data/{tag}_{name}_y.bin")
json.dump({"mode":98,"Fp":FP,"V":V,"sets":{}},open(f"data/{tag}_meta.json","w"))
print(tag,"features",F.shape[1],"target second moments",(Ytr**2).mean(0).round(3))
