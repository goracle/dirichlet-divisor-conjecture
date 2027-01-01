import numpy as np, sys, itertools
K=int(sys.argv[2]); d=np.fromfile(sys.argv[1],dtype=np.dtype([('k','<u8'),('re','<f8'),('im','<f8')]))
key=d['k'].astype(np.int64); q4=key%K**4; r=key//K**4; q3=r%K**3; r//=K**3; q2=r%K**2; q1=r//K**2
n=len(key); print("keys",n)
# (1) conditional support: how many q4 values per (q3), per (q2,q3)
def cnt(*cols):
    m=np.zeros(n,dtype=np.int64)
    for c,b in cols: m=m*b+c
    return len(np.unique(m))
print("distinct (q3,q4):",cnt((q3,K**3),(q4,K**4)),"of",K**7, "| (q2,q3):",cnt((q2,K**2),(q3,K**3)),"of",K**5,"| (q2,q4):",cnt((q2,K**2),(q4,K**4)),"of",K**6)
print("(q2,q3,q4):",cnt((q2,K**2),(q3,K**3),(q4,K**4)),"of",K**9,"; (q1,q2,q3,q4):",n)
# (2) is q4 a function of (q3) or (q2,q3)? mean #q4 per (q2,q3)
m=(q2*K**3+q3); u,c=np.unique(m,return_counts=True)
pairs=np.unique(m*K**4+q4); print("mean #q4 per (q2,q3):",len(pairs)/len(u),"; per q3:",len(np.unique(q3*K**4+q4))/K**3)
# (3) linear relations mod K: find (l2,l3,l4) giving few distinct values of l.(q2,q3,q4) mod K among keys weighted by counts (already keys unique) 
best=[]
for l in itertools.product(range(K),repeat=3):
    if l==(0,0,0): continue
    x=(l[0]*q2+l[1]*q3+l[2]*q4)%K; cnts=np.bincount(x,minlength=K)/n; p=cnts[cnts>0]; best.append((np.log2(K)+(p*np.log2(p)).sum(),l))
best.sort(reverse=True); print("key-weighted deficit top:",[(round(a,3),l) for a,l in best[:5]])
# (4) small-integer relation: q4 mod K^? vs q3: check q4 ~ c*q3^2 style. fraction of keys with q4 in residues set R (top residues)
u4,c4=np.unique(q4,return_counts=True); o=np.argsort(-c4)[:8]; print("top q4 residues (count frac):",[(int(u4[i]),round(c4[i]/n,3)) for i in o])
# (5) lattice test: PCA on centered unit-circle embedding of (q2/K^2,q3/K^3,q4/K^4)
th=np.stack([q2/K**2,q3/K**3,q4/K**4],1)*2*np.pi; Z=np.concatenate([np.cos(th),np.sin(th)],1); s=np.linalg.svd(Z-Z.mean(0),compute_uv=False); print("torus-embedding singular values:",np.round(s/s[0],3))
