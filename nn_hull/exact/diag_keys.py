# Census of Li-table keys (q1 mod K, q2 mod K^2, q3 mod K^3, q4 mod K^4) for ALL greedy length-K blocks of one dyadic shell X<=aB<2X.
import sys, math, itertools, numpy as np
from math import isqrt
N=int(float(sys.argv[1])); K=int(sys.argv[2]); e=int(sys.argv[3]); X=2**e
S=30; P=10**S
num=[1,-1,1,-5]; den=[2,8,16,128]
rows=[]; 
for a in range(1,isqrt(2*X)+2):
    lo=max(a,-(-X//a)); hi=(2*X-1)//a
    if hi<lo: continue
    B=lo
    while B+K-1<=hi:
        rows.append((a,B)); B+=K
n=len(rows); print(f"N={N:.1e} K={K} shell X=2^{e}={X}: blocks={n}",flush=True)
Q=np.zeros((n,4),dtype=np.int64); AB=np.zeros((n,2),dtype=np.int64)
for i,(a,B) in enumerate(rows):
    A=isqrt(4*N*a*B*P*P)     # 2 sqrt(N a B) * 10^S
    for j in range(1,5):
        v=A*num[j-1]*K**j; d=den[j-1]*B**j*P
        q=(2*v+d)//(2*d)     # round half up
        Q[i,j-1]=q%(K**j)
    AB[i]=(a,B)
full=K**10; 
def pack(Q): return ((Q[:,0]*K**2+Q[:,1])*K**3+Q[:,2])*K**4+Q[:,3]
keys=pack(Q); u,c=np.unique(keys,return_counts=True)
print(f"distinct keys {len(u)} of {n} blocks ({len(u)/n:.3f}); key space K^10={full:.3g}; used fraction of full space {len(u)/full:.3g}; max multiplicity {c.max()}")
q4r=np.unique(Q[:,3]); print(f"q4 residues used: {len(q4r)} of K^4={K**4}; q3 used {len(np.unique(Q[:,2]))} of {K**3}; q2 {len(np.unique(Q[:,1]))} of {K**2}; q1 {len(np.unique(Q[:,0]))} of {K}")
def H(x):
    _,cc=np.unique(x,return_counts=True); p=cc/cc.sum(); return -(p*np.log2(p)).sum()
for j in range(4): print(f"marginal q{j+1}: entropy {H(Q[:,j]):.2f} bits of max {math.log2(K**(j+1)):.2f}")
rng=np.random.default_rng(0)
def mi(x,y): return H(x)+H(y)-H(x*(int(y.max())+1)+y)
for (i,j) in itertools.combinations(range(4),2):
    m=mi(Q[:,i],Q[:,j]); sh=np.mean([mi(Q[:,i],rng.permutation(Q[:,j])) for _ in range(3)])
    print(f"MI(q{i+1},q{j+1}) = {m:.3f} bits (shuffled baseline {sh:.3f})")
# linear forms lam.q mod m
m=K; res=[]
for lam in itertools.product(range(m),repeat=4):
    if lam==(0,0,0,0) or math.gcd(math.gcd(lam[0],lam[1]),math.gcd(lam[2],lam[3]))!=1: continue
    x=(Q@np.array(lam))%m; h=H(x); res.append((math.log2(m)-h,lam))
res.sort(reverse=True)
print("most non-uniform linear forms lam.q mod K (deficit bits): ",[(round(d,3),l) for d,l in res[:6]])
print("median deficit",np.median([d for d,_ in res]))
# dependence on the two geometric parameters: fraction of keys explained by (a mod ?, B mod ?)
diag=(AB[:,0]>=isqrt(X)//2); print(f"near-diagonal blocks (a>=sqrt(X)/2): {diag.sum()}; distinct keys among them {len(np.unique(keys[diag]))}")
