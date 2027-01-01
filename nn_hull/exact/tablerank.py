# Compressibility of Li's moment table T_0(K;q1,q2,q3,q4)=sum_k e(sum q_j (k/K)^j): singular-value decay of the (q1,q2) x (q3,q4) unfolding.
import numpy as np, sys
K=int(sys.argv[1]); ncol=int(sys.argv[2]); rng=np.random.default_rng(0)
k=np.arange(K)
rows=[(a,b) for a in range(K) for b in range(K**2)]
cols=[(rng.integers(K**3),rng.integers(K**4)) for _ in range(ncol)]
def ph(q,j): return ((q*(k**j))%(K**j))/float(K**j)
R=np.zeros((len(rows),K)) 
Rph=np.array([ph(a,1)+ph(b,2) for a,b in rows]); Cph=np.array([ph(a,3)+ph(b,4) for a,b in cols])
for r in range(1):
    M=np.zeros((len(rows),ncol),dtype=complex)
    # T = sum_k exp(2pi i (Rph[row,k]+Cph[col,k]))
    for kk in range(K): M+=np.outer(np.exp(2j*np.pi*Rph[:,kk]),np.exp(2j*np.pi*Cph[:,kk]))
s=np.linalg.svd(M,compute_uv=False); s/=s[0]
print(f"K={K}: matrix {M.shape}, rank at rel tol 1e-1:{(s>1e-1).sum()} 1e-3:{(s>1e-3).sum()} 1e-6:{(s>1e-6).sum()} 1e-10:{(s>1e-10).sum()}; max rank {min(M.shape)}")
