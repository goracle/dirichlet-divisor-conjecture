import numpy as np, sys
K=int(sys.argv[2]); d=np.fromfile(sys.argv[1],dtype=np.dtype([('k','<u8'),('re','<f8'),('im','<f8')]))
key=d['k'].astype(np.int64); c=d['re']+1j*d['im']
q4=key%K**4; r=key//K**4; q3=r%K**3; r//=K**3; q2=r%K**2; q1=r//K**2
row=q1*K**2+q2; colkey=q3*K**4+q4; uc,col=np.unique(colkey,return_inverse=True)
C=np.zeros((K**3,len(uc)),dtype=complex); C[row,col]=c
print(f"keys {len(c)}, matrix {C.shape}, sum|c|^2={np.sum(abs(c)**2):.3e}")
k=np.arange(K)
def ph(q,j): return ((q[:,None]*(k[None,:]**j))%(K**j))/float(K**j)
U=np.exp(2j*np.pi*(ph(np.arange(K**3)//K**2,1)+ph(np.arange(K**3)%K**2,2)))            # rows x K
q3c=uc//K**4; q4c=uc%K**4
V=np.exp(2j*np.pi*(ph(q3c,3)+ph(q4c,4)))                                                  # cols x K
def F(M): return np.sum((U.T@M)*V.T)
Ffull=F(C); print(f"|F| = {abs(Ffull):.4e}; random-walk scale sqrt(sum|c|^2 K) = {np.sqrt(np.sum(abs(c)**2)*K):.4e}")
u,s,vh=np.linalg.svd(C,full_matrices=False)
print("singular values (relative) at ranks 1,8,32,64,128,256,512:",[f"{s[i-1]/s[0]:.3f}" for i in (1,8,32,64,128,256,512)])
for r in (8,32,64,128,256,400):
    Cr=(u[:,:r]*s[:r])@vh[:r]; e=abs(Ffull-F(Cr)); print(f"rank {r}: |F - F_r| = {e:.3e} ({e/abs(Ffull):.2f} of |F|)  Frobenius kept {np.sum(s[:r]**2)/np.sum(s**2):.3f}")
# baseline: same pattern, shuffled values
rng=np.random.default_rng(0); C2=np.zeros_like(C); C2[row,col]=rng.permutation(c); s2=np.linalg.svd(C2,compute_uv=False)
print("shuffled-values baseline relative singular values at same ranks:",[f"{s2[i-1]/s2[0]:.3f}" for i in (1,8,32,64,128,256,512)])
