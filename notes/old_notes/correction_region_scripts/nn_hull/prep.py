import numpy as np
K=16; LOOK=64
def load(e):
    a=np.loadtxt(f"h_1e{e}.txt",dtype=np.int64); return a[:,0],a[:,1]
def feats(e,look):
    N=10**e; X,Y=load(e); n=len(X)
    dx=np.diff(X).astype(np.float64); dy=np.diff(Y).astype(np.float64)   # edge i from corner i to i+1
    idx=np.arange(K,n-1)                      # predict edge idx (corner idx -> idx+1) from edges idx-K..idx-1
    xf=X.astype(np.float64)
    kap=2.0*N/xf**3; s=N/xf**2                # curvature, |slope|
    cols=[]
    for j in range(1,K+1):
        k=idx-j                               # edge k from corner k
        ldx=np.log(dx[k]); u=(dy[k]/dx[k]+s[k])/kap[k]/dx[k]   # slope deviation in curvature units per length
        cols+= [ldx, np.sign(u)*np.log1p(np.abs(u))]
    c=idx                                     # current corner
    d=Y[c]-N/xf[c]                            # gap of current corner above curve (0,1]
    cols+=[d, np.log(kap[c])-np.log(1.0/np.sqrt(N)**1), np.log(s[c]), np.log(xf[c]/np.sqrt(N)),
           np.log(np.sqrt(2*np.maximum(d,1e-9)/kap[c])/np.sqrt(N)**0.5), np.log(np.sqrt(2*np.maximum(1-d,1e-9)/kap[c])/np.sqrt(N)**0.5)]
    F=np.stack(cols,1)
    if look:
        xs=X[c][:,None]+1+np.arange(look)[None,:]
        r=(N%xs)/xs.astype(np.float64)
        F=np.concatenate([F,r],1)
    y=np.log(dx[c])
    return F.astype(np.float32),y.astype(np.float32),dx[c].astype(np.int64),dy[c].astype(np.int64)
if __name__=="__main__":
    for e in (12,14,16,18):
        F,y,a,b=feats(e,LOOK); print(e,F.shape, y.mean(), y.std())
