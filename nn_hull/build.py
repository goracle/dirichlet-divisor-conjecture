import numpy as np, math, json, sys, collections
from multiprocessing import Pool
from ab import load, egcd
MAXC=400000
def proc(job):
    e,r,N=job; X,Y,R=load(f"data/N{e}_{r}.txt"); X,Y,R=X[2000:2000+MAXC+3],Y[2000:2000+MAXC+3],R[2000:2000+MAXC+3]
    dx=np.diff(X); dy=np.diff(Y); n=len(dx)-1
    P=np.zeros((n,4),np.int64); A=np.zeros(n,np.int64); B=np.zeros(n,np.int64); G=np.zeros(n,np.int64)
    for k in range(n):
        g0=math.gcd(int(dx[k]),abs(int(dy[k]))); px,py=int(dx[k])//g0,int(dy[k])//g0
        _,u,v=egcd(px,abs(py)); gy=u; gx=-v*(1 if py>0 else -1)
        t=gx//px; gx-=t*px; gy-=t*py
        ex,ey=int(dx[k+1]),int(dy[k+1]); B[k]=px*ey-py*ex; A[k]=ex*gy-ey*gx; G[k]=g0; P[k]=(px,py,gx,gy)
    # row k: state after edge k (corner k+1), target = (A[k],B[k]) code of edge k+1
    return dict(e=e,r=r,N=N,X=X[1:n+1].copy(),Y=Y[1:n+1].copy(),R=R[1:n+1].copy(),P=P,A=A,B=B,G=G,dx=dx[:n].copy(),dy=dy[:n].copy())
if __name__=="__main__":
    meta=json.load(open("data/meta.json"))
    jobs=[(m[0],m[1],m[2]) for m in meta]
    with Pool(18) as p: res=p.map(proc,jobs)
    np.save("data/proc.npy",np.array(res,dtype=object),allow_pickle=True)
    for d in res: print(d["e"],d["r"],len(d["A"]))
