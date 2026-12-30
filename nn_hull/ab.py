import numpy as np, math, collections, sys
def load(f):
    a=np.loadtxt(f,dtype=np.int64); return a[:,0],a[:,1],a[:,2]
def egcd(a,b):
    if b==0: return (a,1,0)
    g,x,y=egcd(b,a%b); return (g,y,x-(a//b)*y)
def ab_codes(X,Y):
    """edges e_k=(dx,dy); p=e/gcd; g with det(p,g)=1, 0<=g.x<p.x; e_{k+1}=a p + b g"""
    dx=np.diff(X); dy=np.diff(Y); out=[]
    for k in range(len(dx)-1):
        g0=math.gcd(int(dx[k]),abs(int(dy[k]))); px,py=int(dx[k])//g0,int(dy[k])//g0
        # det(p,g)=px*gy-py*gx=1
        _,u,v=egcd(px,abs(py)) # px*u+|py|*v=1
        gy=u; gx=-v*(1 if py>0 else -1)  # px*gy - py*gx = px*u + |py|*v
        t=(gx)//px; gx-=t*px; gy-=t*py
        assert px*gy-py*gx==1
        ex,ey=int(dx[k+1]),int(dy[k+1])
        b=px*ey-py*ex; a=ex*gy-ey*gx
        out.append((a,b,g0))
    return np.array(out)
if __name__=="__main__":
    X,Y,_=load(sys.argv[1]); X=X[1000:]; Y=Y[1000:]
    c=ab_codes(X[:200000],Y[:200000]); print(len(c))
    cnt=collections.Counter(map(tuple,c[:,:2])); tot=len(c)
    for k,v in cnt.most_common(15): print(k,v/tot)
    print("gcd>1 frac",np.mean(c[:,2]>1)); H=-sum(v/tot*math.log2(v/tot) for v in cnt.values()); print("entropy bits",H)
