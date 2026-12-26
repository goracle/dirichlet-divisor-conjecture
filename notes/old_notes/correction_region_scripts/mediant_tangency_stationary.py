"""The stationary point of dual mode (j,k)=(b3,a3) IS the mediant tangency point:
   x* = sqrt(b3 n/a3),  y* = sqrt(a3 n/b3)   (slope y*/x* = a3/b3)
   => t*+s* = a3 x* + b3 y* = 2 sqrt(D n)   exactly, the AM-GM equality case of Lemma 3.1.
   Check (i) t*,s* lie in the node's own (t,s) rectangle; (ii) t*+s* = 2 sqrt(Dn);
   (iii) the branch polygon's diagonal max(A,B) sits at that value."""
import sladkey_model as P
from math import sqrt

def walk(n, Pstar, cap=4000):
    inR=0; tot=0; dev=[]; ints=[]
    stack=[N for a,N in P.roots(n)]
    while stack and tot<cap:
        N=stack.pop()
        r=P.step(n,N)
        if r[0]!='branch': continue
        _,M,u4,v4,v5,L,R=r
        f=M.f; a3,b3=f.a1+f.a2,f.b1+f.b2; D=a3*b3
        xs=sqrt(b3*n/a3); ys=sqrt(a3*n/b3)
        ts=f.a1*xs+f.b1*ys; ss=f.a2*xs+f.b2*ys
        T0,T1,S0,S1=M.c1+1,M.c1+M.w,M.c2+1,M.c2+M.h
        tot+=1
        if T0-1<=ts<=T1+1 and S0-1<=ss<=S1+1: inR+=1
        dev.append(abs((ts+ss)-2*sqrt(D*n)))
        A=u4+v4+M.c1+M.c2; B=u4+1+v5+M.c1+M.c2
        ints.append(max(A,B)-2*sqrt(D*n))
        if min(f.p,f.q)<=Pstar: stack.append(L); stack.append(R)
    return inR,tot,max(dev),min(ints),max(ints)

for n in (10**10,10**12,10**14):
    Pstar=max(1,int(round(n**0.2)))
    inR,tot,dmax,imin,imax=walk(n,Pstar)
    print("n=%-14d nodes=%-6d  (t*,s*) inside own node: %d/%d   max|t*+s*-2sqrt(Dn)|=%.3e"
          %(n,tot,inR,tot,dmax))
    print("                 polygon diagonal max(A,B) - 2sqrt(Dn)  in  [%.3f, %.3f]"%(imin,imax))
