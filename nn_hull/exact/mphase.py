import numpy as np, sys
sys.path.insert(0,'.')
from scipy.special import fresnel
def fres_int(c2,f,g):
    s=2*np.sqrt(c2); x0=f/(2*c2); u1=s*(0-x0); u2=s*(g-x0)
    S2,C2=fresnel(u2); S1,C1=fresnel(u1); I=(C2-C1)+1j*(S2-S1)
    return np.exp(-2j*np.pi*c2*x0*x0)*I/s
N=int(1.0e18)+12345; x=0.29; v0=int(N**x); g=256
c1=(N%(v0*v0))/v0**2; c2=N/v0**3; a0=(N%v0)/v0; lo=-0.5
print("v0=N^%.3f c2=%.3g 1/(4c2)=%.3g  stationary m count ~ %.0f"%(x,c2,1/(4*c2),2*c2*g))
ms=np.arange(int(-c1+2*c2*lo)-1,int(-c1+2*c2*(g+lo))+2)
terms=[]
for m in ms:
    f=c1+m; ph=a0-f*lo+c2*lo*lo; ff=f-2*c2*lo
    terms.append(np.exp(2j*np.pi*ph)*fres_int(c2,ff,g))
terms=np.array(terms); amp=abs(terms); mid=(amp>0.5*amp.max())
idx=np.where(mid)[0]; 
ph=np.unwrap(np.angle(terms[idx]))/(2*np.pi)
d1=np.diff(ph); d2=np.diff(ph,2); d3=np.diff(ph,3); d4=np.diff(ph,4)
print("terms in stationary core:",len(idx)," phase(cycles): mean|d1|=%.3g  d2 mean=%.4g (pred -1/(2c2)=%.4g)  max|d3|=%.2g  max|d4|=%.2g"%(abs(d1).mean(),d2.mean(),-1/(2*c2),abs(d3).max(),abs(d4).max()))
t=terms[idx]; u=t/abs(t)
d2=np.angle(u[2:]*u[:-2]/u[1:-1]**2)/(2*np.pi)
d3=np.angle(u[3:]*u[1:-2]**3/(u[2:-1]**3*u[:-3]))/(2*np.pi)   # third difference
d4=np.angle(u[4:]*u[2:-2]**6*u[:-4]/(u[3:-1]**4*u[1:-3]**4))/(2*np.pi)
print("wrapped: second diff mean=%.5g std=%.2g (pred -1/(2c2)=%.5g); third diff max|.|=%.2g ; fourth max|.|=%.2g"%(d2.mean(),d2.std(),-1/(2*c2),abs(d3).max(),abs(d4).max()))
K=64; print("phase change across K=%d block: quadratic %.3g cycles, cubic %.3g cycles (from max third diff * K^3/6)"%(K,abs(d2.mean())*K*K/2,abs(d3).max()*K**3/6))
n=len(u); 
for frac,lab in ((0.5,"central 50%"),(0.2,"central 20%")):
    a=int(n*(0.5-frac/2)); b=int(n*(0.5+frac/2)); w=u[a:b]
    d2=np.angle(w[2:]*w[:-2]/w[1:-1]**2)/(2*np.pi)
    d3=np.angle(w[3:]*w[1:-2]**3/(w[2:-1]**3*w[:-3]))/(2*np.pi)
    print(lab,": d2 mean %.5g std %.2g ; max|d3| %.2g  (=> cubic phase over K=64: %.2g cycles)"%(d2.mean(),d2.std(),abs(d3).max(),abs(d3).max()*64**3/6))
