import numpy as np
from math import gcd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
N=10**12
def edges(x0,W):
    x=np.arange(x0,x0+W,dtype=np.int64); G=(N//x+1).tolist(); xs=x.tolist(); h=[]
    for X,Y in zip(xs,G):
        while len(h)>=2 and (h[-1][0]-h[-2][0])*(Y-h[-2][1])-(h[-1][1]-h[-2][1])*(X-h[-2][0])<=0: h.pop()
        h.append((X,Y))
    return h
def feats(h):
    X=[];y=[]
    for i in range(2,len(h)-1):
        (x0,y0),(x1,y1),(x2,y2)=h[i-2],h[i-1],h[i]; (x3,y3)=h[i+1]
        dxp,dyp=x2-x1,y2-y1; dxpp,dypp=x1-x0,y1-y0
        x=x2; d=y2-N/x; kap=2*N/x**3; s=N/x**2   # gap, curvature, slope
        # features
        f=[np.log(dxp),np.log(dxpp),dyp/dxp+s, dypp/dxpp+s,   # prev-edge slope vs tangent
           d, np.log(np.sqrt(2*max(d,1e-9)/kap)), np.log(np.sqrt(2*max(1-d,1e-9)/kap)), s, 0.0]
        X.append(f); y.append(np.log(x3-x2))
    return np.array(X),np.array(y)
Xtr,ytr=feats(edges(10**6,3000000)); Xte,yte=feats(edges(4*10**6,3000000))
print("train/test",len(ytr),len(yte))
def rep(name,pred):
    err=pred-yte; ex=np.mean(np.round(np.exp(pred))==np.round(np.exp(yte)))
    print(name,"R2",round(1-np.var(err)/np.var(yte),3),"rms log err",round(np.sqrt(np.mean(err**2)),3),"exact dx",round(ex,3),"within10%",round(np.mean(np.abs(err)<0.1),3))
rep("baseline prev dx",Xte[:,0])
rep("baseline mean",np.full_like(yte,ytr.mean()))
for cols,nm in [([0,1,2,3],"prev edges only"),([0,1,2,3,4],"+gap"),(list(range(9)),"+gap,sagitta,curv")]:
    m=HistGradientBoostingRegressor(max_iter=300).fit(Xtr[:,cols],ytr); rep("GBM "+nm,m.predict(Xte[:,cols]))
m=MLPRegressor(hidden_layer_sizes=(64,64),max_iter=400,random_state=0).fit((Xtr-Xtr.mean(0))/(Xtr.std(0)+1e-9),ytr)
rep("MLP 64x64 all",m.predict((Xte-Xtr.mean(0))/(Xtr.std(0)+1e-9)))
