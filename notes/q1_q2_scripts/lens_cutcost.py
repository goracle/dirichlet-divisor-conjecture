import sys
sys.path.insert(0, "/home/claude/dirichlet-divisor-conjecture/cuberoot")
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
from math import isqrt
def subtree(ws,node,lv):
    cnt=0; st=[(node,lv)]
    while st:
        nd,l=st.pop(); cnt+=1
        r=ws._sr_local(*nd,l)
        if not isinstance(r,int): st.append((r[1],l+1)); st.append((r[2],l+1))
    return cnt
def run(n,Y,P):
    ws=WeightedSladkey(n)
    nn=n; x_max=isqrt(nn); y_min=nn//x_max
    x_min=min(ws.C1*ceil_cuberoot(2*nn), x_max)
    a2=1; x2=x_max; y2=y_min; c2=a2*x2+y2; a1=a2+1
    low_branch=0; cut=0; sum_minwh=0; max_minwh=0; sum_sub=0; max_sub=0
    while True:
        x4=isqrt(nn//a1)
        if x4<=x_min or x4>=x_max: break
        y4=nn//x4; c4=a1*x4+y4; x5=x4+1; y5=nn//x5; c5=a1*x5+y5
        w=a1*x2+y2-c5; h=a2*x5+y5-c2
        if x4>Y:
            st=[((w,h,a1,1,c5,a2,1,c2),0)]
            while st:
                nd,l=st.pop()
                m=min(nd[2]*nd[3],nd[5]*nd[6])
                if m>P:
                    cut+=1; mw=min(nd[0],nd[1]); sum_minwh+=mw; max_minwh=max(max_minwh,mw)
                    s=subtree(ws,nd,l); sum_sub+=s; max_sub=max(max_sub,s); continue
                r=ws._sr_local(*nd,l)
                if not isinstance(r,int):
                    low_branch+=1; st.append((r[1],l+1)); st.append((r[2],l+1))
        a2=a1; x2=x4; y2=y4; c2=c4; a1+=1
    return low_branch,cut,sum_minwh,max_minwh,sum_sub,max_sub
if __name__=="__main__":
 for e in []:
    n=10**e; Y=round(n**(11/30))
    for pe in []:
        P=round(n**pe)
        print(f"N=1e{e} P=N^{pe}={P}:", dict(zip("low_branch cut sum_minwh max_minwh sum_subtree max_subtree".split(),run(n,Y,P))), flush=True)
