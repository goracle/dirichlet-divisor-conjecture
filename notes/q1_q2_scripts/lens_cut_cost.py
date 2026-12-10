import sys, math
sys.path.insert(0, "/home/claude/dirichlet-divisor-conjecture/cuberoot")
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
from math import isqrt
def subtree_nodes(ws,root,level):
    cnt=0; st=[(root,level)]
    while st:
        node,lv=st.pop(); cnt+=1
        res=ws._sr_local(*node,lv)
        if not isinstance(res,int):
            _,c1,c2=res; st.append((c1,lv+1)); st.append((c2,lv+1))
    return cnt
def run(n,P,Y):
    ws=WeightedSladkey(n)
    lens_low=0; lens_cut=0; lens_cut_sub=0; lens_full=0
    nn=n; x_max=isqrt(nn); y_min=nn//x_max
    x_min=min(ws.C1*ceil_cuberoot(2*nn), x_max)
    a2=1; x2=x_max; y2=y_min; c2=a2*x2+y2; a1=a2+1
    while True:
        x4=isqrt(nn//a1)
        if x4<=x_min or x4>=x_max: break
        y4=nn//x4; c4=a1*x4+y4; x5=x4+1; y5=nn//x5; c5=a1*x5+y5
        w=a1*x2+y2-c5; h=a2*x5+y5-c2
        root=(w,h,a1,1,c5,a2,1,c2)
        if x4>Y:
            lens_full+=subtree_nodes(ws,root,0)
            st=[(root,0)]
            while st:
                node,lv=st.pop()
                w_,h_,p1,q1,_,p2,q2,_=node
                m=min(p1*q1,p2*q2)
                if m>P:
                    lens_cut+=1; lens_cut_sub+=subtree_nodes(ws,node,lv); continue
                lens_low+=1
                res=ws._sr_local(*node,lv)
                if not isinstance(res,int):
                    _,c1,c2_=res; st.append((c1,lv+1)); st.append((c2_,lv+1))
        a2=a1; x2=x4; y2=y4; c2=c4; a1+=1
    return lens_low,lens_cut,lens_cut_sub,lens_full
for t in [1000,2154,4642,10000]:
    n=t**3; P=round(n**(4/15)); Y=round(n**(11/30))
    lo,cu,cs,fu=run(n,P,Y)
    print(f"n={n:.0e} N^0.3={n**0.3:.0f} lens: low_nodes={lo} cut_nodes={cu} cut_subtree_nodes={cs} full_lens_nodes={fu}")
