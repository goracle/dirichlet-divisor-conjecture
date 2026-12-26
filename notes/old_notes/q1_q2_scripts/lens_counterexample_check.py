import sys
sys.path.insert(0, "/home/claude/dirichlet-divisor-conjecture/cuberoot")
from weighted_sladkey import WeightedSladkey
from math import isqrt
n=10**30; Y=10**11; P=10**8
ws=WeightedSladkey(n)
a1=n//(Y+1)**2; a2=a1-1
x2=isqrt(n//a2); y2=n//x2; c2=a2*x2+y2
x4=isqrt(n//a1); y4=n//x4; x5=x4+1; y5=n//x5; c5=a1*x5+y5
w=a1*x2+y2-c5; h=a2*x5+y5-c2
root=(w,h,a1,1,c5,a2,1,c2)
print("x4",x4,"> Y?",x4>Y,"root w,h",w,h)
def show(node,lv,path):
    w,h,p1,q1,_,p2,q2,_=node
    res=ws._sr_local(*node,lv)
    m=min(p1*q1,p2*q2)
    print(path,"dims",w,h,"products",p1*q1,p2*q2,"m",m,"m>P",m>P,"branches",not isinstance(res,int))
    return res
r=show(root,0,"root")
_,c1,c2_=r
r2=show(c2_,1,"R")
_,d1,d2=r2
show(d1,2,"RL")
