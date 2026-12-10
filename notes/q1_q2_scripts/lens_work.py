import sys
sys.path.insert(0, "/home/claude/dirichlet-divisor-conjecture/cuberoot")
from weighted_sladkey import WeightedSladkey, ceil_cuberoot
from math import isqrt
def run(n,Y):
    ws=WeightedSladkey(n)
    nn=n; x_max=isqrt(nn); y_min=nn//x_max
    x_min=min(ws.C1*ceil_cuberoot(2*nn), x_max)
    a2=1; x2=x_max; y2=y_min; c2=a2*x2+y2; a1=a2+1
    s0=None
    while True:
        x4=isqrt(nn//a1)
        if x4<=x_min or x4>=x_max: break
        y4=nn//x4; c4=a1*x4+y4; x5=x4+1; y5=nn//x5; c5=a1*x5+y5
        w=a1*x2+y2-c5; h=a2*x5+y5-c2
        if x4>Y: ws.SR(w,h,a1,1,c5,a2,1,c2,0)
        a2=a1; x2=x4; y2=y4; c2=c4; a1+=1
    st=ws.stats
    return st.sr_nodes, st.axis_fallbacks, st.fallback_axis_work, st.max_fallback_axis, st.terminal_columns+st.terminal_rows, ws.C2
for t in [1000,2154,4642,10000,21544]:
    n=t**3; Y=round(n**(11/30))
    r=run(n,Y)
    print(f"n={n:.0e} N^0.3={n**0.3:.0f} lens: sr_nodes={r[0]} fallbacks={r[1]} fallback_work={r[2]} max_fb={r[3]} terminals={r[4]} C2={r[5]}")
