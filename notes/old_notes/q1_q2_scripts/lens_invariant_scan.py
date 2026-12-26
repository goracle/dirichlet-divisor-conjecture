import math,sys
from enum_lens import walk_collect
for e in [int(a) for a in sys.argv[1:]]:
    n=10**e; Y=round(n**(11/30))
    smin,smax,sL3,worst,tot=walk_collect(n,Y)
    nd,kind,A,B,s=worst
    print("1e%-3d nodes=%-9d supmin=%.6f supmax=%.6f supL3=%.6f  worst: %s w=%d h=%d (a,b)=(%d,%d) s=%.4g"
          %(e,tot,smin,smax,sL3,kind,nd[0],nd[1],A,B,s),flush=True)
