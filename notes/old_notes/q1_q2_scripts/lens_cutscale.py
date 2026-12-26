import sys, math
sys.path.insert(0,"/tmp/lens")
from cutcost import run
for e in [13,15]:
    n=10**e; Y=round(n**(11/30))
    for pe in [0.18,0.2,0.22,0.24,0.26]:
        P=round(n**pe)
        lb,cut,smw,mmw,ss,ms=run(n,Y,P)
        print(f"N=1e{e} log10(N^(1/3)/P)={e*(1/3-pe):.2f} low_branch={lb} cut={cut} sub_total={ss} max_sub={ms} (low+sub)/low={(lb+ss)/lb:.2f}",flush=True)
