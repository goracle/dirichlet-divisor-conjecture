import math
# alpha = 2*pi*h*sqrt(nk/N), r ~ log N, |sinc(a)| <= min(1,1/a).
# Rows with alpha > C are damped by C^{-r}.  How big must C be, and how many rows are cut?
print("high-alpha damping:  |sinc(alpha)|^r <= C^{-r} = N^{-r log C / log N}")
print("  %-8s %-10s %-12s %-12s %-14s %-12s"%("N","r=lnN","C","C^-r","as N^-x","rows alpha>C"))
for e in (20,30,40,60):
    N=10.0**e; lnN=e*math.log(10); r=lnN
    Y=N**(11/30.); Q=N/Y**2; h=N**(3/10.)/r
    for C in (2.0,math.e**2,20.0):
        damp=-r*math.log(C)/lnN            # exponent x in N^-x
        # alpha<=C  <=>  nk <= (C/(2 pi h))^2 N =: Mprod
        Mprod=(C/(2*math.pi*h))**2*N
        print("  1e%-6d %-10.1f %-12.4g %-12.2e N^%-12.3f nk>%.3e"%(e,r,C,C**(-r),damp,Mprod))
    print()
print("r is an integer >= m and r ~ log N (h = L/r with L = N^{3/10}).")
print("With r = ln N:  C = e^2 gives N^-2;  C = 2 gives only N^-0.69  (NOT enough).")
