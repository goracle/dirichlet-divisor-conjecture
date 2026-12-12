import math
# (5.1) inner sum: sum_{k >= Qn} k^{-1-K/2}, cutoff at k <= M_prod/n.
# tail/total = (Qn^2 / M_prod)^{K/2}.  Q=N^{4/15}, M_prod ~ N/h^2, h=N^{3/10}/r, n<=N^{1/15}
print("ratio of the DROPPED tail to the full inner sum  =  (Q n^2 / M_prod)^{K/2}")
print("  Q = N^{4/15},  M_prod ~ r^2 N^{2/5},  n <= n_max = N^{1/15}")
print("  => Q n^2 / M_prod <= N^{4/15+2/15-2/5} / r^2 = 1/r^2   (exponents cancel exactly)")
print()
print("  %-8s %-7s %-9s %-13s %-13s %-13s"%("N","r=lnN","n","Qn^2/M_prod","K=4 ratio","K=8 ratio"))
for e in (20,30,40,60):
    N=10.0**e; r=e*math.log(10)
    Q=N**(4/15.); Mprod=r*r*N**(2/5.)
    for n in (1.0, N**(1/15.)):
        q=Q*n*n/Mprod
        print("  1e%-6d %-7.1f %-9.3g %-13.4e %-13.3e %-13.3e"%(e,r,n,q,q**2,q**4))
print()
print("exponent check: 4/15 + 2/15 - 2/5 = %.15g  (must be 0)"%(4/15+2/15-2/5))
print("so the tail is smaller than the total by exactly r^{-K}: at K=8, r^-8.")
for e in (30,):
    r=e*math.log(10)
    print("  at N=1e%d, r=lnN=%.1f :  r^-4=%.3e   r^-8=%.3e"%(e,r,r**-4.,r**-8.))
