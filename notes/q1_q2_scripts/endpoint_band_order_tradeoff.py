import math
# Fresnel tail coefficient a_m = (-1)^m (2m-1)!! / (2 pi i)^{m+1}
def dfact(n):
    p=1
    while n>1: p*=n; n-=2
    return p
def absa(K): return dfact(2*K-1)/(2*math.pi)**(K+1)
c1=2-math.sqrt(2); Ctot=(math.pi**2/6)/(8*c1)
print("C_tot = zeta(2)/(8 c1) = %.6f,  c1 = 2-sqrt2 = %.6f"%(Ctot,c1))
print()
print("theta_K >= (41/30 + delta + log_N(C_tot |a_K|)) / (2K);  band exponent = max(1/15, theta+1/20)")
print("(delta = 1/100)")
print()
for e in (30,):
    lnN=e*math.log(10); delta=0.01
    print("  at N=1e%d:"%e)
    print("    %-4s %-12s %-10s %-10s %-10s %-24s"%("K","|a_K|","theta_K","band exp","band=N^","note"))
    for K in (4,6,8,12,20,41,60):
        th=(41/30.+delta+math.log(Ctot*absa(K))/lnN)/(2*K)
        band=max(1/15.,th+1/20.)
        note=""
        if abs(band-1/15.)<1e-12: note="at the 1/15 floor"
        print("    %-4d %-12.6g %-10.6f %-10.6f %-10.6f %-24s"%(K,absa(K),th,band,band,note))
print()
print("  K at which theta+1/20 hits the 1/15 floor:  41/(60K) = 1/15-1/20 = 1/60  =>  K = 41")
print()
print("=== the band-count formula (6.4) with U = N^theta, checked term by term ===")
print("  term1 = N^{1/15};  term2 = U sqrt(Q/Y) sum_{n<=N^{1/15}} sqrt n = N^{theta+1/20};")
print("  term3 = (U^2/Y) N^{1/15} = N^{2 theta - 3/10}")
for th in (0.2, 0.0833, 0.0633):
    print("    theta=%-7.4f  term2 exp=%-9.5f term3 exp=%-9.5f  band=max(1/15,term2)=%.5f"
          %(th,th+1/20.,2*th-3/10.,max(1/15.,th+1/20.)))
print("  at theta=1/5 this gives band = 1/5+1/20 = 1/4, exactly (6.4)'s N^{1/4}")
