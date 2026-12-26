from mpmath import mp, mpf, cot, pi, diff, zeta, factorial, log, sqrt, floor, mpc
import math
mp.dps=60

print("="*78); print("PART 1  cotangent-derivative identity for odd inverse powers"); print("="*78)
# sum_{j in Z} (j+x)^{-s} = ((-1)^{s-1}/(s-1)!) d^{s-1}/dx^{s-1} [pi cot(pi x)]
def cot_sum(x,s):
    f=lambda t: pi*cot(pi*t)
    return (mpf(-1)**(s-1)/factorial(s-1))*diff(f,x,s-1)
def direct_sum(x,s,J=400000):
    tot=mpf(0)
    for j in range(-J,J+1):
        v=mpf(j)+x
        if v==0: continue
        tot+=1/v**s
    return tot
for th in (mpf('0.5'), mpf('0.3'), mpf('0.01'), mpf('1')/mpf(10**6), mpf('0.999999')):
    for s in (3,5):
        a=cot_sum(th,s); b=direct_sum(th,s,200000)
        print("  theta0=%-12s s=%d  cot-deriv=%+.12e  direct=%+.12e  rel=%.1e"
              %(mp.nstr(th,6),s,float(a),float(b),float(abs(a-b)/max(abs(a),mpf('1e-300')))))

print()
print("="*78); print("PART 2  the integer lattice in the u-coordinate"); print("="*78)
# Y = floor(N^{11/30}), Q = N/Y^2, k0 = Q n, u_n(k) = sqrt(2Y)(sqrt k - sqrt k0)
# mesh spacing near k0 :  beta_n = sqrt(Y/k0)
for Nexp in (20,30,40,60):
    N=mpf(10)**Nexp
    Y=floor(N**(mpf(11)/30)); Q=N/Y**2
    nmax=sqrt(N**(mpf(2)/15))          # n << sqrt(Mprod/Q) = N^{1/15}
    nmax=N**(mpf(1)/15)
    bmin=sqrt(Y/(Q*nmax)); bmax=sqrt(Y/Q)
    print("  N=1e%-3d Y=%.4g Q=%.4g  n<=%.4g" % (Nexp,float(Y),float(Q),float(nmax)))
    print("      beta_n = sqrt(Y/(Qn)):  n=1 -> %.4g    n=nmax -> %.4g   (N^(1/60)=%.4g, N^(1/20)=%.4g)"
          %(float(bmax),float(bmin),float(N**(mpf(1)/60)),float(N**(mpf(1)/20))))
    # resonant count with |d|<=1 only, versus the current U=N^{1/5} band
    U=N**(mpf(1)/5)
    cur=float(nmax + U*sqrt(Q/Y)*mpf(2)/3*nmax**mpf(1.5) + U**2/Y*nmax)
    print("      resonant count: |d|<=1 gives ~3*nmax = %.4g = N^%.4f ;  U=N^(1/5) band = %.4g = N^%.4f"
          %(3*float(nmax),math.log10(3*float(nmax))/Nexp, cur, math.log10(cur)/Nexp))

print()
print("="*78); print("PART 3  order optimisation: minimise the resonant-band exponent"); print("="*78)
# remainder after K Fresnel terms, w >= U' = N^theta, summed over the cone:
#     |a_K| * N^{11/30} * N^{-2 K theta}  <=  N^{-1-delta}
# with |a_K| = (2K-1)!!/(2pi)^{K+1};  resonant exponent = max(1/15, theta + 1/20)
# validity of the asymptotic expansion at w: terms decreasing needs K < pi w^2 = pi N^{2 theta}
def logaK(K):
    return float(sum(math.log(2*j-1) for j in range(1,K+1)) - (K+1)*math.log(2*math.pi))
delta=mpf(1)/100
print("  %-8s %-5s %-10s %-12s %-12s %s"%("N","K","theta","res. exponent","valid?","note"))
for Nexp in (20,30,40,60,120):
    L=Nexp*math.log(10); best=None
    for K in range(4,400):
        th=(41/30+float(delta)+logaK(K)/L)/(2*K)
        if th<=0: continue
        res=max(1/15, th+1/20)
        valid = K < math.pi*math.exp(2*th*L)
        if valid and (best is None or res<best[2]): best=(K,th,res)
    for K in (4,8,16):
        th=(41/30+float(delta)+logaK(K)/L)/(2*K); res=max(1/15,th+1/20)
        valid=K<math.pi*math.exp(2*th*L)
        print("  1e%-6d %-5d %-10.5f %-12.5f %-12s"%(Nexp,K,th,res,"yes" if valid else "NO"))
    if best: print("  1e%-6d %-5d %-10.5f %-12.5f %-12s  <-- optimum"%(Nexp,best[0],best[1],best[2],"yes"))
    print("  %s current: U=N^(1/5) -> theta=0.20000, res. exponent 0.25000"%(" "*9))
    print()


# ---------------- parts 4-6 ----------------
# Paired evaluation of the nonresonant shifted inverse-power sum.
# g_s(x) = sum_{j in Z} (j+x)^{-s}  = ((-1)^{s-1}/(s-1)!) d^{s-1}/dx^{s-1}[pi cot(pi x)]
# Regular version with the singular j=0 term removed analytically:
# greg_s(x) = g_s(x) - x^{-s} = ((-1)^{s-1}/(s-1)!) d^{s-1}/dx^{s-1}[pi cot(pi x) - 1/x]
def g(x,s):
    f=lambda t: pi*cot(pi*t)
    return (mpf(-1)**(s-1)/factorial(s-1))*diff(f,x,s-1)
def greg(x,s):
    f=lambda t: pi*cot(pi*t)-1/t
    return (mpf(-1)**(s-1)/factorial(s-1))*diff(f,x,s-1)
def direct_nonres(x,s,J=300000):
    """sum over integers j with |j+x|>1 of (j+x)^{-s}, and the absolute sum."""
    tot=mpf(0); absm=mpf(0)
    for j in range(-J,J+1):
        v=mpf(j)+x
        if abs(v)<=1: continue
        t=1/v**s; tot+=t; absm+=abs(t)
    return tot,absm
print("="*86)
print("PART 4  signed (paired) evaluation vs absolute bound, nonresonant |d|>1")
print("="*86)
print("  %-14s %-3s %-16s %-16s %-10s %-10s"%("theta0","s","paired closed form","direct signed","rel err","|signed|/sum|.|"))
for th in (mpf('0.5'),mpf('0.3'),mpf('0.07'),mpf('1')/10**4,mpf(1)-mpf('1e-4')):
    for s in (3,5,9):
        d,a=direct_nonres(th,s,200000)
        # closed form: full lattice sum minus the terms with |j+x|<=1
        rem=mpf(0)
        for j in range(-3,4):
            v=mpf(j)+th
            if v!=0 and abs(v)<=1: rem+=1/v**s
        cf=g(th,s)-rem
        rel=float(abs(cf-d)/max(abs(d),mpf('1e-70')))
        print("  %-14s %-3d %+.10e   %+.10e   %-10.1e %-10.2e"
              %(mp.nstr(th,5),s,float(cf),float(d),rel,float(abs(d)/a) if a>0 else 0))
print()
print("  note: at theta0=1/2 the odd-power lattice sum vanishes identically (exact symmetry).")
print()
print("="*86)
print("PART 5  precision obligation at near-integer {k0}: digits lost to cancellation")
print("="*86)
# {k0} is a multiple of 1/Y^2 since k0 = nN/Y^2, so the smallest nonzero value is Y^-2 = N^{-11/15}
print("  %-8s %-14s %-8s %-18s %-18s"%("N","min {k0}","s","nearest term","digits to carry"))
for Nexp in (20,30,40):
    N=mpf(10)**Nexp; Y=floor(N**(mpf(11)/30)); thmin=1/Y**2
    for s in (9,41,123):
        near=float(-math.log10(float(thmin))*s)
        print("  1e%-6d %-14.3e %-8d %-18s %-18d"%(Nexp,float(thmin),s,"~1e%d"%int(near),int(near)+2))
print("  (the j nearest k0 is removed analytically via pi cot(pi x) - 1/x, so this is an upper")
print("   bound on what a naive numerical subtraction would cost, not what the method needs)")
print()
print("="*86)
print("PART 6  exponent ledger")
print("="*86)
def logaK(K): return float(sum(math.log(2*j-1) for j in range(1,K+1))-(K+1)*math.log(2*math.pi))
print("  near-boundary band (direct evaluation), by Fresnel order K, delta=1/100:")
print("  %-8s %-6s %-10s %-14s %-14s"%("N","K","theta","band exponent","vs current 1/4"))
for Nexp in (20,30,40,60):
    L=Nexp*math.log(10)
    for K in (4,8,16,32,64):
        th=(41/30+0.01+logaK(K)/L)/(2*K)
        if th<=0: continue
        res=max(1/15,th+1/20); ok=K<math.pi*math.exp(2*th*L)
        print("  1e%-6d %-6d %-10.5f %-14.5f %-14s"%(Nexp,K,th,res,
              ("%.3f x cheaper"%(10**((0.25-res)*Nexp)) if ok else "INVALID")))
    print()
