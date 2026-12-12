from fractions import Fraction as F
print("DUAL SUPPORT of the lens, from the direct route.")
print("  inner sum  sum_{Y<a<N/Y} a cos(2 pi h N/a):  phase f(a)=hN/a, f'(a)=-hN/a^2")
print("  saddle for dual frequency m:  a = sqrt(hN/m);  dual phase 2 sqrt(hNm)")
print("  a in (Y, N/Y)  <=>  m/h in (Y^2/N, N/Y^2) = (1/Q, Q),  Q = N/Y^2")
print("  box-spline smoothing N -> N+t, |t| <~ L, multiplies by psi-hat of L * d/dN[2 sqrt(hNm)]")
print("    = L sqrt(hm/N);  superpolynomially small once  hm >> N/L^2  =:  M")
print()
Y=F(11,30); L=F(9,28); Q=1-2*Y   # exponents of N
M=1-2*L
print("  exponents (base N):  Y=%s  L=%s  Q=N/Y^2 -> %s   M=N/L^2 -> %s = %.6f"%(Y,L,Q,M,float(M)))
print("  5/14 = %.6f   <-- task's threshold"%(5/14))
print()
print("IS THE PRODUCT BOUND SATURATED?  try the diagonal h=m:")
hd=F(1,2)-L            # h=m=sqrt(N)/L
print("   h=m=sqrt(N)/L = N^%s = N^%.6f"%(hd,float(hd)))
print("   hm = N^%s = N^%.6f   (= M? %s)"%(2*hd,float(2*hd),2*hd==M))
print("   m/h = 1, which lies in (1/Q,Q) since Q=N^%s > 1  -> admissible"%Q)
print("   saddle a = sqrt(hN/m) = sqrt(N) = N^(1/2); lens needs a in (N^%s, N^%s): %s"
      %(Y,1-Y, Y < F(1,2) < 1-Y))
print()
print("   => the diagonal pairs are IN the support and saturate hm = M exactly.")
print("      So M_lens = M = N/L^2.  There is NO cap below the full range.")
print()
print("SIZE of those terms (so they cannot be discarded):")
print("  stationary phase: term ~ a/sqrt|f''|, f''=2hN/a^3 -> (hN)^{3/4}/m^{5/4}; times h^-2:")
print("  contribution ~ N^{3/4} (hm)^{-5/4}")
for e,hm in (("M",M),):
    v=F(3,4)-F(5,4)*hm
    print("   at hm=M: N^%s = N^%.5f  >> 1/N, so they must be evaluated"%(v,float(v)))
print()
print("TABLE BALANCE: cost = max(L, N^alpha M^beta), M=N/L^2  =>  L = N^{(alpha+beta)/(1+2beta)}")
print("  reaches 3/10 iff 10 alpha + 4 beta <= 3")
for name,al,be in (("quartic (10.2/10.3)",F(1,22),F(17,22)),
                   ("degree five (10.5)",F(1,32),F(13,16))):
    Lopt=(al+be)/(1+2*be); crit=10*al+4*be
    print("   %-22s alpha=%-7s beta=%-7s L_opt=N^%-8s =%.6f   10a+4b=%s=%.4f %s"
          %(name,al,be,Lopt,float(Lopt),crit,float(crit),"OK" if crit<=3 else "FAILS"))
print()
print("  both land on exactly 9/28 = %.6f; 3/10 = %.6f"%(9/28,3/10))
print("  to reach 3/10 a table needs 10 alpha + 4 beta <= 3; both are ~3.55.")
print("  even alpha->0 needs beta <= 3/4; quartic 0.773, degree-five 0.8125, and beta is RISING.")
