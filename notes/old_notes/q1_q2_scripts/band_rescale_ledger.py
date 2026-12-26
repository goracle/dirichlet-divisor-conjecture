from fractions import Fraction as F
print("T_low = N^{1/6} sqrt(P), P = N/H^2, H = N^lam  =>  T_low = N^{2/3-lam}")
print("correction = min(lam, 2/3-lam); dual(quartic) = 9/11-17lam/11; floors 3/10")
print("  %-8s %-9s %-9s %-9s %-9s %-9s"%("lam","enum","T_low","corr","dual","total"))
for lam in (F(9,28),F(1,3),F(7,20),F(11,30),F(2,5)):
    tl=F(2,3)-lam; corr=min(lam,tl); dual=F(9,11)-F(17,11)*lam
    print("  %-8s %-9.5f %-9.5f %-9.5f %-9.5f %-9.5f"%(lam,float(lam),float(tl),
      float(corr),float(dual),float(max(corr,dual,F(3,10)))))
print()
lam=F(11,30); P=1-2*lam
print("at lam=11/30: P = N/L^2 = N^%s = Q ;  T_low = N^(1/6+%s) = N^%s"%(P,P/2,F(1,6)+P/2))
print("   1/6 + 2/15 = %s = 3/10 : %s"%(F(1,6)+F(2,15),F(1,6)+F(2,15)==F(3,10)))
print("   mediant-line factor L*sqrt(P/N) = %s (so the device is free at this frontier)"%(lam+P/2-F(1,2)))
