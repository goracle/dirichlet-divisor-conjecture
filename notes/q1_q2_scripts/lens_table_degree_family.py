from fractions import Fraction as F
print("degree-d Li table family:  e_d = d(d+1)/2+1, alpha_d = 1/(2e_d), beta_d = 1-(d+1)/(2e_d)")
print("sub-9/28 iff alpha+5beta/14 < 9/28  iff  e_d < 5d-9  iff  (d-4)(d-5) < 0")
print("  %-3s %-6s %-8s %-9s %-12s %-10s %s"%("d","e_d","alpha","beta","a+5b/14","balanced","verdict"))
for d in range(2,9):
    e=F(d*(d+1),2)+1; al=F(1,2*e); be=1-F(d+1,2*e)
    crit=al+F(5,14)*be; bal=(al+be)/(1+2*be)
    print("  %-3d %-6s %-8s %-9s %-12.6f %-10.6f %s"%(d,e,al,be,float(crit),float(bal),
      "EQUAL 9/28" if crit==F(9,28) else ("SUB-9/28" if crit<F(9,28) else "above")))
print()
print("table-cost lever ceiling: alpha->0 at beta=13/16 gives 13/42 = %.6f"%float(F(13,42)))
print("  gain = 9/28 - 13/42 = %s ; 3/10 = 0.3 stays out of reach"%(F(9,28)-F(13,42)))
