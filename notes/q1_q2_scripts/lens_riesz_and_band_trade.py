from fractions import Fraction as F
print("A: k-th Riesz mean dual term  N^{(2k+1)/4} (hm)^{-(2k+3)/4}; relevance threshold rises")
for k in range(1,7):
    print("   k=%d  hm <= N^%s = %.4f"%(k,F(2*k+1,2*k+3),float(F(2*k+1,2*k+3))))
print("B: band sublinearity delta -> cost 9/28 - 17 delta/28, lambda = 9/28 + 11 delta/28")
for d in (F(0),F(3,85),F(2,15)):
    print("   delta=%-6s lambda=%.5f cost=%.5f"%(d,float(F(9,28)+F(11,28)*d),float(F(9,28)-F(17,28)*d)))
