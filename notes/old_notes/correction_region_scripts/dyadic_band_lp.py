from fractions import Fraction as F
from itertools import product

# note's scheme: theta >= eta + 1/4 (table/blocks, worst at smallest column used)
#                theta >= y - eta    (widest position band = correction width)
#                theta >= 2/3 - y    (low-side Farey forest)
# repo's scheme replaces (eta+1/4) by eBase = 3/4*(1-2*lam), lam = y - eta
def note_cost(y, eta):
    return max(eta + F(1,4), y - eta, F(2,3) - y)
def repo_cost(y, lam):
    return max(lam, F(2,3) - y, F(3,4)*(1-2*lam), 3*y - lam - F(1,2))

# brute-force grid search to confirm the closed-form optima
best = None
D = 2520
for yn in range(D//4, D//2):
    for en in range(1, D//8):
        y, eta = F(yn, D), F(en, D)
        c = note_cost(y, eta)
        if best is None or c < best[0]:
            best = (c, y, eta)
print("note scheme  optimum  theta =", best[0], "=", float(best[0]),
      " at y =", best[1], " eta =", best[2])
print("   closed form: 11/36 =", float(F(11,36)), " y=13/36 eta=1/18")
print("   lam = y-eta =", best[1]-best[2])

best2 = None
for yn in range(D//4, D//2):
    for ln in range(D//8, D//2):
        y, lam = F(yn, D), F(ln, D)
        c = repo_cost(y, lam)
        if best2 is None or c < best2[0]:
            best2 = (c, y, lam)
print("repo scheme  optimum  theta =", best2[0], "=", float(best2[0]),
      " at y =", best2[1], " lam =", best2[2])

print()
for name, v in (("Li 9/28", F(9,28)), ("note as written 37/120", F(37,120)),
                ("note re-optimized 11/36", F(11,36)), ("repo target 3/10", F(3,10))):
    print("  %-26s %s  = %.6f" % (name, v, float(v)))
print()
print("gain over Li, note as written :", F(9,28)-F(37,120), "=", float(F(9,28)-F(37,120)))
print("gain over Li, re-optimized    :", F(9,28)-F(11,36), "=", float(F(9,28)-F(11,36)))
print()
# eBase vs eTable at both optima
for (y, lam, tag) in ((F(11,30), F(3,10), "repo optimum"), (F(13,36), F(11,36), "note optimum")):
    eta = y - lam
    print("%-14s y=%-7s lam=%-7s  eTable=%s (%.5f)  eBase=%s (%.5f)  eBase<=eTable? %s"
          % (tag, y, lam, eta+F(1,4), float(eta+F(1,4)),
             F(3,4)*(1-2*lam), float(F(3,4)*(1-2*lam)), F(3,4)*(1-2*lam) <= eta+F(1,4)))
# validity: cubic remainder needs eta < 1/12 ; smallest tabled column x0 = theta
print()
print("eta = 1/18 =", float(F(1,18)), " < 1/12 =", float(F(1,12)), "->", F(1,18) < F(1,12))
print("H*N^{1/4} = N^{1/18+1/4} = N^{%s} ; theta = 11/36 = %s  (equal? %s)"
      % (F(1,18)+F(1,4), F(11,36), F(1,18)+F(1,4) == F(11,36)))
