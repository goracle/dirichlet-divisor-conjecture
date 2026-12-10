"""Li-style table cost with Taylor degree d (exponents of N).

Shell X = N^x, diagonal band (a ~ b ~ sqrt X, the worst band), block length K = N^k.
Coefficient j of the block phase, scaled by K^j:  A_j = sqrt(N) X^{(1-j)/2} K^j,
exponent a_j = 1/2 + (1-j) x/2 + j k.
Key choices for coordinate j: min(K^j, 1 + A_j)  (residue mod K^j, capped by range).
Table cost  T = sum_{j<=d} min(j k, max(0, a_j));   queries  Q = x - k;
validity: residual a_{d+1} <= 0.   Shell cost = min_k max(T, Q).
Full algorithm: max over shells x <= m of shell cost, balanced against L = (1-m)/2.
"""
import numpy as np
from fractions import Fraction as F

def a(j, x, k): return 0.5 + (1 - j) * x / 2 + j * k

def shell(x, d, ideal=False):
    best = x  # direct enumeration of the shell
    for k in np.linspace(0, x / 2, 1501):
        if a(d + 1, x, k) > 1e-12: continue
        T = 0 if ideal else sum(min(j * k, max(0, a(j, x, k))) for j in range(1, d + 1))
        best = min(best, max(T, x - k))
    return best

def overall(d, ideal=False):
    best = (9.0, 0.0)
    for m in np.linspace(0.30, 0.45, 301):
        c = max(max(shell(x, d, ideal) for x in np.linspace(0.27, m, 12)), (1 - m) / 2)
        best = min(best, (c, m))
    return best

for d in range(3, 9):
    c, m = overall(d)
    ci, mi = overall(d, ideal=True)
    print(f"d={d}: Li-table exponent {c:.4f} (m={m:.4f})   "
          f"ideal polylog-per-block {ci:.4f} (m={mi:.4f}), formula (d+3)/(2(2d+3)) = {(d+3)/(2*(2*d+3)):.4f}")
