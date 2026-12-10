# Keys of a block (a,B): theta_j = c_j mod 1, c_j = Taylor coeff of 2 sqrt(N a (B+t)) at t^j.
# Cell size in coordinate j is K^-j.  "cells moved" by a move = dist(Delta c_j, Z) * K^j.
import mpmath as mp
mp.mp.dps = 60
N = mp.mpf(10)**30; a0 = B0 = 10**6; K = mp.mpf(10)**3
def c(a, B, j):  # 2 sqrt(N a) * binom(1/2, j) * B^(1/2 - j)
    return 2*mp.sqrt(N*a)*mp.binomial(mp.mpf(1)/2, j)*mp.power(B, mp.mpf(1)/2 - j)
def frac_dist(x): return abs(x - mp.nint(x))
base = [c(a0, B0, j) for j in range(1, 8)]
def cells(da, dB):
    return [float(frac_dist(c(a0+da, B0+dB, j) - base[j-1]) * K**j) for j in range(1, 8)]
print("one row down  (a+1):     ", ["%.2g" % x for x in cells(1, 0)])
print("next block    (B+K):     ", ["%.2g" % x for x in cells(0, 1000)])
print("start shift   (B+1):     ", ["%.2g" % x for x in cells(0, 1)])
# search small moves for the one that is slowest in coords 1..6
best = []
R = 150
for da in range(-R, R+1):
    for dB in range(-R, R+1):
        if da == 0 and dB == 0: continue
        x1 = frac_dist(c(a0+da, B0+dB, 1) - base[0]) * K
        if x1 > 3: continue
        x2 = frac_dist(c(a0+da, B0+dB, 2) - base[1]) * K**2
        if x2 > 30: continue
        best.append((max(cells(da, dB)[:6]), da, dB))
best.sort()
print("moves |da|,|dB|<=%d passing coarse filter:" % R, len(best))
for m, da, dB in best[:5]:
    print("  da=%d dB=%d  cells moved per coord:" % (da, dB), ["%.2g" % x for x in cells(da, dB)[:6]])
