#!/usr/bin/env python3
"""
Question: at the main shell (X = M = N^(5/14), a = B = sqrt(X)), how long can a block be
(K) if the phase  phi(t) = 2 sqrt(N) a B sqrt(1 + (K/B) t)  is approximated by a degree-d
polynomial, Taylor vs Chebyshev?  Everything above degree d is the leftover V(t).

Criterion (same for both, same footing): max |V(t)| <= 32 over t in [0,1] and over the
Bernstein ellipse rho=2 (Li's bound: |V| < 32).  NOT counting integer rounding (adds ~d/2).
N = 10^84 so that N^(1/28) = 1000 exactly.

Prints K_max(d) for Taylor and Chebyshev, and log_N K_max.
Li's choice is K = 1000 (log_N K = 1/28 = 0.0357); curvature cap in handoff ~ 3981.
Needs: pip install mpmath
"""
from mpmath import mp, mpf, mpc, sqrt, binomial, cos, sin, pi, exp, log10, log

mp.dps = 150
N = mpf(10) ** 84
X = N ** (mpf(5) / 14)
a = B = sqrt(X)
C0 = 2 * sqrt(N * a * B)          # phi(t) = C0 * sqrt(1 + (K/B) t)  [2 sqrt(N a B), as in Li]

def phi(t, K):
    return C0 * sqrt(1 + (K / B) * t)

def taylor(t, K, d):
    r = mpf(K) / B
    return sum(C0 * binomial(mpf(1) / 2, j) * r ** j * t ** j for j in range(d + 1))

def cheb_nodes(d):
    n = d + 1
    xs = [cos(pi * (2 * j + 1) / (2 * n)) for j in range(n)]
    ws = [(-1) ** j * sin(pi * (2 * j + 1) / (2 * n)) for j in range(n)]
    ts = [(x + 1) / 2 for x in xs]
    return ts, ws

def cheb_eval(t, K, d, cache={}):
    key = (d, K)
    if key not in cache:
        ts, ws = cheb_nodes(d)
        cache.clear()
        cache[key] = (ts, ws, [phi(x, K) for x in ts])
    ts, ws, fs = cache[key]
    num = den = mpc(0)
    for x, w, f in zip(ts, ws, fs):
        if abs(t - x) < mpf(10) ** (-100):
            return f
        c = w / (t - x)
        num += c * f
        den += c
    return num / den

def test_points():
    pts = [mpf(i) / 40 for i in range(41)]
    for k in range(120):
        th = 2 * pi * k / 120
        z = 2 * mpc(cos(th), sin(th))
        pts.append(mpf(1) / 2 + (z + 1 / z) / 4)
    return pts

PTS = test_points()

def resid(K, d, method):
    ap = taylor if method == "taylor" else cheb_eval
    return max(abs(phi(t, K) - ap(t, K, d)) for t in PTS)

def kmax(d, method, target=32):
    lo, hi = mpf(1), mpf(10) ** 9
    for _ in range(60):
        mid = sqrt(lo * hi)
        if resid(mid, d, method) <= target:
            lo = mid
        else:
            hi = mid
    return lo

if __name__ == "__main__":
    print("d  K_max(Taylor)  K_max(Cheb)  ratio   log_N K (Taylor)  log_N K (Cheb)")
    for d in range(2, 7):
        kt, kc = kmax(d, "taylor"), kmax(d, "cheb")
        print(f"{d}  {float(kt):12.4g} {float(kc):12.4g} {float(kc/kt):7.2f}"
              f"  {float(log(kt)/log(N)):.5f}  {float(log(kc)/log(N)):.5f}")
    print("\nresidual at Li's K=1000:")
    for d in (3, 4, 5):
        print(f"  d={d}: Taylor {float(resid(mpf(1000), d, 'taylor')):.3g}"
              f"   Cheb {float(resid(mpf(1000), d, 'cheb')):.3g}")
    print("\nReference: need log_N K >= 1/28 = 0.03571 at the main shell to keep"
          " the table at K^9 and blocks at N^(9/28).")
