#!/usr/bin/env python3
"""
Exponent model for Li's N^{9/28} scheme, per-(shell,row) adaptive K and R.
All quantities are exponents of N (log_N). Rebuilt from the handoff formulas,
NOT from the original /tmp/lp.py. Sanity target: baseline h* ~= 9/28 = 0.32143.

Model (assumptions, check against the paper):
  shell X=N^x, dual length M=N^(1-2h), shells x in (0, 1-2h]
  row a=X^s (0<=s<=x/2), B=X/a, block length K=N^k, order R
  alpha_j = sqrt(N) a^(1/2) B^(1/2-j) K^j
  curvature:  alpha_{R+1} <= 1   (tail absorbed)
  blocks per dyadic a-range: X/K
  table keys: K^{1+..+(R-1)} * (1 + C_X K^R), C_X = min(1, sqrt(N) X^(-3/2))
  shell cost = max(blocks, table); shells may instead be done directly (cost x)
  rows share tables -> shell cost = max over rows (optimistic, as in handoff)
Usage: python3 lp.py
"""
import sys
import numpy as np

KS = np.linspace(0.0, 0.2, 2001)       # candidate k exponents
RS = (2, 3, 4, 5, 6)
SS_N = 11                               # rows sampled per shell

def row_cost(x, s, allowed_R=RS):
    """best (cost, k, R) for shell x, row s, over k and R."""
    cX = min(0.0, 0.5 - 1.5 * x)
    best = (np.inf, None, None)
    for R in allowed_R:
        j = R + 1
        # curvature: 1/2 + s/2 + (1/2-j)(x-s) + j k <= 0
        kcap = -(0.5 + s / 2 + (0.5 - j) * (x - s)) / j
        k = KS[KS <= kcap + 1e-12]
        if k.size == 0:
            continue
        blocks = x - k
        keys = k * (R - 1) * R / 2 + np.maximum(0.0, cX + R * k)
        keys = np.maximum(keys, k * (R - 1) * R / 2)
        cost = np.maximum(blocks, keys)
        i = int(np.argmin(cost))
        if cost[i] < best[0]:
            best = (float(cost[i]), float(k[i]), R)
    return best

def shell_cost(x, allowed_R=RS):
    ss = np.linspace(0.0, x / 2, SS_N)
    tabled = max(row_cost(x, s, allowed_R)[0] for s in ss)
    return min(x, tabled)               # direct evaluation costs x

def dual_cost(h, allowed_R=RS, nx=120):
    xmax = 1 - 2 * h
    xs = np.linspace(0.02, xmax, nx)
    return max(shell_cost(x, allowed_R) for x in xs)

def solve(allowed_R=RS, extra=None):
    lo, hi = 0.25, 0.40
    for _ in range(30):
        h = (lo + hi) / 2
        c = dual_cost(h, allowed_R)
        if extra is not None:
            c = max(c, extra)
        if c <= h:
            hi = h
        else:
            lo = h
    return hi

def paper_terms(h):
    """Theorem 11 / eq. (16) of Li, as exponents of N, with M = N^(1-2h)."""
    M = 1 - 2 * h
    return {
        "N^(1/22) M^(17/22)  (tables + blocks)": 1 / 22 + 17 / 22 * M,
        "N^(10/33)           (C_X=1 shells)   ": 10 / 33,
        "N^(1/10) M^(3/5)    (curvature)      ": 1 / 10 + 3 / 5 * M,
        "N^(1/4)             (direct summands)": 1 / 4,
        "M^(1/2)             (diagonal/rows)  ": M / 2,
        "H                   (smoothing)      ": h,
    }

if __name__ == "__main__":
    print("baseline h* (R in 2..6):", round(solve(), 5), " target 9/28 =", round(9 / 28, 5))
    print("R<=3 only:", round(solve((2, 3)), 5), " expect ~1/3")
    print("R<=4 only:", round(solve((2, 3, 4)), 5), " expect ~9/28")
    for label, h in (("paper h = 9/28", 9 / 28), ("model h*", solve())):
        print(f"\nTheorem 11 terms at {label} (h = {h:.5f}); max should equal h:")
        for k, v in paper_terms(h).items():
            print(f"  {k} {v:.5f}")
        print(f"  model dual_cost(h) = {dual_cost(h):.5f}")
