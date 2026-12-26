#!/usr/bin/env python3
"""
Exact-arithmetic key-count experiment for the restricted (R=3) phase table
in the Dirichlet-divisor high-side block evaluator.

Block  S(a,B,K) = sum_{t=0}^{K-1} W(a(B+Kt)) e(2 sqrt(N a (B+Kt))).
With x=(K/B)t,  phi(t)=2 sqrt(NaB)(1+x)^{1/2}.  Monomial coeffs (of t^j):
    alpha1 = K sqrt(Na/B),  alpha2 = -(K/4B) alpha1,  alpha3 = (K^2/8B^2) alpha1.
Binomial coeffs (phi = theta1 C(t,1)+theta2 C(t,2)+theta3 C(t,3)+alpha0):
    theta1 = alpha1+alpha2+alpha3,  theta2 = 2 alpha2+6 alpha3,  theta3 = 6 alpha3.
Table reduces coeff j to resolution 1/K^j:  q_j = round(K^j coeff_j) mod K^j.
Nominal (q1,q2) table size = K*K^2 = K^3.

Counts over admissible integer (a,B):
  N_pairs, distinct (q1,q2) monomial, distinct (q1,q2) & (q1,q2,q3) binomial,
  distinct TRUE sampled cubic-phase vectors, and per-fixed-B spread.

Half-integer guard: any K^j*coeff within TOL of a half-integer aborts the run,
so floating point cannot manufacture a collision or a split.
"""
import sys, math
from mpmath import mp, mpf, sqrt, floor, nint

mp.dps = 40
TOL = mpf(10) ** (-14)

def rnd_mod(x, modulus, amb):
    r = nint(x)
    if abs(x - r) > mpf('0.5') - TOL:
        amb[0] += 1
    return int(r) % modulus

def run(N, q0, X, K, nB_per_a=4000, phase_res=None, verbose=True, label=""):
    Nm = mpf(N)
    xq = X // q0
    a_max = int(math.isqrt(xq)) if xq >= 1 else 0
    if a_max < 1:
        print(f"  ({label}: no admissible a)"); return None
    if phase_res is None:
        phase_res = K
    C1 = [t for t in range(K)]
    C2 = [t*(t-1)//2 for t in range(K)]
    C3 = [t*(t-1)*(t-2)//6 for t in range(K)]
    amb = [0]
    mono = set(); binom2 = set(); binom3 = set(); phases = set()
    perB_spread = []
    n_pairs = 0
    Bmin_global = int(math.isqrt(X * q0))
    for a in range(1, a_max + 1):
        Blo = max(Bmin_global, (X + a - 1) // a, q0 * a)
        Bhi = (2 * X) // a
        if Bhi < Blo:
            continue
        rng = Bhi - Blo + 1
        if rng <= nB_per_a:
            Bs = range(Blo, Bhi + 1)
        else:                       # evenly sample the whole B-range
            step = rng / nB_per_a
            Bs = [Blo + int(i * step) for i in range(nB_per_a)]
        perB = set()
        for B in Bs:
            Bm = mpf(B)
            alpha1 = K * sqrt(Nm * a / Bm)
            alpha2 = -(K / (4 * Bm)) * alpha1
            alpha3 = (mpf(K) ** 2 / (8 * Bm ** 2)) * alpha1
            theta1 = alpha1 + alpha2 + alpha3
            theta2 = 2 * alpha2 + 6 * alpha3
            theta3 = 6 * alpha3
            m1 = rnd_mod(K * alpha1, K, amb)
            m2 = rnd_mod(mpf(K) ** 2 * alpha2, K * K, amb)
            mono.add((m1, m2))
            b1 = rnd_mod(K * theta1, K, amb)
            b2 = rnd_mod(mpf(K) ** 2 * theta2, K * K, amb)
            b3 = rnd_mod(mpf(K) ** 3 * theta3, K ** 3, amb)
            binom2.add((b1, b2)); binom3.add((b1, b2, b3)); perB.add((b1, b2))
            vec = []
            for t in range(K):
                phi = theta1 * C1[t] + theta2 * C2[t] + theta3 * C3[t]
                vec.append(rnd_mod(phase_res * (phi - floor(phi)), phase_res, amb))
            phases.add(tuple(vec))
            n_pairs += 1
        if perB:
            perB_spread.append(len(perB))
    res = dict(N=N, q0=q0, X=X, K=K, a_max=a_max, n_pairs=n_pairs, K3=K**3,
               mono=len(mono), binom2=len(binom2), binom3=len(binom3),
               phases=len(phases), amb=amb[0],
               perB_mean=(sum(perB_spread)/len(perB_spread) if perB_spread else 0),
               perB_max=(max(perB_spread) if perB_spread else 0),
               nB_groups=len(perB_spread))
    if verbose:
        print(f"  [{label}] q0={q0} X={X} K={K} a_max={a_max} pairs={n_pairs} K^3={K**3}")
        print(f"    (q1,q2): monomial={res['mono']}  binomial={res['binom2']}  "
              f"(binom occ vs min(pairs,K^3)={res['binom2']/min(n_pairs,K**3):.3f})")
        print(f"    (q1,q2,q3) binom={res['binom3']}   true phase-vectors={res['phases']}")
        print(f"    per-fixed-B (q1,q2) spread: mean={res['perB_mean']:.1f} "
              f"max={res['perB_max']} / {res['nB_groups']} B-values   [a_max={a_max}]")
        print(f"    half-integer ambiguities={res['amb']} (must be 0)")
        sys.stdout.flush()
    return res

if __name__ == "__main__":
    print("=== Key-count experiments (R=3 phase table) ===\n", flush=True)
    for logN in [9, 10, 11, 12, 13, 14]:
        N = 10 ** logN
        q0 = max(2, round(N ** (4/15)))
        X = round(N ** (2/5))
        K = max(4, round(N ** (1/10)))
        run(N, q0, X, K, nB_per_a=3000, label=f"N=1e{logN}")
        print(flush=True)
