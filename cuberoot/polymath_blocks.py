#!/usr/bin/env python3
"""Polymath section 2.1 (Tao-Croot-Helfgott, arXiv 1009.3956) for
S(x) = sum_{n <= sqrt x} floor(x/n), implemented exactly in integers.

Structure (paper, section 2.1):
  * n < T = 100 x^(1/3): summed termwise.
  * dyadic ranges [A, 2A) up to sqrt x, with Q = A / x^(1/3).
  * at block start n0: convergent a/q of x/n0^2 with the largest q <= Q
    (Dirichlet: |x/n0^2 - a/q| < 1/(qQ)).
  * block = k sub-blocks of width q, k = floor(Q/q).  On sub-block l, with
    n = n0 + l q + r, 0 <= r < q:  floor(x/n) = floor(x/n0 - a l - a r/q)
    for all but O(1) values of r.

Exact closed form used here (the paper leaves the integer-part bookkeeping
implicit): since gcd(a,q)=1, writing a r = i_r + q j_r with i_r a permutation
of 0..q-1,
    sum_{r<q} floor(y - a r/q) = sum_{i<q} floor(y - i/q) - sum_r j_r
                               = floor(q y) - q + 1 - (a-1)(q-1)/2
(Hermite's identity, and the classical floor sum sum_{r<q} floor(a r/q) =
(a-1)(q-1)/2 for coprime a,q), with y = x/n0 - a l, so floor(q y) =
floor(q x / n0) - a l q.

Instrumentation counts blocks, sub-blocks, Euclid steps used to find the
convergent, and the exceptional r (those where the model floor differs from the
true floor).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from math import isqrt, gcd


def icbrt(m: int) -> int:
    lo, hi = 0, 1
    while hi ** 3 <= m:
        hi *= 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** 3 <= m:
            lo = mid
        else:
            hi = mid - 1
    return lo


def convergent_le(num: int, den: int, Q: int):
    """Largest-denominator convergent a/q of num/den with q <= Q.
    Returns (a, q, euclid_steps)."""
    p_prev, q_prev = 1, 0
    a0, rem = divmod(num, den)
    p, q = a0, 1
    steps = 1
    n_, d_ = den, rem
    while d_:
        c, r2 = divmod(n_, d_)
        p_new, q_new = c * p + p_prev, c * q + q_prev
        steps += 1
        if q_new > Q:
            break
        p_prev, q_prev, p, q = p, q, p_new, q_new
        n_, d_ = d_, r2
    return p, q, steps


@dataclass
class Block:
    A: int
    n0: int
    a: int
    q: int
    k: int
    width: int
    euclid: int
    exceptions: int


@dataclass
class PolyStats:
    termwise: int = 0
    blocks: list = field(default_factory=list)
    subblocks: int = 0
    exceptions: int = 0
    max_exc_per_sub: int = 0
    euclid_steps: int = 0
    tail_terms: int = 0           # truncated sub-blocks done termwise
    per_dyadic: dict = field(default_factory=dict)   # A -> [blocks, subblocks, euclid]
    verified: bool = True


def polymath_S(x: int, verify: bool = True, c100: int = 100):
    """Return (S, stats).  S = sum_{n<=isqrt(x)} floor(x/n)."""
    r = isqrt(x)
    t = icbrt(x)
    T = min(c100 * t, r + 1)
    st = PolyStats()
    S = 0
    for n in range(1, T):
        S += x // n
    st.termwise = max(0, T - 1)
    A = T
    while A <= r:
        end = min(2 * A, r + 1)
        Q = max(1, A // max(1, t))
        n0 = A
        d = st.per_dyadic.setdefault(A, [0, 0, 0])
        while n0 < end:
            a, q, steps = convergent_le(x, n0 * n0, Q)
            k = max(1, Q // q)
            blk_exc = 0
            nb = 0
            X0 = (x * q) // n0
            for l in range(k):
                m = n0 + l * q
                if m + q > end:
                    # truncated: sum the remaining terms of the range directly
                    for nn in range(m, end):
                        S += x // nn
                    st.tail_terms += end - m
                    break
                model = (X0 - a * l * q) - q + 1 - ((a - 1) * (q - 1)) // 2
                # exceptions: model floor vs true floor, per r
                corr = 0
                exc = 0
                sumg = 0
                for rr in range(q):
                    nn = m + rr
                    true_v = x // nn
                    g = (x * q - a * (l * q + rr) * n0) // (n0 * q)
                    sumg += g
                    if true_v != g:
                        corr += true_v - g
                        exc += 1
                if sumg != model:
                    st.verified = False
                S += model + corr
                nb += 1
                blk_exc += exc
                st.max_exc_per_sub = max(st.max_exc_per_sub, exc)
            else:
                pass
            width = min(k * q, end - n0)
            st.blocks.append(Block(A, n0, a, q, k, width, steps, blk_exc))
            st.subblocks += nb
            st.exceptions += blk_exc
            st.euclid_steps += steps
            d[0] += 1
            d[1] += nb
            d[2] += steps
            n0 += max(width, 1)
        A *= 2
    return S, st


def S_brute(x: int) -> int:
    return sum(x // n for n in range(1, isqrt(x) + 1))


if __name__ == '__main__':
    import random
    bad = 0
    for c in (2, 4, 8, 100):
        bad = 0
        nblk = 0
        mx = 0
        for x in [random.randrange(10**6, 10**9) for _ in range(30)] + \
                 [random.randrange(10**9, 10**12) for _ in range(5)] + [10**13 + 7]:
            S, st = polymath_S(x, c100=c)
            nblk += len(st.blocks)
            mx = max(mx, st.max_exc_per_sub)
            if S != S_brute(x) or not st.verified:
                bad += 1
                print('MISMATCH', c, x, st.verified)
        print(f'c={c}: mismatches={bad} blocks_seen={nblk} max_exceptions_per_subblock={mx}')
