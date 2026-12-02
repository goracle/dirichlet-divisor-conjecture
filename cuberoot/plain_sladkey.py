#!/usr/bin/env python3
"""Plain (unweighted) Sladkey algorithm for D(n) = sum_{k<=n} tau(k).

Transcribed from Algorithm 1 of Sladkey, arXiv 1206.3369, with the same
exact-integer conventions and the same fallback guards as
``weighted_sladkey.py`` / ``Sladkey/Recursion.lean`` (u4Left, u4Right,
nonposV, degenerateChild).  All weights are 1.

Instrumentation (``Trace``): every SR node is recorded with its depth, kind,
Farey pair, offsets, box size, the top-level root index s (= a2 of the
top-level iteration) and the xy-column interval it covers.  This is what the
Polymath comparison experiment consumes.
"""
from __future__ import annotations
import sys
from dataclasses import dataclass, field
from math import isqrt

sys.setrecursionlimit(100000)


def ceil_cuberoot(m: int) -> int:
    lo, hi = 0, 1
    while hi ** 3 < m:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if mid ** 3 >= m:
            hi = mid
        else:
            lo = mid + 1
    return lo


def floor_lin_minus_sqrt(A: int, disc: int, den: int) -> int:
    """Exact floor((A - sqrt(disc))/den), disc >= 0, den > 0."""
    r = isqrt(disc)
    q, rem = divmod(A - r, den)
    if r * r != disc and rem == 0:
        q -= 1
    return q


def tri(i: int) -> int:
    return i * (i + 1) // 2


@dataclass
class Node:
    s: int            # top-level root index (a2 of the top-level iteration)
    depth: int
    kind: str         # 'branch' | 'terminal' | 'fallback:<reason>' | 'empty'
    w: int
    h: int
    a1: int
    b1: int
    a2: int
    b2: int
    c1: int
    c2: int
    work: int
    x_lo: int         # xy column interval covered by the box
    x_hi: int


@dataclass
class Trace:
    nodes: list = field(default_factory=list)
    top_regions: int = 0
    s1_terms: int = 0
    s3_terms: int = 0
    record: bool = True


class PlainSladkey:
    def __init__(self, n: int, C1: int = 1, C2: int = 10, record: bool = True):
        assert n >= 1
        self.n, self.C1, self.C2 = n, C1, C2
        self.trace = Trace(record=record)
        self.nodes_count = 0
        self.leaf_work = 0
        self.fallbacks = 0

    # -- hyperbola in uv coordinates -------------------------------------
    def H(self, u, v, a1, b1, c1, a2, b2, c2):
        return (b2 * (u + c1) - b1 * (v + c2)) * (a1 * (v + c2) - a2 * (u + c1))

    def Vfloor(self, u, a1, b1, c1, a2, b2, c2):
        t = u + c1
        return floor_lin_minus_sqrt((a1 * b2 + b1 * a2) * t,
                                    t * t - 4 * a1 * b1 * self.n,
                                    2 * a1 * b1) - c2

    def Ufloor(self, v, a1, b1, c1, a2, b2, c2):
        s = v + c2
        return floor_lin_minus_sqrt((a1 * b2 + b1 * a2) * s,
                                    s * s - 4 * a2 * b2 * self.n,
                                    2 * a2 * b2) - c1

    def _terminal_cols(self, w, *p):
        return sum(self.Vfloor(u, *p) for u in range(1, w + 1))

    def _terminal_rows(self, h, *p):
        return sum(self.Ufloor(v, *p) for v in range(1, h + 1))

    # -- recording ---------------------------------------------------------
    def _rec(self, s, depth, kind, w, h, a1, b1, c1, a2, b2, c2, work):
        self.nodes_count += 1
        if kind.startswith('fallback'):
            self.fallbacks += 1
        if not kind == 'branch':
            self.leaf_work += work
        if self.trace.record:
            x_lo = b2 * c1 - b1 * (h + c2)
            x_hi = b2 * (w + c1) - b1 * c2
            self.trace.nodes.append(Node(s, depth, kind, w, h, a1, b1, a2, b2,
                                         c1, c2, work, x_lo, x_hi))

    # -- region recursion (SR) ---------------------------------------------
    def SR(self, s, w, h, a1, b1, c1, a2, b2, c2, depth=0):
        n, C2 = self.n, self.C2
        if w <= 0 or h <= 0:
            self._rec(s, depth, 'empty', w, h, a1, b1, c1, a2, b2, c2, 0)
            return 0
        tot = 0
        w0, h0, c10, c20 = w, h, c1, c2
        if self.H(w, 1, a1, b1, c1, a2, b2, c2) <= n:
            tot += w
            c2 += 1
            h -= 1
        if h == 0:
            self._rec(s, depth, 'empty', w0, h0, a1, b1, c10, a2, b2, c20, 1)
            return tot
        if self.H(1, h, a1, b1, c1, a2, b2, c2) <= n:
            tot += h
            c1 += 1
            w -= 1
        if w == 0 or h == 0:
            self._rec(s, depth, 'empty', w0, h0, a1, b1, c10, a2, b2, c20, 2)
            return tot
        p = (a1, b1, c1, a2, b2, c2)
        if w <= C2:
            self._rec(s, depth, 'terminal', w, h, a1, b1, c1, a2, b2, c2, 1 + w)
            return tot + self._terminal_cols(w, *p)
        if h <= C2:
            self._rec(s, depth, 'terminal', w, h, a1, b1, c1, a2, b2, c2, 1 + h)
            return tot + self._terminal_rows(h, *p)

        def fb(reason):
            self._rec(s, depth, 'fallback:' + reason, w, h, a1, b1, c1, a2, b2,
                      c2, 1 + min(w, h))
            if w <= h:
                return tot + self._terminal_cols(w, *p)
            return tot + self._terminal_rows(h, *p)

        a3, b3 = a1 + a2, b1 + b2
        K = a1 * b2 + b1 * a2
        tc = K + 2 * a1 * b1
        u4 = isqrt((tc * tc * n) // (a3 * b3)) - c1
        if u4 <= 0:
            return fb('u4Left')
        if u4 >= w:
            return fb('u4Right')
        v4 = self.Vfloor(u4, *p)
        u5 = u4 + 1
        v5 = self.Vfloor(u5, *p)
        if v4 <= 0 or v5 <= 0:
            return fb('nonposV')
        v6 = u4 + v4
        u7 = u5 + v5
        if u7 >= w or v6 >= h:
            return fb('degenerateChild')
        # polygon N (eq. 45)
        SN = tri(v6 - 1) - tri(v6 - u5) + tri(u7 - u5)
        tot += SN
        self._rec(s, depth, 'branch', w, h, a1, b1, c1, a2, b2, c2, 1)
        tot += self.SR(s, u4, h - v6, a1, b1, c1, a3, b3, c1 + c2 + v6, depth + 1)
        tot += self.SR(s, w - u7, v5, a3, b3, c1 + c2 + u7, a2, b2, c2, depth + 1)
        return tot

    # -- top level (Algorithm 1) ------------------------------------------
    def D(self):
        n = self.n
        xmax = isqrt(n)
        ymin = n // xmax
        xmin = min(self.C1 * ceil_cuberoot(2 * n), xmax)
        s4 = 0
        a2, x2, y2 = 1, xmax, ymin
        c2 = a2 * x2 + y2
        while True:
            a1 = a2 + 1
            x4 = isqrt(n // a1)
            if x4 < xmin or x4 == 0:
                break
            y4 = n // x4
            c4 = a1 * x4 + y4
            x5 = x4 + 1
            y5 = n // x5
            c5 = a1 * x5 + y5
            SM = tri(c4 - c2 - xmin) - tri(c4 - c2 - x5) + tri(c5 - c2 - x5)
            SR = self.SR(a2, a1 * x2 + y2 - c5, a2 * x5 + y5 - c2,
                         a1, 1, c5, a2, 1, c2)
            s4 += SM + SR
            self.trace.top_regions += 1
            a2, x2, y2, c2 = a1, x4, y4, c4
        S1 = sum(n // x for x in range(1, xmin))
        S2 = (xmax - xmin + 1) * ymin + tri(xmax - xmin)
        S3 = sum(n // x - (a2 * (x2 - x) + y2) for x in range(xmin, x2))
        self.trace.s1_terms = xmin - 1
        self.trace.s3_terms = max(0, x2 - xmin)
        s = S1 + S2 + S3 + s4
        return 2 * s - xmax * xmax


def D_brute(n: int) -> int:
    r = isqrt(n)
    return 2 * sum(n // k for k in range(1, r + 1)) - r * r


if __name__ == '__main__':
    import random
    bad = 0
    for n in list(range(1, 3000)) + [random.randrange(10**4, 10**9) for _ in range(300)] \
            + [random.randrange(10**9, 10**12) for _ in range(40)]:
        got = PlainSladkey(n, record=False).D()
        exp = D_brute(n)
        if got != exp:
            bad += 1
            if bad <= 10:
                print('MISMATCH', n, got, exp)
    print('mismatches:', bad)
