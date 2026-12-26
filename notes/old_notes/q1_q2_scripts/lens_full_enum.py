import math
"""Exact geometry-only enumeration of the lens recursion.

Replicates WeightedSladkey._sr_local's control flow (strips, terminal tests,
tangent split, degenerate-child fallbacks) without computing any weighted sums,
so the whole lens tree can be walked at large N.

For EVERY node visited -- branching, terminal, and fallback alike -- records the
Farey products
    m = min(a1*b1, a2*b2),   Mx = max(a1*b1, a2*b2),   D = (a1+a2)(b1+b2)
and the node's class.  Branching nodes are NOT treated as the charged set.
"""
from math import isqrt
from collections import Counter


def ceil_cuberoot(x):
    r = round(x ** (1 / 3))
    while r ** 3 < x:
        r += 1
    while (r - 1) ** 3 >= x:
        r -= 1
    return r


def flms(A, disc, den):
    """Exact floor((A - sqrt(disc))/den)."""
    r = isqrt(disc)
    q, rem = divmod(A - r, den)
    if r * r != disc and rem == 0:
        q -= 1
    return q


def step(n, w, h, a1, b1, c1, a2, b2, c2, C2):
    """One node.  Returns (kind, children) with children a list of 8-tuples."""
    if w <= 0 or h <= 0:
        return 'empty', []
    # full first row v=1
    t = w + c1; s = 1 + c2
    if (b2 * t - b1 * s) * (a1 * s - a2 * t) <= n:
        c2 += 1; h -= 1
    if h == 0:
        return 'row_strip', []
    # full first column u=1
    t = 1 + c1; s = h + c2
    if (b2 * t - b1 * s) * (a1 * s - a2 * t) <= n:
        c1 += 1; w -= 1
    if w == 0 or h == 0:
        return 'col_strip', []
    if w <= C2:
        return 'term_cols', []
    if h <= C2:
        return 'term_rows', []
    a3 = a1 + a2; b3 = b1 + b2
    K = a1 * b2 + b1 * a2
    tc = K + 2 * a1 * b1
    u4 = isqrt((tc * tc * n) // (a3 * b3)) - c1
    if u4 <= 0:
        return 'fb_u4_left', []
    if u4 >= w:
        return 'fb_u4_right', []
    tt = u4 + c1
    d4 = tt * tt - 4 * a1 * b1 * n
    if d4 < 0:
        return 'fb_disc', []
    v4 = flms(K * tt, d4, 2 * a1 * b1) - c2
    tt5 = u4 + 1 + c1
    d5 = tt5 * tt5 - 4 * a1 * b1 * n
    if d5 < 0:
        return 'fb_disc', []
    v5 = flms(K * tt5, d5, 2 * a1 * b1) - c2
    if v4 <= 0 or v5 <= 0:
        return 'fb_nonpos_v', []
    v6 = u4 + v4
    u7 = u4 + 1 + v5
    if u7 >= w or v6 >= h:
        return 'fb_degenerate', []
    return 'branch', [
        (u4, h - v6, a1, b1, c1, a3, b3, c1 + c2 + v6),
        (w - u7, v5, a3, b3, c1 + c2 + u7, a2, b2, c2),
    ]


def walk(n, Y, C2=10, C1=1, node_cap=None):
    """Walk every lens subtree.  Returns per-class stats."""
    x_max = isqrt(n); y_min = n // x_max
    x_min = min(C1 * ceil_cuberoot(2 * n), x_max)
    cls = Counter()                  # class -> count
    mmax = {}                        # class -> (m, node)
    allmax = (0, None)
    tail = Counter()                 # floor(log2 m) -> count, all nodes
    tail_branch = Counter()
    total = 0
    a2 = 1; x2 = x_max; y2 = y_min; c2 = a2 * x2 + y2; a1 = a2 + 1
    while True:
        x4 = isqrt(n // a1)
        if x4 <= x_min or x4 >= x_max:
            break
        y4 = n // x4; c4 = a1 * x4 + y4
        x5 = x4 + 1; y5 = n // x5; c5 = a1 * x5 + y5
        w = a1 * x2 + y2 - c5; h = a2 * x5 + y5 - c2
        if x4 > Y:
            st = [(w, h, a1, 1, c5, a2, 1, c2)]
            while st:
                nd = st.pop()
                kind, ch = step(n, *nd, C2)
                total += 1
                p1 = nd[2] * nd[3]; p2 = nd[5] * nd[6]
                m = min(p1, p2)
                cls[kind] += 1
                if m > 0:
                    tail[m.bit_length() - 1] += 1
                    if kind == 'branch':
                        tail_branch[m.bit_length() - 1] += 1
                if m > mmax.get(kind, (0, None))[0]:
                    mmax[kind] = (m, nd)
                if m > allmax[0]:
                    allmax = (m, nd, kind)
                for c in ch:
                    st.append(c)
                if node_cap and total > node_cap:
                    return cls, mmax, allmax, tail, tail_branch, total, True
        a2 = a1; x2 = x4; y2 = y4; c2 = c4; a1 += 1
    return cls, mmax, allmax, tail, tail_branch, total, False


if __name__ == '__main__':
    import sys, math
    for e in [int(a) for a in sys.argv[1:]] or [9, 11, 13]:
        n = 10 ** e
        P = round(n ** (4 / 15)); Y = round(n ** (11 / 30))
        cls, mmax, allmax, tail, tb, total, capped = walk(n, Y)
        cr = n ** (1 / 3)
        print(f"N=1e{e}  P={P}  Y={Y}  nodes={total}  capped={capped}")
        print(f"   max m over ALL nodes      = {allmax[0]}  "
              f"= {allmax[0]/cr:.4f} N^(1/3)   exp={math.log(allmax[0])/math.log(n):.5f}"
              f"   class={allmax[2]}")
        for k in sorted(mmax, key=lambda k: -mmax[k][0]):
            v = mmax[k][0]
            print(f"     {k:16s} n={cls[k]:8d}  max m={v:14d}  "
                  f"={v/cr:.4f} N^(1/3)  exp={math.log(max(v,2))/math.log(n):.5f}")


def walk_collect(n, Y, C2=10, C1=1):
    """Same walk, but tests the invariants on EVERY node."""
    x_max = isqrt(n); y_min = n // x_max
    x_min = min(C1 * ceil_cuberoot(2 * n), x_max)
    cr = n ** (1 / 3.)
    sup_min = 0.0; sup_max = 0.0; sup_L3 = 0.0; worst = None
    total = 0
    a2 = 1; x2 = x_max; y2 = y_min; c2 = a2 * x2 + y2; a1 = a2 + 1
    while True:
        x4 = isqrt(n // a1)
        if x4 <= x_min or x4 >= x_max:
            break
        y4 = n // x4; c4 = a1 * x4 + y4
        x5 = x4 + 1; y5 = n // x5; c5 = a1 * x5 + y5
        w = a1 * x2 + y2 - c5; h = a2 * x5 + y5 - c2
        if x4 > Y:
            st = [(w, h, a1, 1, c5, a2, 1, c2)]
            while st:
                nd = st.pop()
                kind, ch = step(n, *nd, C2)
                total += 1
                A1, B1, A2, B2 = nd[2], nd[3], nd[5], nd[6]
                for (A, B) in ((A1, B1), (A2, B2)):
                    pr = A * B
                    if pr / cr > sup_max:
                        sup_max = pr / cr
                    s = A / B
                    R = math.sqrt(n) * ((1 + s * s) / s) ** 1.5 / 2
                    L = math.sqrt(A * A + B * B)
                    r = L ** 3 / (2 * R)
                    if r > sup_L3:
                        sup_L3 = r; worst = (nd, kind, A, B, s)
                pmin = min(A1 * B1, A2 * B2)
                if pmin / cr > sup_min:
                    sup_min = pmin / cr
                for c in ch:
                    st.append(c)
        a2 = a1; x2 = x4; y2 = y4; c2 = c4; a1 += 1
    return sup_min, sup_max, sup_L3, worst, total
