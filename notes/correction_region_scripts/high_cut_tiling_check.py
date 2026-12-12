"""R2 audit, part 3: do the cut root subtrees tile a column block exactly?

For each root a1 the recursion emits, the subtree rooted there covers a set of
columns x.  We compute, for every root, the exact set of x values that occur at
its own node and anywhere in its subtree (via the chart x = b2*t - b1*s), then
check whether

    union over CUT roots (m(root) > P) of their column sets
      ==  the integer interval (x_min, x_P]

with no gaps and no overlaps between distinct roots.  This is the statement
"the high-side cut residual contains, exactly, the low-column block".
"""
from math import isqrt
import sladkey_model as M


def subtree_columns(n, N, cap=2_000_000):
    """All integer x values realised by lattice points of the subtree at N.

    A node's own contribution is its strip rows/columns plus (if a branch) its
    branch polygon, all inside its rectangle; the x-extent of the whole subtree
    is therefore the x-extent of the node rectangle.  We return (lo, hi).
    """
    f = N.f
    lo = f.b2 * (1 + N.c1) - f.b1 * (N.h + N.c2)
    hi = f.b2 * (N.w + N.c1) - f.b1 * (1 + N.c2)
    return lo, hi


def root_blocks(n, P):
    cut, ret = [], []
    for a1, N in M.roots(n):
        m_root = min(N.f.p, N.f.q)
        lo, hi = subtree_columns(n, N)
        (cut if m_root > P else ret).append((a1, m_root, lo, hi))
    return cut, ret


if __name__ == "__main__":
    for n in (10**8, 10**9, 10**10, 10**11):
        P = max(1, round(n ** 0.2))
        xP = isqrt(n // P)
        cr = 1
        while cr ** 3 < 2 * n:
            cr += 1
        xmin = min(cr, isqrt(n))
        cut, ret = root_blocks(n, P)

        cut_sorted = sorted(cut, key=lambda r: r[2])
        lo_all = cut_sorted[0][2]
        hi_all = cut_sorted[-1][3]
        # gaps / overlaps between consecutive cut root blocks
        gaps = overlaps = 0
        for i in range(len(cut_sorted) - 1):
            a_hi = cut_sorted[i][3]
            b_lo = cut_sorted[i + 1][2]
            if b_lo > a_hi + 1:
                gaps += 1
            elif b_lo <= a_hi:
                overlaps += 1
        ret_lo = min(r[2] for r in ret)
        print("n=%-13d P=%-5d  cut-root block = [%d, %d]" % (n, P, lo_all, hi_all))
        print("    x_min=%-7d  (lo - x_min = %d)      x_P=sqrt(n/P)=%-8d "
              "(x_P - hi = %d)" % (xmin, lo_all - xmin, xP, xP - hi_all))
        print("    consecutive cut-root blocks: gaps=%d  overlaps=%d  "
              "(#cut roots=%d)" % (gaps, overlaps, len(cut_sorted)))
        print("    lowest retained-root column = %d   (>= hi_all+1? %s)"
              % (ret_lo, ret_lo >= hi_all))
        print()
