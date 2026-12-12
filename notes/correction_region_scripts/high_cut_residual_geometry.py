"""R2 audit: what region does the low-m_tree truncation actually cut?

Runs the validated `sladkey_model` transcription with the low-m truncation of
`4-15_spine_length_charge.md` section 7 (retain a child iff its new smaller
product m = min(p,q) is at most P; the smaller-product child is always
retained; a root s is retained iff m(root_s) <= P), and classifies every cut
child by
  - type: 'root' (a whole root subtree never entered) or 'offspine',
  - the x-extent of its region under the node chart x = b2*t - b1*s,
  - the lattice mass  #{(x,y) : x in the node's x-range, xy <= n}  (upper proxy).

The claim under test: the union of the cut ROOT subtrees is exactly the column
range x in (x_min, ~sqrt(n/P)], i.e. the low-column block x <= Y with
P = n/Y^2, and the off-spine cut children live at x > Y.
"""
from math import isqrt
import sladkey_model as M


def xrange_of(N):
    """[min x, max x] over the node's integer region u in [1,w], v in [1,h]."""
    f = N.f
    lo = f.b2 * (1 + N.c1) - f.b1 * (N.h + N.c2)
    hi = f.b2 * (N.w + N.c1) - f.b1 * (1 + N.c2)
    return lo, hi


def run(n, P, cap=4_000_000):
    """Return (cut_roots, cut_offspine, n_retained_nodes, n_retained_roots)."""
    cut_roots, cut_off = [], []
    stack = []
    n_roots = 0
    for a1, N in M.roots(n):
        n_roots += 1
        m_root = min(N.f.p, N.f.q)
        if m_root <= P:
            stack.append(N)
        else:
            cut_roots.append((a1, m_root, N.f.D, xrange_of(N)))
    n_retained_roots = len(stack)
    seen = 0
    while stack:
        N = stack.pop()
        seen += 1
        if seen > cap:
            raise RuntimeError("cap hit")
        r = M.step(n, N)
        if r[0] != 'branch':
            continue
        _, Mi, u4, v4, v5, L, R = r
        for C in (L, R):
            mC = min(C.f.p, C.f.q)
            if mC <= P:
                stack.append(C)
            else:
                cut_off.append((mC, C.f.D, xrange_of(C)))
    return cut_roots, cut_off, seen, n_retained_roots, n_roots


def hyper_mass(n, lo, hi):
    """#{(x,y): lo <= x <= hi, 1 <= y, xy <= n} -- only used on narrow ranges."""
    lo = max(lo, 1)
    if hi < lo:
        return 0
    return sum(n // x for x in range(lo, hi + 1))


if __name__ == "__main__":
    print("%-12s %-7s %-8s %-10s %-9s %-10s" % (
        "n", "P", "#roots", "#cut roots", "#cut off", "retained"))
    for n in (10**8, 10**9, 10**10, 10**11):
        P = max(1, round(n ** 0.2))
        cr, co, seen, nret_roots, nroots = run(n, P)
        print("%-12d %-7d %-8d %-10d %-9d %-10d" % (
            n, P, nroots, len(cr), len(co), seen))

        Y = isqrt(n // P) if P else 0
        xmin = min(M.isqrt(n), max(1, (lambda: (lambda c: c)(0))() or 1))
        # x-extent of the cut root block
        if cr:
            lo = min(x[3][0] for x in cr)
            hi = max(x[3][1] for x in cr)
            print("      cut-root x-extent      [%d, %d]   sqrt(n/P)=%d  "
                  "ratio hi/sqrt(n/P)=%.3f" % (lo, hi, Y, hi / Y))
        if co:
            lo2 = min(x[2][0] for x in co)
            hi2 = max(x[2][1] for x in co)
            print("      off-spine x-extent     [%d, %d]   "
                  "min over cut-offspine of m=%d  max D=%d"
                  % (lo2, hi2, min(x[0] for x in co), max(x[1] for x in co)))
            print("      off-spine all above sqrt(n/P)? %s"
                  % all(x[2][0] >= Y for x in co))
        # mass comparison: total lattice mass of the half region vs cut-root block
        xr = isqrt(n)
        tot = sum(n // x for x in range(1, xr + 1))
        blk = hyper_mass(n, 1, min(Y, xr))
        print("      mass of columns x<=sqrt(n/P): %d / %d = %.4f of half-region"
              % (blk, tot, blk / tot))
        print()
