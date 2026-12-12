"""R2 audit, part 2: the dual mode count on each side of the m_tree frontier,
and the work the truncation actually hands over.

The compact-bump dual is the B-process dual of the oscillatory part of
  R_A,Y(r) = sum_{a <= Y} a * B2({r/a})-type column sum,
i.e. of  sum_a a*e(h r / a).  Its stationary modes are the integers
  k = h*r/a^2,   a* = sqrt(h r / k),
so the number of modes contributed by a column block [a_lo, a_hi] is
  |h r / a_lo^2 - h r / a_hi^2|.

Measured here for the two blocks the m_tree frontier separates:
  CUT (high side):      a in (x_min, x_P],   x_P = sqrt(r/P)
  RETAINED (low side):  a in (x_P, sqrt(r)]

and, as a cost control, the node count the UNTRUNCATED recursion spends on
exactly the cut block, against the x_P - x_min cost of enumerating it.
"""
from math import isqrt
import sladkey_model as M


def untruncated_nodes(n, P, cap=20_000_000):
    """Nodes the full recursion spends inside the subtrees the truncation cuts
    (the roots with m(root) > P), and inside the retained roots."""
    cut_nodes = ret_nodes = 0
    for a1, N in M.roots(n):
        m_root = min(N.f.p, N.f.q)
        is_cut = m_root > P
        stack = [N]
        c = 0
        while stack:
            Nd = stack.pop()
            c += 1
            if c > cap:
                raise RuntimeError("cap")
            r = M.step(n, Nd)
            if r[0] == 'branch':
                stack.append(r[5]); stack.append(r[6])
        if is_cut:
            cut_nodes += c
        else:
            ret_nodes += c
    return cut_nodes, ret_nodes


def truncated_nodes(n, P, cap=20_000_000):
    seen = 0
    stack = [N for _, N in M.roots(n) if min(N.f.p, N.f.q) <= P]
    while stack:
        Nd = stack.pop()
        seen += 1
        if seen > cap:
            raise RuntimeError("cap")
        r = M.step(n, Nd)
        if r[0] != 'branch':
            continue
        for C in (r[5], r[6]):
            if min(C.f.p, C.f.q) <= P:
                stack.append(C)
    return seen


if __name__ == "__main__":
    print("%-13s %-6s %-8s %-8s %-9s | %-11s %-11s | %-9s" % (
        "n", "P", "x_min", "x_P", "sqrt(n)",
        "modes cut", "modes ret", "P"))
    for n in (10**8, 10**9, 10**10, 10**11, 10**12):
        P = max(1, round(n ** 0.2))
        xP = isqrt(n // P)
        xs = isqrt(n)
        cr = 1
        while cr ** 3 < 2 * n:
            cr += 1
        xmin = min(cr, xs)
        # h = 1 dual mode counts (stationary k = n/a^2 over each block)
        modes_cut = n // (xmin * xmin) - n // (xP * xP)
        modes_ret = n // (xP * xP) - n // (xs * xs)
        print("%-13d %-6d %-8d %-8d %-9d | %-11d %-11d | %-9d" % (
            n, P, xmin, xP, xs, modes_cut, modes_ret, P))

    print()
    print("Work handed over by the truncation (node counts vs enumeration):")
    print("%-13s %-6s %-11s %-11s %-11s %-11s %-11s" % (
        "n", "P", "full tree", "trunc tree", "cut subtrees", "x_P - x_min",
        "trunc+enum"))
    for n in (10**8, 10**9, 10**10, 10**11):
        P = max(1, round(n ** 0.2))
        xP = isqrt(n // P)
        cr = 1
        while cr ** 3 < 2 * n:
            cr += 1
        xmin = min(cr, isqrt(n))
        cutn, retn = untruncated_nodes(n, P)
        tn = truncated_nodes(n, P)
        print("%-13d %-6d %-11d %-11d %-11d %-11d %-11d" % (
            n, P, cutn + retn, tn, cutn, xP - xmin, tn + (xP - xmin)))
