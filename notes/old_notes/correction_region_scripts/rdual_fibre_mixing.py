"""R2 audit, part 4: the regrouped dual variable r_dual = h*m cannot see the
m_tree cut.

By Lemma 2.1 of 4-15_cut_to_dual_index_correspondence.md a Farey node is
determined by its mediant (a3,b3), and the dual mode is (j,k) = (b3,a3) with
r_dual = j*k = D.  The balanced dual, after the regrouping that produces
    sum_r d_Q(r) w(r) e(2 sqrt(N r)),
has coefficients, kernel and truncation that are functions of r_dual alone.

So IF the high-side cut {m_tree = min(p,q) > P} were representable on the
regrouped dual index, the predicate "min(p,q) > P" would have to be constant on
each fibre {(j,k) : j*k = r, gcd(j,k) = 1}.  This script tests exactly that.

For coprime (a,b) the unique Farey parents of the mediant (a,b) are recovered by
    a1 = b^{-1} mod a   (0 < a1 <= a),    b1 = (a1*b - 1)/a,
    a2 = a - a1,                          b2 = b - b1,
so p = a1*b1 and q = a2*b2 are functions of the mediant.
"""


def parents(a, b):
    """Farey parents of the coprime mediant (a,b); returns (p, q)."""
    if a == 0 or b == 0:
        return None
    if a == 1:
        a1, b1 = 1, b - 1
    else:
        a1 = pow(b, -1, a)
        if a1 == 0:
            a1 = a
        b1 = (a1 * b - 1) // a
    a2, b2 = a - a1, b - b1
    if a1 * b2 - a2 * b1 != 1 or a1 < 0 or b1 < 0 or a2 < 0 or b2 < 0:
        return None
    return a1 * b1, a2 * b2


def gcd(x, y):
    while y:
        x, y = y, x % y
    return x


if __name__ == "__main__":
    print("Is  min(p,q) > P  constant on each fibre  {j*k = r, gcd(j,k)=1} ?")
    print()
    print("%-8s %-10s %-10s %-12s %-10s" % (
        "P", "r range", "#fibres", "#mixed fibres", "mixed %"))
    for P in (10, 40, 100, 251, 631):
        RMAX = 40 * P
        fibres = {}
        for j in range(1, RMAX + 1):
            for k in range(1, RMAX // j + 1):
                if gcd(j, k) != 1:
                    continue
                pq = parents(k, j)          # mediant (a3,b3) = (k,j)
                if pq is None:
                    continue
                fibres.setdefault(j * k, []).append(min(pq) > P)
        mixed = [r for r, v in fibres.items() if any(v) and not all(v)]
        print("%-8d %-10s %-10d %-12d %-10.1f" % (
            P, "<= %d" % RMAX, len(fibres), len(mixed),
            100 * len(mixed) / len(fibres)))

    # a concrete witness
    print()
    P = 100
    for r in range(4 * P, 4 * P + 4000):
        rows = []
        for j in range(1, r + 1):
            if r % j:
                continue
            k = r // j
            if gcd(j, k) != 1:
                continue
            pq = parents(k, j)
            if pq is None:
                continue
            rows.append((j, k, min(pq), max(pq), min(pq) > P))
        if len({x[4] for x in rows}) == 2 and len(rows) <= 6:
            print("witness at P=%d, r_dual=%d:" % (P, r))
            for j, k, mn, mx, cut in rows:
                print("    (j,k)=(%4d,%4d)  min(p,q)=%-7d max(p,q)=%-9d  %s"
                      % (j, k, mn, mx, "CUT (high)" if cut else "retained (low)"))
            break
