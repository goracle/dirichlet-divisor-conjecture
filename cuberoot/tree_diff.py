#!/usr/bin/env python3
"""How much of the weighted Sladkey tree changes between n = N-H and n = N+H?

Run from dirichlet-divisor-conjecture/cuberoot/ (imports weighted_sladkey.py):

    python3 tree_diff.py --N 10**15 --Hs 1,10,100,1000,10000,100000
    python3 tree_diff.py --N 10**15 --Hs 100,1000 --exact    # adds O(sqrt N) strip count

It does not modify weighted_sladkey.py; it subclasses WeightedSladkey and logs
  * per SR node: its arguments and its two child argument tuples
    (keyed by the Farey frame (a1,b1,a2,b2), so nodes are matched across n),
  * per terminal column/row group: the floor values q for every column,
  * for the tree at N only: each terminal column's validity margin, i.e. the
    distance (in n) to the nearest n at which that column's floor would change:
        H(u,q) <= n < H(u,q+1)  ->  margin = min(H(u,q+1)-n, n-H(u,q)).

Predictions to test (all heuristic):
  (1) changed nodes + changed columns ~ number of lattice points in the strip
      ~ 2*H*ln(N)  for H < N^(1/3), saturating near the total node count after.
  (2) column margins concentrate around N^(1/3) at every x-scale
      (so the fraction of columns with margin <= H is about H / N^(1/3)).
"""
import argparse
import math
import sys

sys.path.insert(0, ".")
from weighted_sladkey import WeightedSladkey  # noqa: E402


class Tracer(WeightedSladkey):
    def __init__(self, n, **kw):
        super().__init__(n, **kw)
        self.nodes = {}
        self.groups = {}
        self.margins = []

    def _sr_local(self, w, h, a1, b1, c1, a2, b2, c2, depth):
        res = super()._sr_local(w, h, a1, b1, c1, a2, b2, c2, depth)
        key = (a1, b1, a2, b2)
        if isinstance(res, int):
            self.nodes[key] = (w, h, c1, c2)
        else:
            _, ch1, ch2 = res
            self.nodes[key] = (w, h, c1, c2, ch1, ch2)
        return res

    def weighted_terminal_columns(self, w, a1, b1, c1, a2, b2, c2):
        qs = []
        for u in range(1, w + 1):
            q = max(0, self.Vfloor(u, a1, b1, c1, a2, b2, c2))
            qs.append(q)
            up = self.H(u, q + 1, a1, b1, c1, a2, b2, c2) - self.n
            if q >= 1:
                down = self.n - self.H(u, q, a1, b1, c1, a2, b2, c2)
                self.margins.append(min(up, down))
            else:
                self.margins.append(up)
        self.groups[("C", a1, b1, a2, b2)] = (c1, c2, tuple(qs))
        return super().weighted_terminal_columns(w, a1, b1, c1, a2, b2, c2)

    def weighted_terminal_rows(self, h, a1, b1, c1, a2, b2, c2):
        qs = []
        for v in range(1, h + 1):
            q = max(0, self.Ufloor(v, a1, b1, c1, a2, b2, c2))
            qs.append(q)
            up = self.H(q + 1, v, a1, b1, c1, a2, b2, c2) - self.n
            if q >= 1:
                down = self.n - self.H(q, v, a1, b1, c1, a2, b2, c2)
                self.margins.append(min(up, down))
            else:
                self.margins.append(up)
        self.groups[("R", a1, b1, a2, b2)] = (c1, c2, tuple(qs))
        return super().weighted_terminal_rows(h, a1, b1, c1, a2, b2, c2)


def build(n):
    t = Tracer(n)
    t.evaluate()
    return t


def n_changed(d1, d2):
    return sum(1 for k in set(d1) | set(d2) if d1.get(k) != d2.get(k))


def columns_changed(g1, g2):
    """(# columns whose floor differs, sum |dq|) over groups present in both."""
    cols = dq = 0
    for k in set(g1) & set(g2):
        q1, q2 = g1[k][2], g2[k][2]
        if len(q1) == len(q2):
            for a, b in zip(q1, q2):
                if a != b:
                    cols += 1
                    dq += abs(a - b)
    return cols, dq


def exact_D(n):
    m = math.isqrt(n)
    return 2 * sum(n // x for x in range(1, m + 1)) - m * m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", default="10**15")
    ap.add_argument("--Hs", default="1,10,100,1000,10000,100000")
    ap.add_argument("--exact", action="store_true")
    args = ap.parse_args()
    N = int(eval(args.N, {}))
    Hs = [int(eval(h, {})) for h in args.Hs.split(",")]
    c3 = N ** (1 / 3)

    base = build(N)
    ms = sorted(base.margins)
    print(f"N={N}  N^(1/3)={c3:.4g}  ln N={math.log(N):.2f}")
    print(f"tree at N: {len(base.nodes)} SR nodes, {len(base.groups)} terminal "
          f"groups, {len(ms)} terminal columns")
    if ms:
        qs = [ms[int(p * (len(ms) - 1))] for p in (0.01, 0.1, 0.5, 0.9, 0.99)]
        print("column margin quantiles (1,10,50,90,99%) / N^(1/3):",
              ["%.3g" % (q / c3) for q in qs])

    print(f"{'H':>9} {'nodes':>9} {'chg SR':>9} {'chg grp':>9} {'chg cols':>9} "
          f"{'sum|dq|':>9} {'pred cols':>10} {'2H lnN':>10}"
          + (f" {'strip pts':>10}" if args.exact else ""))
    for H in Hs:
        lo, hi = build(N - H), build(N + H)
        sr = n_changed(lo.nodes, hi.nodes)
        gr = n_changed(lo.groups, hi.groups)
        cols, dq = columns_changed(lo.groups, hi.groups)
        pred = sum(1 for m in ms if m <= H)
        row = (f"{H:>9} {len(hi.nodes):>9} {sr:>9} {gr:>9} {cols:>9} "
               f"{dq:>9} {pred:>10} {2 * H * math.log(N):>10.3g}")
        if args.exact:
            row += f" {exact_D(N + H) - exact_D(N - H):>10}"
        print(row)


if __name__ == "__main__":
    main()
