#!/usr/bin/env python3
"""Exact-integer geometry audit for the weighted Sladkey recursion.

This does not re-prove the weighted moment formulas.  It checks the geometric
hypotheses needed to connect the already-proved weighted formulas to the
node-region specification:

  * a fired row/column strip is entirely feasible;
  * at terminal and fallback leaves, Vfloor/Ufloor describe exactly the
    feasible points in each column/row and remain inside the node;
  * at every genuine branch, hCover, hPolyLeft and hPolyRight hold.

Usage:
    python3 check_weighted_geometry.py --n 100000000
    python3 check_weighted_geometry.py --max-n 30000

All geometric tests use exact Python integer arithmetic.  The optional
reference comparison checks the final answer against the O(sqrt(n)) formula.
"""

from __future__ import annotations

import argparse
from collections import Counter

from weighted_sladkey import WeightedSladkey, hoying_sqrt


class GeometryAudit(WeightedSladkey):
    """WeightedSladkey with exact assertions at every recursion boundary."""

    def __init__(self, n: int, C1: int = 1, C2: int = 10):
        super().__init__(n, C1=C1, C2=C2)
        self.geometry = Counter()

    def _fail(self, claim: str, node: tuple, detail: object) -> None:
        raise AssertionError(
            f"{claim} failed for n={self.n}, node={node}: {detail}"
        )

    def _audit_leaf(self, node: tuple) -> None:
        """Check both floor descriptions point-by-point on a leaf rectangle."""
        w, h, a1, b1, c1, a2, b2, c2 = node
        if w <= 0 or h <= 0:
            return

        # Vfloor: for each column, the feasible v's must be exactly an
        # initial interval, and that interval must fit inside [1,h].
        for u in range(1, w + 1):
            cutoff = max(0, self.Vfloor(u, a1, b1, c1, a2, b2, c2))
            if cutoff > h:
                self._fail("Vfloor <= h", node, (u, cutoff, h))
            for v in range(1, h + 1):
                feasible = self.H(u, v, a1, b1, c1, a2, b2, c2) <= self.n
                predicted = v <= cutoff
                if feasible != predicted:
                    self._fail(
                        "Vfloor iff",
                        node,
                        (u, v, cutoff, feasible,
                         self.H(u, v, a1, b1, c1, a2, b2, c2)),
                    )
            self.geometry["leaf_columns_checked"] += 1

        # Ufloor is the symmetric row statement.
        for v in range(1, h + 1):
            cutoff = max(0, self.Ufloor(v, a1, b1, c1, a2, b2, c2))
            if cutoff > w:
                self._fail("Ufloor <= w", node, (v, cutoff, w))
            for u in range(1, w + 1):
                feasible = self.H(u, v, a1, b1, c1, a2, b2, c2) <= self.n
                predicted = u <= cutoff
                if feasible != predicted:
                    self._fail(
                        "Ufloor iff",
                        node,
                        (u, v, cutoff, feasible,
                         self.H(u, v, a1, b1, c1, a2, b2, c2)),
                    )
            self.geometry["leaf_rows_checked"] += 1

        self.geometry["leaf_nodes_checked"] += 1

    def _audit_branch(
        self, node: tuple, u4: int, v4: int, v5: int
    ) -> None:
        """Check the three geometric hypotheses used by the Lean branch split."""
        w, h, a1, b1, c1, a2, b2, c2 = node
        v6 = u4 + v4
        u7 = u4 + 1 + v5

        # hCover: every feasible point belongs to one of the two child wedges.
        for u in range(1, w + 1):
            for v in range(1, h + 1):
                Huv = self.H(u, v, a1, b1, c1, a2, b2, c2)
                if Huv <= self.n:
                    covered_left = u <= u4 and u + v <= h
                    covered_right = u > u4 and v <= v5 and u + v <= w
                    if not (covered_left or covered_right):
                        self._fail("hCover", node, (u4, v4, v5, u, v, Huv))
        self.geometry["branch_hCover_checked"] += 1

        # hPolyLeft: the left triangle is wholly feasible.
        for u in range(1, u4 + 1):
            for v in range(1, max(0, v6 - u) + 1):
                Huv = self.H(u, v, a1, b1, c1, a2, b2, c2)
                if Huv > self.n:
                    self._fail(
                        "hPolyLeft", node, (u4, v4, v5, u, v, Huv)
                    )
        self.geometry["branch_hPolyLeft_checked"] += 1

        # hPolyRight: the right triangle is wholly feasible.
        for v in range(1, v5 + 1):
            for u in range(u4 + 1, u7 - v + 1):
                Huv = self.H(u, v, a1, b1, c1, a2, b2, c2)
                if Huv > self.n:
                    self._fail(
                        "hPolyRight", node, (u4, v4, v5, u, v, Huv)
                    )
        self.geometry["branch_hPolyRight_checked"] += 1
        self.geometry["branch_nodes_checked"] += 1

    def _audit_node(self, args: tuple) -> None:
        w, h, a1, b1, c1, a2, b2, c2 = args
        if w <= 0 or h <= 0:
            return

        # The row strip is tested at its far endpoint.
        if self.H(w, 1, a1, b1, c1, a2, b2, c2) <= self.n:
            for u in range(1, w + 1):
                H = self.H(u, 1, a1, b1, c1, a2, b2, c2)
                if H > self.n:
                    self._fail("row strip implication", args, (u, H))
            self.geometry["row_strips_checked"] += 1
            c2 += 1
            h -= 1
        if h == 0:
            return

        # The column strip is tested after the row update, exactly as in SR.
        if self.H(1, h, a1, b1, c1, a2, b2, c2) <= self.n:
            for v in range(1, h + 1):
                H = self.H(1, v, a1, b1, c1, a2, b2, c2)
                if H > self.n:
                    self._fail(
                        "column strip implication",
                        (w, h, a1, b1, c1, a2, b2, c2),
                        (v, H),
                    )
            self.geometry["column_strips_checked"] += 1
            c1 += 1
            w -= 1
        if w <= 0 or h <= 0:
            return

        post = (w, h, a1, b1, c1, a2, b2, c2)
        if w <= self.C2 or h <= self.C2:
            self._audit_leaf(post)
            return

        # Mirror the exact branch/fallback decisions in _sr_local.
        a3 = a1 + a2
        b3 = b1 + b2
        p = a1 * b1
        q = a2 * b2
        K = a1 * b2 + b1 * a2
        D = a3 * b3
        u4 = ( (K + 2 * p) ** 2 * self.n // D ) ** 0  # typed no-op
        from math import isqrt
        u4 = isqrt(((K + 2 * p) ** 2 * self.n) // D) - c1

        if u4 <= 0 or u4 >= w:
            self._audit_leaf(post)
            return

        v4 = self.Vfloor(u4, a1, b1, c1, a2, b2, c2)
        u5 = u4 + 1
        v5 = self.Vfloor(u5, a1, b1, c1, a2, b2, c2)
        if v4 <= 0 or v5 <= 0:
            self._audit_leaf(post)
            return

        v6 = u4 + v4
        u7 = u5 + v5
        if u7 >= w or v6 >= h:
            self._audit_leaf(post)
            return

        self._audit_branch(post, u4, v4, v5)

    def _sr_local(
        self, w: int, h: int, a1: int, b1: int, c1: int,
        a2: int, b2: int, c2: int, depth: int,
    ):
        self._audit_node((w, h, a1, b1, c1, a2, b2, c2))
        return super()._sr_local(
            w, h, a1, b1, c1, a2, b2, c2, depth
        )


def run_one(n: int, C1: int, C2: int, check_reference: bool) -> None:
    audit = GeometryAudit(n, C1=C1, C2=C2)
    value = audit.evaluate()
    reference = hoying_sqrt(n) if check_reference else None
    if reference is not None and value != reference:
        raise AssertionError(
            f"weighted result mismatch at n={n}: recursion={value}, "
            f"reference={reference}"
        )
    print(f"n={n}: geometry OK; value={value}")
    for key in sorted(audit.geometry):
        print(f"  {key}: {audit.geometry[key]}")
    print(
        "  recursion:",
        f"nodes={audit.stats.sr_nodes}",
        f"branches={audit.stats.sr_nodes - audit.stats.terminal_columns - audit.stats.terminal_rows - audit.stats.axis_fallbacks}",
        f"fallbacks={audit.stats.axis_fallbacks}",
        f"max_depth={audit.stats.max_depth}",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--max-n", type=int, default=None)
    parser.add_argument("--C1", type=int, default=1)
    parser.add_argument("--C2", type=int, default=10)
    parser.add_argument("--no-reference", action="store_true")
    args = parser.parse_args()

    if args.n is not None:
        if args.n < 0:
            parser.error("--n must be nonnegative")
        run_one(args.n, args.C1, args.C2, not args.no_reference)
        return

    if args.max_n is not None:
        if args.max_n < 0:
            parser.error("--max-n must be nonnegative")
        totals = Counter()
        for n in range(args.max_n + 1):
            audit = GeometryAudit(n, C1=args.C1, C2=args.C2)
            value = audit.evaluate()
            if not args.no_reference and value != hoying_sqrt(n):
                raise AssertionError(f"weighted result mismatch at n={n}")
            totals.update(audit.geometry)
        print(f"geometry OK for every 0 <= n <= {args.max_n}")
        for key in sorted(totals):
            print(f"  {key}: {totals[key]}")
        return

    parser.error("supply --n or --max-n")


if __name__ == "__main__":
    main()
