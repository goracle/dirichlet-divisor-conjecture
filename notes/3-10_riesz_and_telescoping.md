# Higher Riesz means and telescoping weights (2026-12-10)

Two ideas from Claire: (1) exploit higher Riesz means; (2) telescoping weights that sum to
surface terms. Below: what each becomes when made precise, and the version that gives a new,
quantified target.

## 1. Higher Riesz means = the smoothing/correction trade we already balance

The Hoying sum is the first Riesz mean R₁(N) = Σ_{k≤N} (N−k) d(k). The j-th Riesz mean
R_j(N) = Σ (N−k)^j d(k) has a faster-converging dual (Voronoi) series. To get back to R₁ one
takes (j−1) finite differences in N with step H:

  Δ_H^{j−1} R_j(N) = Σ_k d(k) · B(N−k),

where B is the ramp (·)₊ smoothed by a box spline of j−1 boxes of width H. That is exactly the
current architecture: smoothed sum S (box spline, radius L = rh) plus a local correction over
the window |k − N| ≤ L. Higher order ↔ more boxes; step H ↔ the smoothing radius. The trade is
the one `Exponents.lean` balances: the correction touches ~L = N^λ divisor values, the dual has
length M = N/L². Nothing new in the exponent.

(Computing R_j itself for large j and then differencing does not help either: R_j ~ N^{j+1}, so
the absolute accuracy needed makes its own dual longer, not shorter.)

## 2. Telescoping weights → surface terms

Made precise in the lattice (a, b) picture, "weights that telescope to the boundary" is
discrete Green / Pick: count the interior by area and keep only boundary terms. That is exactly
what Sladkey's convex-hull recursion does (and our weighted lift does it with polynomial
weights). Its cost is the number of hull vertices, which is Ω(N^{1/3}) (Alcántara–Blanco–Criado–
Santos), so this route alone is capped at 1/3.

Telescoping in the other variable (summation by parts in b for fixed a) gives
Σ_b (N − ab)₊ = a·T(⌊N/a⌋) + (N mod a)·⌊N/a⌋: the bulk becomes closed forms and the surface terms
are the sawtooth values N mod a. Those are precisely the objects the B-process handles — the
same S side.

## 3. The mutation that gives a new target: make the correction cheap

Both ideas point at the same lever: the local correction. In the current balance the
correction costs N^λ (one factorisation per integer in the window), and that is what pins λ
and hence the dual length M = N^{1−2λ}.

Suppose instead the correction (a weighted short-interval divisor sum
Σ_{|k−N|≤L} d(k) E(N−k), E = box-spline defect) could be computed in N^{cλ}, c < 1. Keep Li's
table for the balanced region (no FastBlocks). Then (proved in `BalancedExponents.lean`):

* `cheap_corr_needed`: reaching 3/10 forces c ≤ 17/19 ≈ 0.895.
* `cheap_corr_suffices`: c ≤ 17/19 is enough, at λ = 57/170 ≈ 0.335, y = 11/30.

So: **a correction ~10% faster than "one factorisation per integer"** would give 3/10 with only
known balanced machinery.

### Why this is still hard (honest caveat)

The correction equals sharp − smoothed, so it contains all of the "kink" information at k = N.
Concretely it is a combination of short-interval moments Σ_{x<k≤x+L} d(k) k^i, i ≤ r, over a
window of length L ≈ N^{0.335}. In lattice terms: count (weighted) points in the thin strip
x < ab ≤ x + L. Rows a ≤ L are cheap (closed forms, L of them: already too many unless batched);
rows a > L contribute 0 or 1 each and there are √N of them. Neither a sieve over the window
(cost ~√N) nor individual factoring (cost L·N^{o(1)}) beats L.

Sanity bound: at λ = 57/170 the window L = N^{0.335} is already slightly longer than N^{1/3},
so two global Sladkey evaluations (D(x+L) − D(x), and the weighted moments via the weighted lift)
compute the correction in N^{1/3+o(1)} < L. That is c·λ = 1/3, still above 3/10. A useful
correction must cost ≤ N^{3/10}: faster than the best combinatorial *global* method on a
window that is longer than N^{1/3}. Equivalently it must exploit the window's locality.

What would need to be true: a sublinear-in-L method for weighted short-interval divisor sums,
e.g. counting thin-strip lattice points via a local Farey/hull structure whose size is o(L).
The strip contains ~L log N points, so the method must count without enumerating — as Sladkey
does globally, but locally and below the global N^{1/3} hull bound. Not known to me; worth a
literature search ("short interval divisor sum algorithm", "lattice points thin hyperbolic
strip counting").
