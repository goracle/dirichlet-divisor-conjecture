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

## 4. The exact identity: our smoothed sum *is* a difference of a higher Riesz mean

With ψ = box spline of r uniform laws on [−h, h] (Lean `boxSpline h r`) and
R_p(x) = Σ_{k<x} d(k)(x−k)^p:

  S(N) = Σ_k d(k) (ψ * ramp)(N − k) = δ_{2h}^r R_{r+1}(N) / ((2h)^r (r+1)!),

δ_{2h} the centred difference with step 2h, i.e. the points N + (r − 2i)h, i = 0..r. (Each
box convolution integrates x₊^p/p! once and takes one difference.) Checked numerically
(N = 1000, r = 3, h = 2.5: 3281377.2462 both ways, up to quadrature error).

So "higher Riesz mean + differencing" and "smoothing + correction" are literally the same
computation; Riesz order ↔ number of boxes r, difference step ↔ 2h, smoothing radius L = rh ↔
correction window. The dual of S has length ≈ N/h² ≈ N/L² (up to r²): the uncertainty trade.

Why Riesz smoothing cannot touch the balanced bottleneck: after the B-process the smoothing
multiplier ψ̂ is evaluated at n/a ≈ √(nk/N) = √(m/N) — it sees only the **product** m = nk. The
balanced difficulty is about the **ratio** k/n (near-diagonal dual pairs) at fixed product.
A weight that is a function of N − k (any Riesz mean) is constant along hyperbolas, so it can't
damp the ratio direction.

## 5. A combination that does something: Riesz weights on the column split (with "pairing")

The hyperbola split at a = Y (S side a ≤ Y, lens a, b > Y) is sharp in the column variable. That
sharp cut is what creates
* the a = Y Fresnel/transition rows on the S side (WP-B5, N^{1/15} transition-row work), and
* the `endpointTerm` in `BalancedTransfer` (I2) on the lens side.
Those two boundary terms are each other's mirror ("pairing" the high side with the dual).

Replace the sharp cut by a Riesz-type polynomial partition of unity in a (and b) across a window
[Y, Y + W]: weight χ(a) = 1 below, a degree-j polynomial ramp inside, 0 above, and 1 − χ on the
lens side. Because χ is polynomial in a, the lens side keeps polynomial lattice weights, so the
weighted Sladkey recursion still applies exactly. On the S side the column function g_n(a)χ(a)
is C^{j−1} at the window ends, so the Y-endpoint terms of the B-process are O((W·stuff)^{-j}) —
no incomplete-Fresnel row — and the transfer's endpoint term disappears the same way.

Effect: removes the endpoint machinery on both sides (a real simplification of WP-B5 and I2),
exponent unchanged — the balanced cost is still Li's / FastBlocks. The window costs W extra
columns on the S side (W ≤ Y keeps eHigh unchanged).

## 6. Why smoothing cannot absorb the balanced oscillation (it is already at its optimum)

Two different jobs get called "smoothing":

**(a) Smoothing a non-smooth weight → shortens the dual sum.** The ramp `(N−k)₊` has a kink at
`k = N`; the box spline removes it. In the dual, the smoothed weight appears as the damping
factor `ψ̂(n/a) = sinc(2πnh/a)^r`, which kills dual terms with `n/a ≳ 1/h`. That is *truncation*:
`M ≈ N/h² ≈ N^{1-2λ}` terms survive, with tail below `1/N` (`DualTail`). Likewise the sharp
column cut at `a = Y` is a kink in the envelope, and a polynomial ramp there removes the
incomplete-Fresnel endpoint terms (§5).

**(b) Taming rapid phase variation.** This is *not* what (a) does. The surviving `M` dual terms
keep their phases `2√(Nm)` and have amplitudes of size `O(1)` times a smooth factor. Damping is
a function of the dual variable; it removes high-frequency *tails*, not stationary points. The
balanced cost is one unit of work per retained saddle, and a smooth weight cannot reduce a count
of genuine saddles.

**The dial is already at the optimum.** Smoothing *can* shrink the balanced region: more
smoothing (larger `λ`) gives `M = N^{1-2λ}`. But each unit of smoothing lengthens the correction
window to `2L+1 ≈ N^λ` integers, one factorisation each. So

* `λ = 9/28`: correction `N^{9/28}`, Li's balanced cost `N^{1/22}M^{17/22} = N^{9/28}` — balanced,
  total `9/28`.
* `λ = 3/10`: correction `N^{3/10}` (at budget), but `M = N^{2/5}` and Li gives `N^{39/110}` — over.

Turning the dial further is paid for by the correction, not by the oscillation. Hence exactly the
two levers already quantified in `BalancedExponents.lean`: a faster balanced evaluator
(`threeTen_iff`: `β + (2/5)γ ≤ 3/10`, i.e. `FastBlocks`) or a cheaper correction
(`cheap_corr_needed`: `c ≤ 17/19`). Smoothing is not a third lever.

**And it is blind to the hard direction anyway** (§4): a weight that is a function of `N − k`
depends only on the product `m = nk`, so it is constant along the near-diagonal direction at
fixed product — exactly where the balanced difficulty lives.


## 7. Hoying square-root audit and the two-scale correction target

The exact Hoying \(O(\sqrt N)\) formula was compared with the weighted Sladkey recursion for the local correction. The square-root formula is a useful exact row decomposition, but on a strip of width \(L<\sqrt N\) it still has \(L\) nonempty small-factor rows. On the partial Riesz prefix \(a\le A<\sqrt N\), the quotients \(\lfloor N/a\rfloor\) are strictly decreasing, so ordinary quotient-block grouping gives no compression.

The exact Poisson-periodized row correction contains
\[
\frac{m_2}{2a}+\frac{a}{2\pi^2}\sum_{h\ge1}
\frac{\cos(2\pi hN/a)}{h^2}(1-\widehat\psi(h/a)),
\]
equivalently the sharp Bernoulli term minus its smoothed version. This exposes the reciprocal-Bernoulli prefix as the arithmetic core that any sublinear correction evaluator must compress.

There is a useful refinement of the correction exponent budget using the conditional two-scale high-cone construction in **4-15_positive_quadrant_riesz_cone_audit.md** §51. Its high-cone cost is \(N^{1/35}M^{5/7}\), \(M=N/H^2\). If a correction algorithm costs \(N^{ch+o(1)}\) at \(H=N^h\), reaching \(3/10\) requires
\[
h\ge 31/100,\qquad c\le 30/31.
\]
Thus the next concrete target is a \(H^{30/31+o(1)}\)-time evaluator at \(H=N^{31/100}\), conditional on the §51 cone, table, endpoint and precision obligations. This is less demanding than the older \(17/19\) target, but the Hoying row formula alone does not meet it.

Full derivation and sign conventions: [3-10_correction_hoying_audit.md](3-10_correction_hoying_audit.md). The higher-order-spline head obstruction is recorded separately in **4-15_positive_quadrant_riesz_cone_audit.md** §60.
