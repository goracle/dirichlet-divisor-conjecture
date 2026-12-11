# The residual without rectangles: Euler–Maclaurin, and the kink as a single Riesz value

> **Superseded for the actual weight.** Everything below is proved for an **experimental
> zero-mean test profile**, not for the repository's correction. The actual weight has
> \(\int c=-\tfrac12\operatorname{Var}(X)\ne0\), so (1.1) acquires a main term
> \(-\tfrac12\operatorname{Var}(X)H_I\); its kink atom has mass **one**, not two; and the
> complexity claims in §2 and §4 below are **wrong** — they used the interval
> \([\sqrt{N/P},\sqrt N]\) rather than the correction's actual \(I=[1,Y]\), which changes the
> stationary count from \(O(h)\) to \(\asymp N^{2/5}/h\) per frequency. The corrected
> identities, the exact rational audit and the verdict are in
> [the actual-weight note](4-15_euler_maclaurin_actual_weight.md). The structural point — that
> the sawtooth route dissolves the cell apparatus, so the hull bound does not apply — stands.

Claire's objection to [the arc-geometry note](4-15_residual_arc_geometry.md) is correct. The
hull-complexity bound there is tight **only against polygonal methods** — recursive rectangles,
Euclidean floor-sum pieces, anything that approximates the curve by straight segments. It says
nothing against a sawtooth/exponential-sum treatment, and the sawtooth route turns out to
dissolve the entire cell apparatus.

Script: [`correction_region_scripts/em_identity.py`](correction_region_scripts/em_identity.py).

## 1. The identity (exact, verified in rational arithmetic)

Let \(c\) be supported on \([n_0,n_1]\) with
\[
c(n_0)=c(n_1)=0,\qquad \int_{n_0}^{n_1}c(m)\,dm=0 ,
\]
let \(I\) be any interval of integers, and \(\psi(t)=\{t\}-\tfrac12\). Then

> \[
> \boxed{\ \sum_{x\in I}\ \sum_{n_0<xy\le n_1}c(xy)
> \;=\;\int_{n_0}^{n_1}c'(m)\,E_I(m)\,dm,
> \qquad E_I(m)=\sum_{x\in I}\psi\!\left(\frac mx\right).\ }
> \tag{1.1}
> \]

*Proof.* Per column, the standard \(\psi\)-identity
\(\sum_{a<n\le b}\varphi(n)=\int_a^b\varphi+\int_a^b\psi\varphi'-\psi(b)\varphi(b)+\psi(a)\varphi(a)\)
with \(a=n_0/x\), \(b=n_1/x\), \(\varphi(y)=c(xy)\) gives
\(\varphi(a)=c(n_0)=0\) and \(\varphi(b)=c(n_1)=0\), killing both boundary terms, and
\(\int_{n_0/x}^{n_1/x}c(xy)\,dy=\frac1x\int_{n_0}^{n_1}c\;=\;0\), killing the main term. The
remaining \(\int\psi(y)\,x\,c'(xy)\,dy\) becomes \(\int\psi(m/x)c'(m)\,dm\) under \(m=xy\).
Summing over \(x\) and exchanging the finite sum with the integral gives (1.1). \(\blacksquare\)

**Verified as exact equality** in `Fraction` arithmetic at \(N=10^6\), \(H=251\),
\(I=[235,707]\) (549 lattice points), weight \(\tilde c(u)=|u|(1-u^2)-\frac38(1-u^2)\):
both sides \(=-0.750015864859\ldots\), difference exactly \(0\).

What (1.1) removes: **the cells, the main term, and the boundary terms.** There is no Farey
tree in it, no \(D\)-frontier, no cut cell, no chart. The hull-complexity invariant of the
arc-geometry note simply does not apply, because nothing is being approximated by segments.

## 2. Fourier form: the cost is the weight's Fourier decay, and nothing else

Expanding \(\psi\) and writing \(m=N+Hu\), \(\widehat C(w)=\int_{-1}^1\tilde c(u)e(wu)\,du\):
\[
S=\sum_{h\ne0}\ \sum_{x\in I}\frac Hx\,\widehat C\!\left(\frac{hH}{x}\right)e\!\left(\frac{hN}{x}\right).
\tag{2.1}
\]
The \(1/h\) of \(\psi\)'s coefficients cancels against the derivative, so convergence is governed
**entirely** by \(\widehat C\). Measured at \(N=10^6\):

| weight | \(|\widehat C|\) at \(w=1,4,16,64,256\) | truncation error at \(H_0=16/32/64\) |
|---|---|---|
| kinked \(|u|(1-u^2)-\frac38(1-u^2)\) | 1.1e−1, 7.1e−3, 4.5e−4, 2.8e−5, 1.7e−6 | 5.8e−2, 2.6e−2, 9.7e−3 |
| smooth \(u\,e^{-1/(1-u^2)}\) | 7.4e−3, 2.8e−4, 3.1e−6, 3.5e−11, 1.0e−16 | 3.1e−3, 1.9e−5, **1.5e−6** |

The kinked transform decays as exactly \(w^{-2}\) (ratio 16 per factor 4 in \(w\), four times
over). The smooth one decays super-polynomially and is already at \(10^{-6}\) with **64
frequencies**. Each frequency's \(x\)-sum \(\sum_x e(hN/x)\) Poisson-dualises to length
\(\asymp h\), so the smooth part of any weight costs \(O(\mathrm{polylog})\) here — free.

> **The kink is not *an* obstruction to this route. It is the only cost in it.**

## 3. The kink isolates to one Riesz value

If additionally \(c'(n_0)=c'(n_1)=0\), integrate (1.1) by parts once more. With
\(\widetilde E(m)=\int_{n_0}^m E_I\), a kink at \(m^\*\) contributing an atom \(2\delta_{m^\*}\)
to \(\tilde c''\), and \(s\) the ordinary second derivative away from it:
\[
S=-\frac1H\Big[\,2\,\widetilde E(m^\*)\;+\;\int_{-1}^{1}s(u)\,\widetilde E(N+Hu)\,du\,\Big].
\tag{3.1}
\]
**Validated** at \(N=10^6\) with \(\tilde c(u)=|u|(1-u^2)^2-\frac5{16}(1-u^2)^2\) (both \(c\) and
\(c'\) vanish at the edges, mean zero, single kink at \(u=0\)): brute lattice sum
\(-0.36189807838\) against \(-0.361896104597\) from (3.1), relative difference
\(5.4\times10^{-6}\) — and that residue is Simpson error on the smooth integral, not the
identity. The two contributions are comparable, \(-2.042\) and \(+1.680\), so the kink term is
leading, not a correction.

\(\widetilde E\) is the **integrated sawtooth** — a partial Riesz mean of the divisor error over
the restricted range \(I\). This is the same species as the \(R_Y\) of
`ThreeTen/SmoothDefect.lean`'s `partialRiesz_smoothing_correction`, and the same species as the
Hoying sum \(A_n=\sum_{k\le n}(n+1-k)d(k)\).

## 4. Why this matters for the ledger

| route for the residual | exponent |
|---|---|
| enumerate the band | \(2/5\) |
| recursive rectangles / hull pieces (measured tight) | \(1/3\) |
| **(1.1)+(3.1): smooth part free, one partial Riesz value** | **the Hoying exponent** |
| budget | \(4/15\) |

The \(N^{1/3}\) of the arc-geometry note is **worse than machinery already in hand**: the
\(N^{9/28}\) Hoying result is proved, and \(3/10\) is in progress. If (3.1) holds for the actual
\(c_{s,L}\), the residual inherits whichever exponent the Hoying evaluator has, and the cut-cell
apparatus should be abandoned rather than optimised.

**The circularity check, unresolved and important.** `4-15_cut_to_dual_index_correspondence.md`
§1 records that the hyperbola trick at the root-half cutoff reproduces
`R(x̄) = S_smooth + 𝒞`, i.e. a route that returns the correction to a Riesz mean at the *same*
scale is circular. (3.1) reduces the residual to \(\widetilde E(m^\*)\); this is **not** circular
iff the Hoying evaluator does not itself require this correction as an input. Given the recorded
direction of dependence — the Hoying sum gives \(D(N)\) for free, not the reverse — it most
likely is not, but that has to be read off the \(9/28\) proof before anything is built on it.
**This is the one thing to check next.**

## 5. Status

- **Proved:** (1.1), with the stated hypotheses on \(c\); (2.1); (3.1) given
  \(c'(n_0)=c'(n_1)=0\) and a single kink.
- **Verified as exact equality in rational arithmetic:** (1.1) at \(N=10^6\).
- **Verified numerically:** (3.1) to \(5.4\times10^{-6}\) (quadrature-limited); the \(w^{-2}\)
  versus super-polynomial decay split; the 64-frequency sufficiency for a smooth weight.
- **One scale only.** Everything here is at \(N=10^6\). The identities are exact and
  scale-free, but the frequency counts and the \(H_0\) scaling with \(N\) are not measured.
- **Not checked:** whether the actual \(c_{s,L}\) satisfies \(c=c'=0\) at the band edges and
  mean zero (if not, the boundary terms are explicit and must be carried); what its kink's exact
  order and location are, which (8.9)–(8.14) of `4-15_polynomial_weight_extension.md` determine;
  and the circularity question of §4.
- **Superseded in scope:** the arc-geometry note's §2 conclusion stands as stated — hull
  complexity does bound polygonal methods and the cells are hull-aligned — but its framing as
  "the barrier" was too strong. It is a barrier for one family of methods, and that family
  should be abandoned.
