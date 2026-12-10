# Literature scan for the lens high-`m` terms (2026-12-09, Claude)

Question: are there known methods for the lens's high-product part (Farey nodes with smaller
product `m ∈ (P, ~0.08 N^{1/3}]`, dual frequencies `k/n ∈ [1/Q, Q]`, `nk > P`)?

## 1. "They only appear at huge N" — what that does and does not buy

True: on the real recursion the lens has **no** branching node with `m > P` for `N ≤ 10¹⁶`
(`3-10_lens_partition.md` §9), so a practical implementation using the pruned forest is exact
in that range.  But the theorem is asymptotic (`N^{3/10+o(1)}` for all `N`), so the high part
must be handled for all `N`; and its growth (`max m ≈ 0.08 N^{1/3}`) is structural, not an
accident of small `N`.  A practical, range-limited algorithm is a separate (fine) deliverable.

## 2. Relevant literature

* **Darren Li, "Computing the divisor summatory function in N^{9/28+o(1)}"**, arXiv:2609.29949
  (2026).  Smoothing window `H`, Voronoï dual of length `M = N/H²`, rows split into blocks of
  length `K` with degree-4 integer phase, block sums read from a table `T_r(K; q₁..q₄)` with
  moments depending on `q_j mod K^j`.  Unrestricted table gives `N^{10/31}`; dyadic product
  shells `X ≤ ab < 2X` where the quartic coefficient is small (`C_X ≈ min(1, √N X^{-3/2})`)
  give dominant cost `N^{1/22} M^{17/22}`, balanced to `H = N^{9/28}`, `M = N^{5/14}`,
  `K = N^{1/28}`.  Other cost terms: `10/33, 11/35, 1/4, 5/28`.  Degree 3 cannot beat `1/3`;
  degree 4 is the minimum.  Li remarks `1/3` seems characteristic of linear-approximation
  methods.
* **Alcántara, Blanco, Criado, Santos** (cited by Li): `Ω(N^{1/3})` lower bound on the size of
  the convex hull of lattice points above the hyperbola; **Balog–Bárány**: hull points lie in
  `N ≤ xy ≤ N + 2N^{1/3}`.  This is the rigorous form of our lens observation: any hull/Farey
  (Sladkey-type) evaluator of the lens needs `Ω(N^{1/3})` pieces.  So the lens cannot be done
  at `3/10` on the primal/geometric side — it must go analytic (dual).
* **Hiary, "A nearly-optimal method to compute the truncated theta function"** (Ann. Math.
  2011): quadratic exponential sums `Σ_{k≤K} e(ak + bk²)` in polylog time, via iterated Poisson
  + modular normalization.  **Hiary, "Fast methods to compute the Riemann zeta function"**
  (Ann. Math. 2011): ζ(½+it) in `t^{1/3}` with quadratic sums, `t^{4/13}` with cubic sums of
  small cubic coefficient (precomputed table + FFT).  **Kuznetsov** (Math. Comp. 2015):
  simplified theta-sum evaluation via the Mordell integral.  These are the main known tools for
  evaluating blocks of the dual sum without a full Li table.
* **Sladkey** (arXiv:1206.3369), **Polymath** (deterministic primes, §2.1): `N^{1/3}` primal
  methods — the lens baseline.

## 3. Leads (not results)

1. **(WITHDRAWN — see `3-10_lens_pairing.md` §2)** **Lens-only dual length.**  The lens high nodes have `m ≲ 0.08 N^{1/3}`.  If the lens's dual
   part can be truncated at `M_lens ≍ N^{1/3}` (instead of the smoothing-forced `N^{2/5}`), Li's
   dominant shell cost becomes `N^{1/22}·N^{17/66} = N^{10/33} ≈ N^{0.3030}` — just above
   `3/10`.  This requires (a) an exact correspondence between lens Farey nodes of product `m`
   and dual terms `nk ≍ m` (the R2 identity), and (b) that the lens is *not* smoothed at scale
   `H = N^{3/10}` (an unsmoothed dual does not truncate; a lens-specific smoothing with its own
   correction cost would be needed).  Worth a careful check: the gap `10/33 − 3/10 = 1/330` is
   tiny, and Li's table exponents have slack in the block-cap choice.
2. **Theta-sum blocks in the thin shells.**  In shells where the cubic and quartic Taylor
   coefficients are negligible, Hiary's polylog quadratic evaluation removes the table cost
   entirely.  A crude per-row quadratic-block count gives `N^{1/6} M^{2/3}` (`= N^{5/14}` after
   balancing) — worse than Li overall, but possibly better on the high-`X` shells where Li's
   `C_X` is small; a shell-by-shell hybrid (Hiary-quadratic for large `X`, Li-quartic for small)
   might move the balance.
3. **Cubic small-coefficient method** (Hiary's `4/13` mechanism) is the closest published
   analogue of "beat the linear-approximation exponent by tabulating a small higher coefficient";
   Li's shells are a 2-D version of the same idea.

## 4. Recommendation

The clean, defensible target remains `N^{9/28+o(1)}` (Li's architecture adapted to the Hoying
sum).  Lead 1 is the one concrete path toward `≈ 3/10` suggested by the data; it should be
scoped mathematically (R2 identity + lens-specific smoothing cost) before any Lean.
