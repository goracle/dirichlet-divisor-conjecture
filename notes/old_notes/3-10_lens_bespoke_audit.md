# Audit of `3-10_lens_bespoke_phase.md`: the rational-phase transform is the inverse B-process

**Status: audit (Claude), 2026-12-09.**  Verdict: the algebra in the bespoke note is correct,
but its main transform is **circular** — Poisson summation in `k` on the balanced dual returns
exactly the *primal* lens column sum.  The Farey form and the conormal form are the original
divisor problem restricted to `a ∈ (Y, √N]`, written in other coordinates.  No compression
comes from them.  This note records the check, the consequence, and a recommendation.

## 1. What checks out

* **Product regrouping (§1 of the bespoke note).**  With `m = nk` and `k/n ∈ [1/Q, Q]`
  ⇔ `n² ∈ [m/Q, mQ]`, the balanced dual is exactly `Σ_m d_Q(m) m^{-5/4} W_L(m) e(2√(Nm)+1/8)`.
  Correct.
* **Rank-one Hessian.**  `φ = 2√(Nnk)` is homogeneous of degree 1, so `det ∇²φ = 0`, radial
  null direction.  Correct.
* **Stationary point of the `k`-Poisson transform.**  `ψ(x) = 2√(Nnx) − ℓx`:
  `x₀ = Nn/ℓ²`, `ψ(x₀) = Nn/ℓ`, `ψ''(x₀) = −ℓ³/(2Nn)`, and the amplitude
  `N^{3/4}2^{-1/2}(Nn²/ℓ²)^{-5/4} · √(2Nn) ℓ^{-3/2} = ℓ/n²`.  Re-derived by hand; correct.

## 2. The transform returns the primal sum

The transformed leading term is

  `Σ_ℓ Σ_n (ℓ/n²) W_L(Nn²/ℓ²) e(Nn/ℓ)`,  `√(N/Q) ≤ ℓ ≤ √N`.

Compare the **primal** oscillatory sum of the Bernoulli identity (`3-10_conditional_case.md`
(3.2), `BoxSplineFourier.oscS_boxSpline`):

  `Σ_a a Σ_n n^{-2} ψ̂(n/a) e(nN/a)`,  with `ψ̂(n/a) = sinc(·h n/a)^r = W_L(N n²/a²)`.

These are **the same expression** with `ℓ = a`: amplitude `a/n²`, phase `nN/a`, multiplier
`W_L(Nn²/a²) = ψ̂(n/a)` (up to the `π` vs `2π` normalization of `h`).  The range
`ℓ ∈ [√(N/Q), √N] = [Y, √N]` is exactly the **lens columns**.  This is the classical fact that
the van der Corput B-process is an involution up to boundary/stationary-phase error: B-process
on the lens columns produces the balanced dual; B-process on the balanced dual gives back the
lens columns.

Consequences:

* The "rational-phase" sum is `Σ_{Y<a≤√N} a Σ_n n^{-2} ψ̂(n/a) e(nN/a)`, i.e. the smoothed
  `Σ_{Y<a≤√N} a B₂({N/a})` — the very quantity the lens recursion computes.
* The Farey form (§4, `n = gu`, `ℓ = gv`) is the Ramanujan-sum expansion of fractional parts;
  for each denominator `q` the inner `r`-sum is a smoothly weighted geometric series with ratio
  `e({N/q})`, evaluable in `O(1)` — so the Farey form costs `O(√N)`, which is the trivial
  column-by-column algorithm.  This is the expected outcome, not a defect of the derivation.
* The conormal view (§5): mass concentrated near `rs ≈ N` with width `√N/√X` is the lattice
  points near the hyperbola again — Voronoi duality, same problem.

So none of the three routes gives a new arithmetic object; they are the restricted divisor
problem `a ∈ (Y, √N]` in three coordinate systems.

## 3. What this means for the exponent

The lens needs (to `1/N`) the restricted sum `Σ_{Y<a≤√N} a B₂({N/a})` (or its smoothed
version plus correction).  The exact evaluators known for this kind of sum are:

* Sladkey-type recursion on the primal side: `N^{1/3+o(1)}` (the lens tests,
  `3-10_lens_partition.md` §9, are consistent with this);
* Li-type block tables on the balanced dual: `N^{9/28+o(1)}` after rebalancing
  (`3-10_lens_partition.md` §10.3).

The restriction `a > Y = N^{11/30}` does not remove the balanced region `k/n ∈ [1/Q, Q]` that
drives Li's exponent; the cone `k ≥ Qn` was the special feature of the `S` side only.  Getting
`N^{3/10}` for the lens would therefore require beating Li's `9/28` on essentially his own
bottleneck region — a new idea, not a re-normalization.

## 4. Recommendation

1. **Retarget the proven theorem to `N^{9/28+o(1)}`** for the Hoying sum, using the rebalanced
   architecture of `3-10_lens_partition.md` §10.3 (`L = N^{9/28}`, `M = N^{5/14+o(1)}`).  This
   matches the earlier goal of adapting Li's `9/28` method, and the Lean already built
   (B-process rows, model stationary phase, box spline, ledger) applies with the new parameters.
2. Keep **`N^{3/10}` as a stated research conjecture** with its precise obstruction: an
   evaluator for the balanced dual (equivalently the lens columns) faster than Li's table.
   Do not route further Lean effort through it.
3. If someone wants to attack (2), the honest starting point is Li's balanced-region block
   analysis itself, not a re-transform of the lens: any transform will land back on the
   primal or the dual, and the question is purely about block/table compression there.
