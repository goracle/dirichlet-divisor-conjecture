# Low band: the direct-sum fallback in `thetaEvalAux` is not polylog (2026-12-20)

Closes the caveat in `old_notes/3-10_status_report_2026-12-17.md` §3.3 ("whether the 2nτ<1 case occurs in the
application is unchecked").

## Finding
`thetaEvalAux` sums directly (`n` terms, `thetaEvalCostAux = n`) when the normalised `τ` satisfies
`2nτ < 1`. In the low band the top-level coefficient is `b = q₂/K²` with `q₂ = round(hN K²/B³)`
(`cubicShellKey2`), so `τ ≈ hN/B³` is small whenever the block is close to linear-phase
(`q₂ < K/2`). Exact-rational simulation of the recursion (K = 2000, uniform `q₂ ≤ K²`):
mean leaf length 9.9, but for `q₂ ≤ K` the mean is ≈ K/2 and the max is K; `q₂ ≤ 10K`: mean ≈ K/20.
So the leaf cost is ≈ `min(K, 1/(2τ))`, polynomial in N, not polylog, for such blocks.
The `thetaEvalCost_le` bound `n + polylog` is true but its `n` term is the problem.

## Why the fallback existed, and why it is unnecessary here
It was added because `kernelLog τ ≈ log(1/τ)` is unbounded over real `τ`. For this application `τ` is
rational with a controlled denominator at every level:
`τ₀ = u/(2K²)`, and one dual step sends `τ = u/(2m)` (`0<τ≤1/4`, so `2u ≤ m`) to
`|T₁(-m/(2u))| = |w|/(2u)` with integer `w`, i.e. the denominator drops from `m` to `u ≤ m/2`.
Hence every level has `τ = 0` (geometric sum, closed form) or `τ ≥ 1/(2K²)`, so
`log₂(1/τ) ≤ 2 log₂ K + 1` and the kernel branch can run at scale `Lmax = 2 log₂ K + O(1)` with no
direct sum at all (dual length `⌊2nτ⌋ = 0` just makes the dual recursion free).

## Lean status
`FrequencyLocalized/ThetaTauRational.lean` (new, **not yet built**): `ThetaTauRat`,
`thetaTauRat_normalize`, `thetaTauRat_dual`, `ThetaTauRat.lower_bound`, `thetaTauRat_init`,
`thetaTauRat_dual_zero_or_lower`. Imported in `FrequencyLocalized.lean`.

## Update
`ThetaEvalNoDirect.lean` (new, unbuilt): `thetaEvalAux'`/`thetaEval'` without the direct-sum branch, `thetaEval'_error` (same bound), `thetaScaleOK_of_tauRat` / `thetaEval'_scaleOK`: every kernel call has scale `⌊log₂ K²⌋+1`. Steps 2 and the scale half of 3 below are done there; the cost ledger redo and the closed-form `τ=0` evaluator remain.

## Next steps
1. Build `ThetaTauRational` and fix diagnostics.
2. Change `thetaEvalAux`: replace the `2nτ < 1` direct-sum branch by the kernel step (error proof
   for dual length 0 should already follow from `thetaSum_approx_step`), keep `τ ≤ 0 → thetaSum n z 0`
   realised as the closed-form geometric/polynomial-weighted sum.
3. Redo `thetaEvalCostAux`/`thetaEvalCost_le` with `Lmax = 2⌊log₂ K⌋ + 2`, using step 1 for
   `kernelLog ≤ Lmax` at all levels; the `+ n` term disappears.
4. The `τ ≤ 0` case still costs `n` as a direct sum in the current ledger; it needs a closed-form
   evaluator for `∑ k^m e(a k)`, `k < n` (linear-phase discrete moment, `m ≤ D`).
