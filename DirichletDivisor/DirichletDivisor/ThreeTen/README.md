# `ThreeTen/` — Lean formalization of the `N^{3/10+o(1)}` route

Target: `A_n = R(n+1)` (Hoying sum / first Riesz mean), via the partial-Riesz +
box-spline architecture of `notes/3-10_*.md`.  Convention as elsewhere in the repo:
classical inputs not in Mathlib (Lenstra–Pomerance factoring, DLMF-type bounds) are
hypotheses; **open research obligations are also hypotheses, and are labelled as such.**

## Files

| file | content | status |
|---|---|---|
| `Exponents.lean` | §6 balance: the four cost exponents meet at `3/10` at `(λ,y) = (3/10, 11/30)`; this point is the **unique** one with all four `≤ 3/10`; `max ≥ 3/10` always; `4/15` unreachable by tuning; side margins (`-1/3`, `-1/6`, `-1/5`, `1/15`) | proved |
| `Cone.lean` | §4 restricted-cone geometry: `a²Q ≤ 2X`, `QX ≤ B²`; cubic key range (4.3); curvature `(NaK⁸)² X² Q⁸ ≤ 2N²B¹⁴` (4.13); `α₃²`, `α₄²` identities; `N/(XQ⁴) ≤ N^{-1/3}` at `Q = N^{4/15}` | proved |
| `SmoothDefect.lean` | §2 for any mean-zero probability measure supported in `[-L,L]`: defect `E` vanishes off `(-L,L)`, `0 ≤ E ≤ L`; exact smoothing-correction identity (2.2) for any finite ramp family, and over divisor pairs (`partialRiesz_smoothing_correction`), sign `smoothed − sharp = +ΣE ≥ 0` | proved |
| `Costs.lean` | `Polylog`, bridge to `CostBound`; `shellCost` (4.8)–(4.10) and `shellCost_le : ≤ 4 N^{3/10} P` for every shell `X ≤ N^{2/5}P`; `low_exponent : √(N^{1/3})√(N^{4/15}) = N^{3/10}` | proved |
| `LowSide.lean` | `lowSide_charge_at_balance`: the already-proved Sladkey spine charge instantiated at `t = N^{1/3}`, frontier `P ≤ N^{4/15}` ⇒ `≤ 4 N^{3/10}(1 + log N / 2)` | proved (from existing `Sladkey/LowProductSpineLength`) |
| `Conditional.lean` | `ThreeTenData` + `correct_and_fast`: rounding gives `a(n)`, and total cost `≤ C_ε N^{3/10+ε}` — the exponent is derived from the structural cost model, not assumed | proved, conditional on the fields below |

Nothing here has been compiled in the authoring environment (no toolchain there); first
build may need small fixes.

## What `ThreeTenData` still assumes

Classical (allowed): `hfactor` — factoring in `N^{o(1)}` expected time.

Open (the remaining research/write-up items, from `3-10_conditional_case.md` §7 and
`3-10_analytic_pipeline_checks.md` §5):

1. **`herr` — the global ledger.** Bundles:
   * exact decomposition: partial-Riesz ↔ low forest with frontier `P = Q = N^{4/15}`
     (exact-once coverage verified numerically, `3-10_low_forest_real_recursion.md` §2;
     the *correction-specific* traversal is not yet tied to the forest);
   * finite-interval B-process incl. the `a = Y` Fresnel endpoint with a certified
     remainder (`3-10_finite_interval_bprocess.md` §6);
   * dual tail from the box-spline multiplier;
   * Chebyshev/table approximation and bit precision.
2. **`hhigh`** — that the block evaluator's work really is `Pf · Σ shellCost` (the
   cost model of the cubic table on the restricted cone; the analytic validity of the
   cubic truncation is `Cone.lean`).
3. **`hlow`** — that the correction's low traversal is the `m ≤ P` forest with the
   `hLeaves`/`hSpines` certificates of `lowSide_charge_at_balance`.
4. **`hend`, `helem`** — endpoint rows polylog each; elementary terms polylog
   (harmonic numbers need an asymptotic evaluation, not `Y` additions).

## Suggested next steps

* Pair-level → `d_Y(m)` form of (2.2), and the count `#{m : |N − m| < L} ≤ 2L + 1`
  to discharge the shape of `hcorr`.
* Box spline `ψ_L` as an instance of `CompactMeanZero` (r-fold convolution of uniform
  measures; mean zero by symmetry, support `[-L, L]`).
* Replace `hlow` by a statement about an explicit `truncRun` (Paired/) forest.
* Replace `herr` by a ledger structure with one field per error source, as in
  `CostLedger.lean`.
