# FrequencyLocalized

This folder contains the live **direct frequency-localized** formalization of the
first-Riesz/divisor-sum algorithm. The public theorem namespaces are intentionally
kept source-compatible with the existing `DirichletDivisor` and
`DirichletDivisor.ThreeTen` declarations; only the Lean module paths are reorganized.

## Moved modules

| Module | Role |
|---|---|
| `Hyperbola`, `FourierB2`, `BoxSplineFourier` | Exact first-Riesz/Bernoulli reduction, Fourier expansion, and smoothing/Fourier bridge |
| `OscRegroup` | Frequency-first regrouping of the truncated oscillatory sum |
| `CorrWindow` | Finite spatial correction window and its cardinality bound |
| `FsDecayNeg`, `BandKernel` | Negative-exponent Gevrey/Fourier decay and the (v^{-2}) high-band kernel |
| `BandPoisson`, `BandWeight`, `BandTail` | Generic per-band Poisson identity, active telescoping high-band weight / Poisson identity, and one-sided stretched-exponential tail majorant |
| `Exponents`, `CubicBalance`, `CubicParameters`, `CubicQ3` | Parameter/exponent balance, shell scales, and cubic-coefficient bounds |
| `CubicMomentTable`, `CubicEnvelope`, `CubicTaylorTail` | Rounded cubic phase keys, residual envelope, and Taylor truncation groundwork |
| `CubicBlockLedger`, `CubicAggregateLedger`, `CubicDyadic`, `CubicGeneralWeight`, `CubicTotalCalls` | Per-sample and aggregate error, dyadic block counts, weighted error, and query-count ledgers |
| `BandPartition`, `BandCostRate` | Smooth middle-frequency cutoff and high-band exponent balance |
| `Costs`, `CostPlan`, `LowSide` | Counted-call cost ledger and the low-side Sladkey charge |

## Shared dependencies left in place

`Gevrey` and `FsDecay` remain general analytic infrastructure. Smoothing-defect,
box-spline, Bernoulli-reduction, and column-amplitude Poisson definitions remain in
`ThreeTen/`; the low-side recursion remains in `Sladkey/`. The moved modules reuse
these foundations instead of duplicating them.

The old module paths are retained as one-line import shims for existing dependents.
The root `DirichletDivisor.lean` now imports the consolidated
`DirichletDivisor.FrequencyLocalized` module.

## Intentionally not included

`BandPartition` contains both the older ([1,4]) `thetaBand`, retained for the middle-frequency
cutoff used by the cubic general-weight ledger, and the active ([2/3,2]) `highThetaBand`.
The latter is the exact difference `highThetaCut(v / 2) - highThetaCut(v)`; its finite dyadic
telescoping identity is proved by `highThetaBand_partition`. The old `BandWeight.bandWeight`
is still the raw-`eta` one-band kernel prototype. The active `highBandWeight` is
`highThetaBand(t/T) · t⁻²`; its support, (C^2) regularity, scaling identity, and per-band Poisson
identity are proved. The derivative of `highThetaBand` is explicitly
`-3 * eta (3*v - 5) + 6 * eta (6*v - 5)`, exposing the two rescaled Gevrey bumps. The remaining
analytic task is quantitative Fourier decay for the weighted kernel `highBandKernel`. The companion `BandPartitionSmooth` and its ([1,4]) `partWeight`
evaluator remain outside the active high-band construction.

The `Cubic*` modules preserve the current middle-frequency block arithmetic and its rounded-key /
sample-error prototype. They do **not** by themselves discharge the roadmap's external Hiary-style
cubic evaluator primitive or its certified per-query complexity. Treat them as reusable groundwork,
not a completed evaluator. The older `BandSmooth*` evaluator, lens/dual-table machinery, and
stationary-row endpoint tower remain available for historical comparison and independent reuse;
they are not silently treated as parts of the direct frequency-localized algorithm.

## Current queue

1. The active `highBandKernel` now has an exact `Fs (-1) (1/5)` transform-average identity and the quantitative bound `|κ(ξ)| ≤ (3/5)·2^20·exp(-(2/√6)√|ξ|)` in `BandWeight`.
2. `BandTail.highBand_model_tail_le` proves a uniform one-sided model-series bound using an `n⁻²` comparison. Next, connect the actual integer translates on each side of `N/a` to this model, sum the explicit `a/T` Poisson prefactors over bands and columns, and handle the (ab=N) central contribution exactly once.
3. Formalize cubic block factorization and the quartic Taylor remainder for middle frequencies.
4. **Low-frequency evaluator (`LowMode`, `LowModeEnvelope`, `LowModeBlockLedger`): done at the per-sample/per-block level.** `LowMode` bounds the raw cubic/quartic phase coefficients for `h ≤ L` and the Taylor order needed to absorb them to `N⁻²`; `LowModeEnvelope` is the `|δ₃| ≤ L` generalization of the middle band's weighted-Taylor-error lemma (`cubicShell_weightedTaylor_error_J8_low`); `LowModeBlockLedger` wires these into the *same* per-sample transfer theorem as the middle band (`lowShellSample_error_le`, `(4π+2)/N² · (B+k)`), but with the cubic key fixed at `q₃ = 0` — no rounding table and no external Hiary-style cubic-sum primitive are used or assumed for `h ≤ L`. Remaining: an aggregate (summed-over-calls) low-band error ledger analogous to `CubicAggregateLedger`, and folding the low-band term into the end-to-end total-calls bound (`CubicTotalCalls.cubic_total_calls_le` currently charges every `h ≤ H` uniformly at the middle-band rate, which already dominates the low band but does not yet exhibit the low band's cheaper, table-free cost separately).
5. Combine all regime errors and counted costs into the end-to-end (N^{3/10+o(1)}) ledger.
