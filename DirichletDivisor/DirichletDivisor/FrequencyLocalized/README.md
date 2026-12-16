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
| `BandPoisson`, `BandWeight`, `BandTail` | Generic and active high-band Poisson identities, exact active-kernel transform / decay, and model-series tail bounds with shifts, the `a/T` prefactor, and finite dyadic column aggregation |
| `Exponents`, `CubicBalance`, `CubicParameters`, `CubicQ3` | Parameter/exponent balance, shell scales, and cubic-coefficient bounds |
| `CubicMomentTable`, `CubicEnvelope`, `CubicTaylorTail` | Rounded cubic phase keys, residual envelope, and Taylor truncation groundwork |
| `CubicBlockLedger`, `CubicAggregateLedger`, `CubicDyadic`, `CubicGeneralWeight`, `CubicTotalCalls` | Per-sample and aggregate error, dyadic block counts, weighted error, and query-count ledgers |
| `LowMode`, `LowModeEnvelope`, `LowModeBlockLedger` | Table-free low-frequency Taylor absorption (`q₃=0`), weighted envelope, and per-sample / per-block error transfer |
| `MomentOracle`, `LowModeMomentBlock`, `CubicShellMomentBlock` | Exact prefix-moment expansion of the low / middle Taylor blocks (`D+1 = 672L+24log₂N+6734`, resp. `24log₂N+7694` moments), the oracle-accuracy transfer `ε·∑‖c_m‖`, and the `1/h²`-weighted aggregate `2·#blocks·ε·Cc` with its `≤ 1/N` precision budget |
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
`-3 * eta (3*v - 5) + 6 * eta (6*v - 5)`, exposing the two rescaled Gevrey bumps. `BandWeight`
now proves the exact `Fs (-1) (1/5)` transform-average identity and the quantitative stretched-
exponential decay of `highBandKernel`; the remaining high-band work is spatial lattice-tail
reindexing, summing the Poisson prefactors, and central-mode bookkeeping. The companion `BandPartitionSmooth` and its ([1,4]) `partWeight`
evaluator remain outside the active high-band construction.

The `Cubic*` modules preserve the current middle-frequency block arithmetic and its rounded-key /
sample-error prototype. They do **not** by themselves discharge the roadmap's external Hiary-style
cubic evaluator primitive or its certified per-query complexity. Treat them as reusable groundwork,
not a completed evaluator. The older `BandSmooth*` evaluator, lens/dual-table machinery, and
stationary-row endpoint tower remain available for historical comparison and independent reuse;
they are not silently treated as parts of the direct frequency-localized algorithm.

## Current queue

1. **High-band kernel: complete.** `BandWeight` proves the exact transform average through `Fs (-1) (1/5)` and the bound `|κ(ξ)| ≤ (3/5)·2^20·exp(-(2/√6)√|ξ|)`.
<<<<<<< HEAD
2. **High-band spatial tail: in progress.** \`BandTail\` contains the shifted model bound, ceiling-indexed one-sided lattice estimate, actual active-kernel ray estimate, two-sided estimate, the (a/T)-weighted form, and fixed-band column aggregation. The user has build-validated that layer through commit \`0318b8b\`. Commit \`7ce7d4d\` adds active-kernel evenness, exact centered-left / centered-right argument identities for \(x=z+\alpha\), and the finite \(\sum_{a\le Y}a/T\le Y^2/T\) prefactor lemma; it is pending the next local build. Still open are reindexing the actual \`poisson_highBandWeight\` HasSum into the floor-centered lattice, identifying \(\alpha_a=N/a-\lfloor N/a\rfloor\), combining dyadic bands, and central-mode bookkeeping exactly once.
3. **Middle modes:** block factorization and quartic Taylor remainder are in `CubicBlockLedger`/`CubicEnvelope`. `CubicShellMomentBlock` now gives the exact moment expansion of the middle Taylor block and the oracle-accuracy ledger (`cubicShellOracle_weighted_error_le_inv`) with the evaluator `eval` as an explicit hypothesis. Still open: instantiate `eval` with the certified Hiary-style cubic-sum theorem (coefficient range `|q₃| ≲ K`, precision, query cost) and bound `∑‖c_m‖ ≤ Cc`.
4. **Low modes: complete.** `LowMode`, `LowModeEnvelope`, and `LowModeBlockLedger` prove the table-free `q₃ = 0` per-sample / per-block transfer theorem (`lowShellSample_error_le`, the same `(4π+2)/N² · (B+k)` bound as the middle band) and the `R·L·polylog(N)` call bound, with no cubic rounding table and no external Hiary-style cubic-sum primitive for `h ≤ L`. `LowModeAggregateLedger` mirrors `CubicAggregateLedger` over `h ∈ [1,L]` instead of `[1,H]`, reusing `CubicAdmissibleSample` and the harmonic-tail/column-sum lemmas, and proves the same `≤ 1/N` conclusion (`lowBlockSamples_weighted_error_le_inv`). `LowModeTotalCalls` folds the low-band charge into the end-to-end total-calls bound: `cubic_total_calls_low_separated_le` rewrites `CubicTotalCalls.cubic_total_calls_le`'s uniform `H`-rate block-query term as `(low-band charge) + (rest)` and bounds the isolated low-band summand at its own cheaper, table-free `L`-rate (`low_mode_charge_isolated_le`, `≤ 3 L (log₂ Y + 1) N^{3/10}`) — an accounting refinement on top of the existing budget, not a new exponent. `LowModeMomentBlock` adds the exact moment expansion of the low Taylor block (`lowShellTaylorBlock_eq_momentSum`), so the only object an evaluator must supply is the **quadratic** (`q₃ = 0`) prefix moment `μ_m`, `m ≤ D = O(L+log N)`; the low band needs no cubic primitive but *does* need a polylog quadratic-moment evaluator (an explicit hypothesis `eval` in `lowShellOracle_weighted_error_le`) and the coefficient-mass bound `∑‖c_m‖ ≤ Cc`.
=======
2. **High-band spatial tail: in progress.** `BandTail` contains the shifted model bound, ceiling-indexed one-sided lattice estimate, actual active-kernel ray estimate, two-sided estimate, the $a/T$-weighted form, fixed-band column aggregation, finite dyadic aggregation, floor-centered fractional-part specialization, and summability / full-lattice `HasSum` results. The user has build-validated the centered-ray / column-prefactor layer through commit `341def3`. Commits `a42d0f6` and `4634e84` add `highBandKernelTailFactor`, `highBand_kernel_column_sum_tail_prefactor_le`, and `highBand_kernel_dyadic_column_sum_tail_le`, giving the finite envelope $2Y^2/H\cdot K(U)$ for $T_j=H2^j$, $0\le j<J$; pending local build. Commit `fbf1fa7` adds the floor-fraction decomposition, $0\le\alpha<1$ bounds, floor-centered ray identities, and `highBand_kernel_floor_lattice_tail_le`; pending local build. Commit `e436541` proves absolute summability of nonnegative-offset rays and both floor-centered rays; pending local build. Commit `aa90951` proves `highBand_kernel_floor_lattice_hasSum`, reindexing the full $ℤ$ lattice unconditionally as the sum of the two floor-centered rays; pending local build. Still open: connect this full-lattice `HasSum` to the actual `poisson_highBandWeight` `HasSum`, with its paired $x\pm(k+1)$ shifts and separately isolated zero-shift term; match the exact band range $j\ge1$; and reconcile the central $ab=N$ contribution exactly once.
3. **Middle modes:** complete the cubic block factorization and quartic Taylor remainder, then specify the certified Hiary-style cubic-sum interface for this regime.
4. **Low modes: complete.** `LowMode`, `LowModeEnvelope`, and `LowModeBlockLedger` prove the table-free `q₃ = 0` per-sample / per-block transfer theorem (`lowShellSample_error_le`, the same `(4π+2)/N² · (B+k)` bound as the middle band) and the `R·L·polylog(N)` call bound, with no cubic rounding table and no external Hiary-style cubic-sum primitive for `h ≤ L`. `LowModeAggregateLedger` mirrors `CubicAggregateLedger` over `h ∈ [1,L]` instead of `[1,H]`, reusing `CubicAdmissibleSample` and the harmonic-tail/column-sum lemmas, and proves the same `≤ 1/N` conclusion (`lowBlockSamples_weighted_error_le_inv`). `LowModeTotalCalls` folds the low-band charge into the end-to-end total-calls bound: `cubic_total_calls_low_separated_le` rewrites `CubicTotalCalls.cubic_total_calls_le`'s uniform `H`-rate block-query term as `(low-band charge) + (rest)` and bounds the isolated low-band summand at its own cheaper, table-free `L`-rate (`low_mode_charge_isolated_le`, `≤ 3 L (log₂ Y + 1) N^{3/10}`) — an accounting refinement on top of the existing budget, not a new exponent.
>>>>>>> 30d735772ca848d6d3fd0c3d2b5929df9cabc8ec
5. **End-to-end:** combine every regime's error and counted cost into the `N^(3/10+o(1))` ledger.
