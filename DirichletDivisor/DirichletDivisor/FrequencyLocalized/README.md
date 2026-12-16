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
| `MomentOracle`, `LowModeMomentBlock`, `CubicShellMomentBlock`, `ExpTaylorMass` | Exact low / middle prefix-moment expansions and oracle-error ledgers; a structural coefficientwise majorant for weighted exponential-Taylor polynomials, reducing coefficient-mass estimates to explicit bounds on the residual majorant |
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

2. **High-band spatial lattice tail: in progress.** `BandTail` contains the shifted model bound, active-kernel ray estimate, two-sided estimate, the `a/T`-weighted form, finite dyadic aggregation, floor-centered reindexing, absolute summability, and the full-lattice Poisson `HasSum`. The user has build-validated the Poisson-to-full-lattice bridge through commit `4ab195f`. Commits `db8be07` / `616f70c` add the actual column fractional part `αₐ = {N/a}`, the correct band sequence `Tⱼ=H·2^(j+1)` and the sharper `Y²/H · K(U)` tail envelope, the exact Poisson identity in `(N-ab)/a) coordinates, and the cutoff equivalence `aU/T ≤ |N-ab|`; pending local `lake build`. Commit `87b438c` / `e0b6210` further identify both floor-centered rays with their exact arithmetic translates, including the negative right ray via kernel evenness; pending local build. Commit `2a6d2a0` adds the uniform common-radius bound `aU/T≤YU/H` and proves that an interior integer translate has `b>0` whenever `YU/H<N`. Commit `5a04dc9` turns that positive translate into a natural product `a·b.toNat` and proves membership in `CorrWindow.window`; these newest lemmas are pending local build. Still open: connect the window membership to the once-per-product factorization/counting ledger and combine it with the tail envelope.

3. **Middle modes: Taylor block and oracle interface are formalized; the evaluator remains open.** `CubicShellMomentBlock` proves the exact prefix-moment expansion with `D+1 = 24 log₂ N + 7694` moments, plus the oracle-accuracy / weighted aggregate transfer under an evaluator hypothesis `eval` and coefficient-mass bound `Cc`. The new `ExpTaylorMass` module proves a structural coefficient-majorant theorem: under shell bounds on the rounded residual coefficients, `λ`, and `β`, it gives `∑‖cₘ‖ ≤ (|B|+|K|) exp(2π(Λ+2))`. The remaining work is to discharge those hypotheses uniformly on the actual dyadic blocks and instantiate a certified Hiary-style cubic evaluator for `|q₃| ≲ K`, with polynomial weights, precision, and polylogarithmic query cost.

4. **Low modes: aggregate error and call ledgers are in source; moment evaluation remains open.** `LowModeAggregateLedger` proves the aggregate Taylor error bound `≤ 1/N`, and `LowModeTotalCalls` separates the cheaper table-free low-band call charge. `LowModeMomentBlock` gives the exact quadratic-prefix-moment expansion (`q₃ = 0`) with `D+1 = 672L + 24 log₂ N + 6734` moments, together with the oracle-accuracy transfer and the same `≤ 1/N` aggregate under an explicit precision budget. `ExpTaylorMass` now provides the generic bound `∑‖cₘ‖ ≤ (|B|+|K|) exp(2π(L+2))` once the low-shell residual hypotheses are supplied. Still needed: a polylog-time quadratic prefix-moment evaluator and a uniform verification of the majorant hypotheses over the actual low-mode blocks.

5. **End-to-end:** combine high-mode interior and tail, middle-mode, low-mode, small-column (`a < X₀`), and Sladkey low-forest contributions into one error bound `≤ 1/N` and total deterministic runtime `N^{3/10+o(1)}`.