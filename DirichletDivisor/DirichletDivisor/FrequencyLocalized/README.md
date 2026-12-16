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
| `CorrWindow` | Finite spatial correction window, once-per-product factorization set, and exact divisor-pair fibers |
| `FsDecayNeg`, `BandKernel` | Negative-exponent Gevrey/Fourier decay and the (v^{-2}) high-band kernel |
| `BandPoisson`, `BandWeight`, `BandTail`, `HighBandTailRate`, `HighBandWindowCost` | Active high-band Poisson identity and integer lattice, kernel decay / spatial tails, the large-`N` `≤1/N` tail envelope, and once-per-window interior factorization count |
| `Exponents`, `CubicBalance`, `CubicParameters`, `CubicQ3` | Parameter/exponent balance, shell scales, and cubic-coefficient bounds |
| `CubicMomentTable`, `CubicEnvelope`, `CubicTaylorTail` | Rounded cubic phase keys, residual envelope, and Taylor truncation groundwork |
| `CubicBlockLedger`, `CubicAggregateLedger`, `CubicDyadic`, `CubicGeneralWeight`, `CubicTotalCalls` | Per-sample and aggregate error, dyadic block counts, weighted error, and query-count ledgers |
| `LowMode`, `LowModeEnvelope`, `LowModeBlockLedger` | Table-free low-frequency Taylor absorption (`q₃=0`), weighted envelope, and per-sample / per-block error transfer |
| `MomentOracle`, `LowModeMomentBlock`, `CubicShellMomentBlock` | Exact prefix-moment expansion of the low / middle Taylor blocks (`D+1 = 672L+24log₂N+6734`, resp. `24log₂N+7694` moments), the oracle-accuracy transfer `ε·∑‖c_m‖`, and the `1/h²`-weighted aggregate `2·#blocks·ε·Cc` with its `≤ 1/N` precision budget |
| `BandPartition`, `BandCostRate` | Smooth middle-frequency cutoff and high-band exponent balance |
| `ExpTaylorMass`, `CoeffMass`, `OraclePrecision` | Coefficient mass `∑‖c_m‖ ≤ (|B|+|K|)·exp(2π(Lam+2))` of the weighted Taylor polynomials (`Lam = 1/2` middle, `Lam = L` low), its instantiation as `hCc` on the dyadic block family (`B + K_X ≤ 2Y`), and the closed `≤ 1/N` oracle ledgers whose only remaining hypothesis is the evaluator accuracy `ε` |
| `LowMidOracleLedger` | Low + middle band assembled: total prefix-moment queries `≤ 6N^{3/10}(log₂Y+1)·(D_low+D_mid+2)` and combined weighted oracle error `≤ 2/N`; evaluator `eval`, accuracy `ε`, and per-query polylog cost remain hypotheses |
| `LowMidEvalCost` | With `L = ⌈(log N)^C⌉`, the low+middle evaluator query count is `≤ 300000·N^{3/10}(log N)^{C+2}`; times any per-query cost `c` gives the total evaluator cost (evaluator itself still a hypothesis) |
| `LowEvaluatorContract` | `LowEvaluatorFamily`: the exact accuracy (`1/(N·Cc·S)`) and polylog-cost contract a low-band quadratic evaluator must meet; proves it closes the low-band oracle error `≤ 1/N` and costs `300000·K0·N^{3/10}(log N)^{C+2+j}`. The evaluator is not constructed |
| `QuadMomentBridge` | Dictionary steps 1-2 of the evaluator-contract note, exact: key reduction mod `K`, `K²`; endpoint phase `=1`; `F(K,j;q₁/K,q₂/K²) = moment + 1`; `quadMomentSpec_of_paper` turns a paper-form evaluator (accuracy on `a,b∈[0,1)`) into `QuadMomentSpec` |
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
proves the exact `Fs (-1) (1/5)` transform-average identity and the quantitative stretched-
exponential decay of `highBandKernel`. `BandTail` reindexes the full Poisson lattice and splits it into
floor-centered rays with exact arithmetic tail cutoffs. `HighBandWindowCost` proves the finite
ray-to-pair bijection, the shared product-fiber regrouping across all finite active bands, and the
exact harmonic-side interior-plus-signed-tail decomposition. The large-`N` absolute tail majorant
is `≤1/N` after choosing `U=9(log N)^2`. The signed-tail transfer is now proved:
`highBand_all_columns_arithmetic_tail_abs_le_inv` bounds the aggregate signed remainder by
`1/N`, and `highBand_all_columns_harmonic_eq_product_fibers_error_le_inv` gives the finite
high-mode harmonic sum as the shared product-fiber sum plus that error. The elementary uniform divisor bound `τ(m)≤C_ε m^ε` is build-validated in `HighBandWindowCost`. Commits `bcc328b`, `34bf939`, `9bcf5be`, `a7908a7`, and `1d3d4dc` add the repeated-`Nat.minFac` count with a setup/termination unit, prove it is bounded by `τ(m)`, transfer each cofactor's cost to the original-input envelope, and integrate the subpower cost proxy with the high-band work ledger; the user build-validated this arithmetic repeated-call layer on 2026-12-16. The remaining gap is to compose the external `Nat.minFac` Turing machine into a complete-factorization machine and charge actual bit-level divisor-list generation. The companion `BandPartitionSmooth` and its ([1,4]) `partWeight`
evaluator remain outside the active high-band construction.

The `Cubic*` modules preserve the current middle-frequency block arithmetic and its rounded-key /
sample-error prototype. They do **not** by themselves discharge the roadmap's external Hiary-style
cubic evaluator primitive or its certified per-query complexity. Treat them as reusable groundwork,
not a completed evaluator. The older `BandSmooth*` evaluator, lens/dual-table machinery, and
stationary-row endpoint tower remain available for historical comparison and independent reuse;
they are not silently treated as parts of the direct frequency-localized algorithm.

## Current queue

1. **High-band kernel and Poisson lattice.** `BandWeight` proves the active-kernel transform average and stretched-exponential decay. `BandTail` reindexes the actual Poisson `HasSum` as the full bilateral integer lattice, with the zero-argument translate included exactly once. The user has build-validated this full-lattice bridge.

2. **High-band interior/tail split and finite assembly: in progress.**
   * `BandTail` identifies the actual column fraction `{N/a}`, both centered rays with their arithmetic translates `kappa((T/a)(N-a*b))`, and the exact cutoff equivalence `a*U/T <= |N-a*b|`. The active scales are `T_j = H*2^(j+1)`.
   * `highBand_column_arithmetic_lattice_tail_le` rewrites the two-sided spatial tail entirely in `N-a*b` coordinates. `highBand_arithmetic_actual_columns_dyadic_tail_le` sums these actual arithmetic tails over columns and all finite active bands, with envelope `Y^2/H * K(U)`. `HighBandWindowCost.highBand_arithmetic_actual_columns_tail_le_inv` composes it with `HighBandTailRate` to obtain `<=1/N` beyond an explicit threshold.
   * `CorrWindow.windowPairSet` and `windowProductSet` group finite divisor pairs by their product, with exact fiber size `dYX(Y,X,m)`. Every positive interior translate and every central divisor pair `a*b=N` with `a<=Y` is in the same finite pair set. The central integer `N` is a single member of the common factorization call window.
   * `HighBandWindowCost.highBand_factorization_calls_le_balanced` proves the once-per-window count `#calls <= N^(3/10)*(18(log N)^2+1)`. The exact pair-fiber identity recovers restricted divisors after each product is factored once.
   * `BandPartition.highBand_transition_plus_bands_eq_one` and `HighBandWindowCost.highBand_weight_partition` / `highBand_finite_harmonic_weight_partition` prove the middle-transition plus active-band partition, including the inverse-square weight and finite-harmonic form.
   * `highBand_column_poisson_identity_on_support` chooses canonical support endpoints `floor(2T/3)` and `ceil(2T)`. `highBand_column_finite_dyadic_poisson_identity` and `highBand_all_columns_finite_dyadic_poisson_identity` package the exact arithmetic Poisson identities across all finite bands and columns.
   * **Build-validated finite assembly (2026-12-16):** `highBand_band_interior_pairSet_eq_ray_image` is the exact finite ray-to-pair bijection. `highBand_band_interior_weighted_sum_eq_ray_prefixes` and `highBand_band_ray_prefixes_eq_product_fibers` identify one band's weighted interior with its product fibers; `highBand_all_bands_ray_prefixes_eq_product_fibers` reuses the same call window across all finite bands. `highBand_all_columns_lattice_eq_product_fibers_add_arithmetic_tails` and `highBand_all_columns_harmonic_eq_product_fibers_add_arithmetic_tails` give the full finite harmonic sum as the shared once-per-product interior plus signed arithmetic tails. The central `m=N` fiber is included in the ordinary call window.
   * **Build-validated signed-tail transfer (2026-12-16):** `highBand_column_band_arithmetic_tail_abs_le` transfers the raywise absolute majorant to each signed column/band tail; `highBand_all_columns_arithmetic_tail_abs_le_inv` gives the aggregate signed bound `≤1/N`; and `highBand_all_columns_harmonic_eq_product_fibers_error_le_inv` gives the harmonic-side product-fiber approximation with error `≤1/N`.
   * **Current cost step (build-validated 2026-12-16):** `CorrWindow.dYX_le_divisor_card` proves each restricted divisor fiber is bounded by `τ(m)`; `highBand_factorization_pair_card_le_sum_divisor_counts` gives the exact sum over distinct products. `highBandFiniteBandCount N = Nat.clog 2 N` covers every `h≤N` at balanced H, and `highBand_finite_band_count_add_one_le_log` bounds `J+1` logarithmically. The user build-validated the window interface: each call input satisfies `0<m<2N`, Mathlib's exact divisor product formula is recorded, and pointwise `C*m^ε` bounds transport uniformly to `C*(2N)^ε`.
   * **Output-sensitive cost refinement (commit `e4f2076`, awaiting local build):** charge each product once for the combined factorization + divisor-list generation + band-filtering package. Then `highBand_factorization_work_le_balanced_log_count_of_package_rpow_envelope` needs only one pointwise `C*m^ε` bound for this complete package, rather than separate factorization and divisor-count estimates. The follow-on window-radius estimate (commits `ff39e99` and `1da9f96`, awaiting local build) derives the needed radius `<N` condition eventually from the balanced exponents and `log N=o(N^(1/4)). `bd58b59` fixes the asymptotics namespace; `7b4adf4` adds `highBand_factorization_work_eventually_balanced_log_count_of_package_rpow_envelope`, removing separate radius and small-N hypotheses by choosing one sufficiently large threshold. The user build-validated commits `dbff951` and `3b2a77d` on 2026-12-16. The output-sensitive per-product package ledger and eventual balanced window-radius estimate are now green, with no separate radius or small-N side conditions in the final theorem. **Build-validated divisor bound (2026-12-16):** commits `9db1b30`, `ae74e2f`, `0862d96`, `238bb31`, `1e0f33e`, `3bad8bb`, `8ed522f`, `2f935fe`, `b93c4a8`, and `4072343` establish the Euler-product identity and elementary small/large prime bounds, yielding a uniform `τ(n)≤C_ε n^ε` theorem. The high-band work theorem now removes the independent divisor-count hypothesis. The remaining gap is machine-level composition of the external `Nat.minFac` routine into complete factorization, plus a bit-cost implementation of divisor-list generation. **New arithmetic reduction (commits `bcc328b`, `34bf939`, `9bcf5be`, `a7908a7`, and `1d3d4dc`; awaiting build):** the repeated extraction count plus one setup/termination unit is bounded by `τ(m)`; every smaller cofactor inherits the original-input `m^ε` per-call envelope, giving an `m^(2ε)` repeated-call proxy that is fed into the existing high-band balanced work theorem. Commits `b1b37f7` and `32dd0bc` expose Mathlib's `Nat.primeFactorsList` recurrence as the explicit factorization output, proving prime entries, product reconstruction, sortedness, and the exact output-length count. Commit `d79ef1d` adds a divisor-expansion operation-count proxy bounded by `τ(m)(Ω(m)+1)`, proves it subpower, and integrates it with repeated extraction and band filtering in the high-band work theorem. Commits `d79ef1d` and `c3c08bc` strengthen the divisor-expansion charge to include schoolbook `O((log m)^2)` bit cost per partial product and prove a uniform `m^ε` envelope. The explicit output and bit-cost additions await a fresh build. Commit `b095614` adds one schoolbook binary quotient-update charge per repeated `Nat.minFac` call and integrates it with the per-call machine cost and divisor-expansion bit cost in the full high-band work theorem. These new output and bit-cost layers await a fresh local build. Commit `33111e3` normalises the half-epsilon exponent conversions in the new combined envelopes. The explicit output and bit-cost additions through that commit await a fresh local build. The remaining gap is the concrete composition of the external Turing machine and a proof of the wrapper's machine overhead. This is not yet a Turing-machine composition proof.

3. **Middle modes: Taylor block and oracle interface are formalized; the evaluator remains open.** `CubicShellMomentBlock` proves the exact prefix-moment expansion with `D+1=24 log2 N+7694` cubic moments. `CoeffMass` proves the dyadic-block coefficient-mass bound `Cc=2Y*exp(2*pi*(1/2+2))`, and `OraclePrecision.cubicShell_oracle_error_le_inv_closed` closes the weighted oracle error at `<=1/N` under one evaluator-accuracy hypothesis. The remaining analytic input is a certified Hiary-style cubic prefix-moment evaluator for `|q3|<=K`, with polynomial weights and polylogarithmic query cost.

4. **Low modes: aggregate error and call ledgers are in source; quadratic evaluator remains open.** `LowModeAggregateLedger` proves the aggregate Taylor error `<=1/N`, and `LowModeTotalCalls` separates the cheaper low-band call charge. `LowModeMomentBlock` expands the low Taylor block into `D+1=672L+24 log2 N+6734` quadratic prefix moments (`q3=0`). `CoeffMass` and `OraclePrecision.lowShell_oracle_error_le_inv_closed` provide the coefficient-mass and precision ledger; only a polylog-time quadratic prefix-moment evaluator remains.

5. **End-to-end:** combine high-mode interior and tail, middle-mode, low-mode, small-column (`a<X0`), and Sladkey low-forest contributions into one error bound `<=1/N` and total deterministic runtime `N^(3/10+o(1))`.

### Named low/middle evaluator contracts

`OracleContract.lean` names the external accuracy inputs as `QuadMomentSpec` and `CubicMomentSpec`, proves the rounded cubic key is in the implementation's `|q₃| ≤ 2K` range, and derives the closed `≤ 1/N` low- and middle-band oracle ledgers from those specifications. The associated research note `notes/3-10_low_mid_evaluator_contract.md` compares these contracts with Hiary's stated theorem ranges and records the still-open factor-two sub-blocking and precomputation-cost checks. These are accuracy contracts, not an evaluator implementation or a polylogarithmic-time proof.
