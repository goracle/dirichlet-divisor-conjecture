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
| `BandPoisson`, `BandWeight`, `BandTail`, `HighBandTailRate`, `HighBandWindowCost`, `HighBandMachineContract`, `HighBandRestartTrace` | Active high-band Poisson identity and integer lattice, kernel decay / spatial tails, the large-`N` `≤1/N` tail envelope, and once-per-window interior factorization count |
| `Exponents`, `CubicBalance`, `CubicParameters`, `CubicQ3` | Parameter/exponent balance, shell scales, and cubic-coefficient bounds |
| `CubicMomentTable`, `CubicEnvelope`, `CubicTaylorTail` | Rounded cubic phase keys, residual envelope, and Taylor truncation groundwork |
| `CubicBlockLedger`, `CubicAggregateLedger`, `CubicDyadic`, `CubicGeneralWeight`, `CubicTotalCalls` | Per-sample and aggregate error, dyadic block counts, weighted error, and query-count ledgers |
| `LowMode`, `LowModeEnvelope`, `LowModeBlockLedger` | Table-free low-frequency Taylor absorption (`q₃=0`), weighted envelope, and per-sample / per-block error transfer |
| `MomentOracle`, `LowModeMomentBlock`, `CubicShellMomentBlock`, `CubicSubblockMoment` | Exact prefix-moment expansion of the low / middle Taylor blocks (`D+1 = 672L+24log₂N+6734`, resp. `24log₂N+7694` moments), the oracle-accuracy transfer `ε·∑‖c_m‖`, and the `1/h²`-weighted aggregate `2·#blocks·ε·Cc` with its `≤ 1/N` precision budget |
| `BandPartition`, `BandCostRate` | Smooth middle-frequency cutoff and high-band exponent balance |
| `ExpTaylorMass`, `CoeffMass`, `OraclePrecision` | Coefficient mass `∑‖c_m‖ ≤ (|B|+|K|)·exp(2π(Lam+2))` of the weighted Taylor polynomials (`Lam = 1/2` middle, `Lam = L` low), its instantiation as `hCc` on the dyadic block family (`B + K_X ≤ 2Y`), and the closed `≤ 1/N` oracle ledgers whose only remaining hypothesis is the evaluator accuracy `ε` |
| `LowMidOracleLedger` | Low + middle band assembled: total prefix-moment queries `≤ 6N^{3/10}(log₂Y+1)·(D_low+D_mid+2)` and combined weighted oracle error `≤ 2/N`; evaluator `eval`, accuracy `ε`, and per-query polylog cost remain hypotheses |
| `LowMidEvalCost` | With `L = ⌈(log N)^C⌉`, the low+middle evaluator query count is `≤ 300000·N^{3/10}(log N)^{C+2}`; times any per-query cost `c` gives the total evaluator cost (evaluator itself still a hypothesis) |
| `LowEvaluatorContract` | `LowEvaluatorFamily`: the exact accuracy (`1/(N·Cc·S)`) and polylog-cost contract a low-band quadratic evaluator must meet; proves it closes the low-band oracle error `≤ 1/N` and costs `300000·K0·N^{3/10}(log N)^{C+2+j}`. The evaluator is not constructed |
| `MidEvaluatorContract` | The middle-band counterpart of `LowEvaluatorContract`: `MidEvaluatorFamily` packages the exact accuracy (`1/(N·Cc·S)`, `Cc` at `Lam=1/2`) and polylog-cost contract a middle-band cubic evaluator must meet (no `C` cutoff parameter — every `h≤cubicCutoff N` is charged), proves it closes the middle-band oracle error `≤ 1/N`, and bounds its query cost at `300000·K0·N^{3/10}(log N)^{2+j}`. The evaluator is not constructed |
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
high-mode harmonic sum as the shared product-fiber sum plus that error. The elementary uniform divisor bound `τ(m)≤C_ε m^ε` is build-validated in `HighBandWindowCost`. Commits `bcc328b`, `34bf939`, `9bcf5be`, `a7908a7`, and `1d3d4dc` add the repeated-`Nat.minFac` count with a setup/termination unit, prove it is bounded by `τ(m)`, transfer each cofactor's cost to the original-input envelope, and integrate the subpower cost proxy with the high-band work ledger; the user build-validated this arithmetic repeated-call layer on 2026-12-16. The user has build-validated the single-call subexponential bit-time bridge and its arithmetic-ledger instantiation through `99c681d`. `HighBandMachineContract` packages the external single-call implementation as a finite-alphabet `TM2ComputableInTime encodeNat encodeNat Nat.minFac` object, ties its encoded-input time to the `Nat.size` cost used by the ledger, and exposes the exact terminal-state contract: only the designated output stack is nonempty, containing `encodeNat (Nat.minFac m)`; all other stacks are empty and the finite internal state has returned to its initial value. `HighBandRestartTrace` now records an actual timed TM2 execution at each successive cofactor, proves that the emitted factors equal `Nat.primeFactorsList` and multiply to the original input, and proves that the total restarted-call time is `O(n^η)` for every positive η under the external subexponential single-call hypothesis. It also includes a call-count argument: every emitted factor is at least two, so `calls ≤ Nat.log 2 n < Nat.size n`. The output-buffer theorem `encodedFactorStorageCells_le_size_mul_size_add_one` gives the quadratic bound `Nat.size n * (Nat.size n + 1) ≤ 2 * Nat.size n^2`; the user confirmed it, along with the restart trace and call-count results, in the green build through `bf4822f`. New source commit `fc96c14` sharpens this to the linear bound `encodedFactorStorageCells ≤ 3 * Nat.size n` using the product of all emitted primes; that strengthening awaits local build validation. The arithmetic charges for repeated extraction, quotient updates, and divisor-list generation are in source; the only remaining high-band implementation gap is the TM2 composition of repeated `Nat.minFac` calls into a complete-factorization machine, with its wrapper/runtime overhead. The companion `BandPartitionSmooth` and its ([1,4]) `partWeight`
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
   * **Build-validated arithmetic/bit-cost model (2026-12-16):** the high-band ledger includes repeated Nat.minFac extraction, the exact Mathlib primeFactorsList output contract, divisor-expansion tree operations with schoolbook partial-product bit costs, one binary quotient update per extraction, and all finite-band filters. These are integrated into the eventual balanced high-band work theorem. The user confirmed a full green build through commit 33111e3; divisor-list bit generation and quotient updates are therefore not open ledger items.
   * **Build-validated cubic subblock coefficient reduction (de4decf):** the ceil/floor split K₁=ceil(K/2), K₂=floor(K/2) has both pieces satisfying 2Kᵢ²≤K² for K≥3. The generalized squared-ratio lemma turns the parent |q₃|≤2K estimate into the Hiary-compatible subblock coefficient cap on each half. The user confirmed that de4decf is included in the green full-repository build.
   * **Single-call minFac bit-time bridge (build-validated through 99c681d):** HighBandSubexponentialBitTime captures the external machine's uniform Cₖ·2^(n/k) input-bit bound. HighBandWindowCost identifies encodeNat length with Nat.size, converts that bound into a pointwise Cε·m^ε per-call envelope, and instantiates the existing arithmetic work ledger with the encoded cost.
   * **Remaining high-band machine gap:** the restart trace already proves the exact factor list, call count, and subpower sum of timed calls. What is still missing is one fixed TM2 program: lift the minFac control table with a disjoint-sum label/state/stack construction, redirect its halt to a wrapper continuation, then save the factor, perform a bit-serial binary quotient update, and restart from the new cofactor. The arithmetic costs are in the ledger, but the quotient/append subroutines and the combined transition/time theorem are not yet formalized. The external project proves only the single Nat.minFac call.

3. **Middle modes: Taylor block and evaluator contract are formalized; the evaluator itself remains external.** `CubicShellMomentBlock` proves the exact prefix-moment expansion with `D+1=24 log2 N+7694` cubic moments. `CoeffMass` proves the dyadic-block coefficient-mass bound `Cc=2Y*exp(2*pi*(1/2+2))`, and `OraclePrecision` closes the weighted error ledger. `CubicHalfRecombine` now proves the real-coefficient phase recentering, binomial moment recombination, subblock range, endpoint correction, and conjugation adapter. `LowMidEvaluatorBridge` derives the `≤1/N` middle-band ledger directly from a paper-form cubic evaluator. The remaining external obligations are Hiary’s `K^{4μ}` precomputation analysis (especially whether `μ` can follow the actual `|q3|` scale with only per-shell tables) and deterministic bit-cost accounting for the paper’s real-arithmetic operations.

4. **Low modes: aggregate error and call ledgers are in source; the same cubic evaluator contract covers the quadratic case.** `LowModeAggregateLedger` proves aggregate Taylor error `≤1/N`, and `LowModeMomentBlock` expands the low Taylor block into `D+1=672L+24 log₂N+6734` quadratic prefix moments (`q3=0`). `LowMidEvaluatorBridge` specializes the paper-form cubic evaluator to `q3=0`, so a separate quadratic evaluator is not needed at the contract level. The evaluator implementation and its deterministic bit-operation complexity remain external.

5. **End-to-end:** combine high-mode interior and tail, middle-mode, low-mode, small-column (`a<X0`), and Sladkey low-forest contributions into one error bound `<=1/N` and total deterministic runtime `N^(3/10+o(1))`.

### Named low/middle evaluator contracts

`OracleContract.lean` names the external accuracy inputs as `QuadMomentSpec` and `CubicMomentSpec`, proves the rounded cubic key is in the implementation's `|q₃| ≤ 2K` range, and derives the closed `≤ 1/N` low- and middle-band oracle ledgers from those specifications. The associated research note `notes/3-10_low_mid_evaluator_contract.md` compares these contracts with Hiary's stated theorem ranges. `QuadMomentBridge` (`quadMomentSpec_of_paper`) and `CubicHalfRecombine` (`cubicMomentSpec_of_real`, `cubicMomentSpec_of_paper`) close the remaining Lean-side gap in R1: the exact real-coefficient recentering, binomial moment recombination, periodic reduction, and conjugation (`q₃ ≤ 0`) adapter are all in source and build the two named specs directly from a paper-form evaluator meeting Hiary's own stated accuracy contract (`PaperQuadAccuracy`, `PaperCubicAccuracy`). **`LowMidEvaluatorBridge` (new)** composes each bridge with the corresponding `OracleContract` ledger theorem, so `lowShell_oracle_error_le_inv_of_paper` / `cubicShell_oracle_error_le_inv_of_paper` close each band's `≤ 1/N` oracle ledger directly from a hypothesis of exactly the shape the literature theorems state, with no `QuadMomentSpec`/`CubicMomentSpec` bookkeeping left for the caller. It also formalizes the roadmap note's remark that the low band's evaluator can just be the `q₃=0` case of the middle band's cubic contract: `quadMomentSpec_of_cubicMomentSpec` specializes any `CubicMomentSpec` to `QuadMomentSpec` at `q₃=0` (no extra hypothesis needed, since `|0|≤2K` always holds), and `lowMid_oracle_error_le_two_inv_of_single_paper` closes *both* bands' ledgers (combined `≤2/N`) from one single paper-form cubic evaluator `G`, with no separate quadratic evaluator required at all. `CubicSubblockMoment` (an earlier, now-superseded partial draft of the same recombination) remains in source but is no longer the active path. What remains open for the middle band is R3 (the paper's `K^{4μ}` precomputation construction, which must be read from the proof, not just the theorem statement) and R5 (translating the papers' real-arithmetic operation count into a certified bit-operation count); neither is a gap in anything proved here, and an evaluator implementation itself is still external. These are accuracy contracts, not an evaluator implementation or a polylogarithmic-time proof.
