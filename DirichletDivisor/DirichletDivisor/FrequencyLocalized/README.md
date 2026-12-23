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
| `BandPoisson`, `BandWeight`, `BandTail`, `HighBandTailRate`, `HighBandWindowCost`, `HighBandMachineContract`, `HighBandRestartTrace`, `HighBandMinFacLift`, `HighBandLiftedRestartTrace`, `HighBandMinFacRestartController`, `HighBandMinFacPersistentRestart`, `HighBandBinaryQuotientSpec`, `HighBandBinaryQuotientProgram`, `HighBandBinaryQuotientPass`, `HighBandBinaryQuotientExec`, `HighBandBinaryQuotientComposition`, `HighBandBinaryQuotientCost`, `HighBandBinaryQuotientDigitCost`, `HighBandBinaryQuotientStreamCost`, `HighBandBinaryQuotientLongDivisionCost`, `HighBandBinaryQuotientStripCost`, `HighBandBinaryQuotientPersistentLayout`, `HighBandBinaryQuotientTM2Compiler`, `HighBandBinaryQuotientTM2Step`, `HighBandBinaryQuotientTM2SourceInvariant`, `HighBandBinaryQuotientTM2CompileContext`, `HighBandBinaryQuotientTM2CompileLoopTrace`, `HighBandBinaryQuotientTM2CompileTrace`, `HighBandBinaryQuotientTM2Lift`, `HighBandBinaryQuotientTM2LiftOver`, `HighBandBinaryQuotientTM2LiftTraceOver`, `HighBandBinaryQuotientTM2PostDivision`, `HighBandBinaryQuotientTM2PostDivisionArithmetic`, `HighBandBinaryQuotientTM2SetupSourceInput`, `HighBandBinaryQuotientTM2ControllerGadgets`, `HighBandBinaryQuotientTM2ControllerOddStep`, `HighBandBinaryQuotientTM2ControllerStreamGadgets`, `HighBandBinaryQuotientTM2ControllerRestoreGadgets`, `HighBandBinaryQuotientTM2ControllerCleanupGadgets`, `HighBandBinaryQuotientTM2ControllerTerminalCleanupGadgets`, `HighBandBinaryQuotientTM2ControllerTerminalCleanupRun`, `HighBandBinaryQuotientTM2ControllerStackClearRun`, `HighBandBinaryQuotientTM2ControllerRestartCleanup`, `HighBandBinaryQuotientTM2ControllerRestartRun`, `HighBandBinaryQuotientTM2ControllerNonterminalBranch`, `HighBandBinaryQuotientTM2ControllerDividendRun`, `HighBandBinaryQuotientFactorFit`, `HighBandBinaryQuotientTM2ControllerAlignStacks`, `HighBandBinaryQuotientTM2ControllerAlignSteps`, `HighBandBinaryQuotientTM2ControllerAlignTrace`, `HighBandBinaryQuotientTM2ControllerAlignRun` (compatibility import facade), `HighBandBinaryQuotientTM2ControllerRestoreWidthSteps`, `HighBandBinaryQuotientTM2ControllerRestoreWidthTrace`, `HighBandBinaryQuotientTM2ControllerRestoreWidthRun` (compatibility import facade), `HighBandBinaryQuotientTM2ControllerTransferDivisorSteps`, `HighBandBinaryQuotientTM2ControllerTransferDivisorTrace`, `HighBandBinaryQuotientTM2ControllerTransferDivisorRun` (compatibility import facade), `HighBandBinaryQuotientTM2ControllerFactorSaveRun`, `HighBandBinaryQuotientTM2ControllerTerminalCleanupChain`, `HighBandBinaryQuotientTM2ControllerTerminalBranch`, `HighBandBinaryQuotientTM2ControllerLift`, `HighBandBinaryQuotientTM2LiftTrace` | Active high-band Poisson identity and integer lattice, kernel decay / spatial tails, once-per-window factorization, lifted minFac restart traces, factor buffering, persistent-cofactor setup, the exact restoring-division quotient-bit invariant, its quotient-emitting finite-stack source program, and the fixed-width bit-subtraction invariant including the shifted-out-bit bound, the first exact source-program execution lemma, and the composed binary-quotient correctness theorem including the canonical `encodeNat` output, plus state-uniform source-cost majorants and the `9w+1` subtract/borrow-pass bound, plus the complete one-digit `14w+10` source-cost bound under the zero-shifted-bit invariant, plus the dividend-stream loop bound `n(14w+12)+1`, plus the complete long-division source-cost theorem `n(14w+14)+7w+5` (build-validated), plus the seen-marker invariant and trim/reversal cost bound `7n+2` and the complete quotient-program bound `n(14w+21)+7w+7` (build-validated), plus the disjoint finite-stack layout reserving sixteen Boolean quotient stacks alongside the four persistent-controller stacks (build-validated), the finite-label TM2 compiler and its root/statement-step simulation lemmas for the quotient source, the user-build-green source stack non-use / loop invariant, and the new structural context mapping subtree labels to the actual global quotient table (user-build-green), plus a user-build-green loop-trace composition lemma for arbitrary controller words, and the recursive simulation theorem stating that the actual compiled quotient table reaches the source `Prog.exec` result from any well-formed contextual subtree (user-build-green; no transition-time bound yet), the lifted quotient statement with its one-step `stepAux` simulation (user-build-green), the base-preserving quotient stack/configuration embedding and complete multi-step trace lift (user-build-green), and `HighBandBinaryQuotientTM2PostDivision`, which composes the full base-preserving quotient trace with its terminal/even/odd controller branches (user-build-green), and `HighBandBinaryQuotientTM2PostDivisionArithmetic`, whose dispatcher theorem is user-build-green and derives those three output shapes from exact quotient arithmetic; the prepared-word width/value lemmas and synthetic prepared-stack corollary are new source, awaiting validation; `HighBandBinaryQuotientTM2SetupSourceInput` (new source; awaiting validation) composes the factor-save, alignment, width-restore, and divisor-transfer stack snapshots to derive the actual quotient-source input contract from the explicit minFac-return/prepared-dividend boundary conditions, and `HighBandBinaryQuotientTM2ControllerLift`, which embeds the persistent controller into the same alphabet/state/label space, combines both routines in one fixed table, and packages that table as a finite-alphabet `FinTM2` with the original input stack and factor accumulator as public I/O (user-build-green through `HighBandBinaryQuotientTM2ControllerNonterminalBranch`: the six-stack quotient-one cleanup chain and singleton-dispatch-to-halt path are configuration-level proved; `HighBandBinaryQuotientTM2ControllerRestartRun` iterates the arbitrary-length quotient-output stream and cofactor-restoration loops, and `HighBandBinaryQuotientTM2ControllerRestartCleanup` composes the ordinary five-stack clear into the persistent input-loader label. `HighBandBinaryQuotientTM2ControllerOddStep` proves the odd nonterminal dispatcher transition, and `HighBandBinaryQuotientTM2ControllerNonterminalBranch` composes both even and odd cases with streaming, cofactor restoration, and five-stack cleanup. The user has now build-validated `HighBandBinaryQuotientTM2ControllerDividendRun`: it proves arbitrary-length preparation of the MSB-first dividend and width markers from the persistent cofactor. `HighBandBinaryQuotientTM2ControllerFactorSaveRun` proves arbitrary-length minFac-output draining, reverse-order factor accumulation with a delimiter, the sQ divisor copy, sCNT width markers, and a configuration-level `Reaches` theorem into divisor alignment; the user has confirmed this module build-green. `HighBandBinaryQuotientFactorFit` adds the factor-encoding-width inequality under `Nat.minFac n ≤ n` and is user-build-green. `HighBandBinaryQuotientTM2ControllerAlignStacks`, `...AlignSteps`, and `...AlignTrace` separate the matched/padded stack snapshots, one-step TM2 transitions, and recursive marker-count/reachability proofs; `...AlignRun` remains as a compatibility import facade; the user has confirmed this split green. `...RestoreWidthSteps` and `...RestoreWidthTrace` separately prove the one-step stash-to-width transfer and arbitrary-length marker-restoration reachability; `...RestoreWidthRun` is their compatibility facade; the user has confirmed this import chain green. The divisor-transfer proof now has focused step/trace modules and the user has confirmed the complete setup import chain green through quotient-root reachability. The user has build-validated `HighBandBinaryQuotientTM2LiftTrace` and the subsequent base-preserving `...LiftTraceOver` plus `...PostDivision` composition. The newest `...PostDivisionArithmetic` source module remains awaiting local validation. Still open is the full quotient-round correctness, the global factor-list invariant, and the one-run runtime theorem) |
| `Exponents`, `CubicBalance`, `CubicParameters`, `CubicQ3` | Parameter/exponent balance, shell scales, and cubic-coefficient bounds |
| `CubicTableBudget` | Shell bookkeeping for Hiary's `K^{4μ}` precomputation (risk R3): shellwise coefficient bound `h N K³/B⁴ ≤ 2N^{11/30}/X`, a lawful `μ_X ∈ [0,1]` with `Q ≤ K^μ`, the dyadic sum `∑ (max 1 q_j)^4 ≤ J + 18N^{4/15}`, and `P(J+18N^{4/15}) ≤ N^{3/10}`; awaiting build. The table-cost theorem itself is not proved |
| `MidHiaryTableBudget` | Middle-band R3 composition: absorbs the `Λ=50⁴ν⁶` polylog prefactor and sums the six-grid cardinality bounds over dyadic shells. `mid_hiary_actual_six_grid_shell_sum_le` strengthens the proxy ledger to the actual `105⁶·Nₜ³·M` grid counts, under Hiary's three table-dimension inequalities and the shellwise `Q≤K^μ` choice. The earlier prefactor/shell theorem is user-build-green; the actual-count strengthening is source-added and awaits the next local build. Does not prove FFT fill operations, interpolation runtime, or certified bit operations |
| `CubicEulerMaclaurin` | WP C3 part 1: `cubicIntegrand` (Hiary's `f_{K,j,x,c}`), smoothness, Euler–Maclaurin identity on `[0,K]` via Tau Ceti `sum_Icc_eq_eulerMaclaurin`, and a generic remainder norm bound `C/(2M)! · ∫‖v‖`; built green |
| `CubicDerivativeBound` | WP C3 part 2: Hiary's recursion `P_{m+1} = 2πi(x+3cX²)P_m + P_m'` as `cubicP`, `iteratedDeriv m f = P_m · e(phase)`, weighted coefficient norm `cubW`, and `‖f^{(m)}(y)‖ ≤ (2π(|x|+3|c|K²) + (2m+j)/K)^m` for `|y| ≤ K` (Lemma 5.2 (5.3)); built green |
| `CubicEMRemainder` | WP C3 part 3: explicit `|B_k(x)| ≤ 4 k!/(2π)^k` from Mathlib's Fourier expansion, and the cubic-phase Euler–Maclaurin remainder bound `≤ 8/(2π)^{2M} · K · (2π(|x|+3|c|K²) + (4M+j)/K)^{2M}`; built green |
| `CubicEMSize` | WP C3 part 4: choice of `M` — for `M ≥ 8 log(K/ε)`, `|x| ≤ 3/4`, `|c|K² ≤ 1/48`, `K ≥ 4`, `4M+j ≤ K/4`, the cubic Euler–Maclaurin remainder is `< ε` (Hiary Lemma 5.2, with explicit stand-in for `K > Λ`); built green |
| `CubicDecouple` | WP C4: Hiary's decoupling identity (3.16), exact — `∫_{-1/2}^{1/2} F(n;a-x,b)·Q(n,j;x,c) dx = ∑_{k<n} k^j e(ak+bk²+ck³)` by orthogonality of characters (`integral_unitPhase_mul_int`); built green |
| `CubicSumEM` | WP C4 inner step: for `|x| ≤ 3/4`, `|c|K² ≤ 1/48`, `K^{-j}∑_{k≤K} k^j e(xk+ck³)` = Euler–Maclaurin main part (integral + endpoint + Bernoulli boundary terms) up to error `< ε`; built green |
| `LowEvaluatorTerms` | Low-band cost model, step 1: series-term ledger for `thetaEval (kernelApprox p)` — `≤ 2356(p+L+7)²` terms per kernel call, `≤ 4720(⌊log₂n⌋+1)(p+Lmax+7)²` total, and `≤ 4720(2A+7)²(log₂N+1)³` when `p, Lmax ≤ A(log₂N+1)`; a term count, not a bit count; `thetaEvalTerms_polylog_auto` folds in `kernelLog ≤ log₂n+1`; awaiting build; also `thetaEvalCostAux` (cost recursion mirroring `thetaEvalAux` incl. the direct-sum branch) and `thetaEvalCost_le: ≤ n + thetaEvalTerms` |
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

## Recent high-mode factoring and kernel regularity

`HighBandFactorizationMachineBridge` connects the validated public-input
repeated-factorization TM2 output/time theorem to the once-per-product
high-band work ledger. For each positive product m, it charges the actual
whole-factorization TM2 runtime, then separately charges the proved
schoolbook divisor-expansion bit cost and active-band divisor enumeration.
The user has confirmed the full repository build green with this bridge
and its umbrella import. The companion repository already proves the
single-call `Nat.minFac` subexponential theorem; this project's local API is
still parameterized by the matching machine/time witness only because the
companion proof has not yet been ported/imported across the Lean 4.35-to-4.37
toolchain boundary.

The user-confirmed green build also includes
`highBand_tm2_factorization_work_rpow_envelope`, which packages the
balanced-window estimate as a clean `C_eta N^(3/10+eta)` bound.

`HighBandKernelRegularity` proves the explicit global estimate
`|highBandKernel(xi)-highBandKernel(zeta)| <= 12*pi*|xi-zeta|`, evenness,
and `|highBandKernel(xi)| <= 3`. `HighBandKernelGridApproximation`
propagates this modulus through actual Poisson-weighted divisor-pair
contributions: one finite sum has error at most
`|S|*W*12*pi*delta`; for the actual band interiors the Poisson prefactor
is at most `Y/H`; and the dyadic family reuses the same common pair set.
The floor-grid interface also bounds all actual interior indices in an
explicit finite range and transfers entrywise table error to the full sum.
These regularity/grid interfaces are covered by the latest green build.

## High-band complex Fourier decay (user-confirmed build-green)

`HighBandKernelComplexDecay` packages the active kernel as its full complex
Fourier integral and proves
`norm(highBandKernelComplexFourier xi) <= (3/5)*2^20 *
exp(-(2/sqrt 6)*sqrt(abs xi))`. This full complex decay, not merely a
real-part bound, is the key analytic input for Fourier aliasing and
periodic trapezoidal quadrature. The user confirmed this module in the
latest green build.

## Periodic trapezoidal evaluation and total dyadic error (source-added after
the latest green build; awaiting validation)

`HighBandKernelFourierCoefficients` proves the exact periodized Fourier
coefficient formula `c_n(xi)=(3/4)*K_complex(xi-3*n/4)`. The finite-sample
identity in `HighBandKernelTrapezoid` shows that averaging M equally spaced
samples selects precisely the modes divisible by M.
`HighBandKernelFourierSummability` proves absolute summability of the
coefficient sequence, and `HighBandKernelAliasTail` bounds noncentral
aliases by a square-root exponential times a reciprocal-square series.
`HighBandKernelTrapezoidError` combines these into a normalized real
quadrature error and propagates it through the actual dyadic band interiors,
charged against the shared once-per-product pair set.

`HighBandKernelQuadraturePairBudget` proves
`J*|P_common|*(Y/H) <= N` for sufficiently large balanced inputs, using
the common-window count, `Y/H <= N^(3/10)`, the divisor-function
`N^(1/20)) envelope, and logarithmic absorption. With the canonical
`M=ceil(256*(log N)^2)` node count, the retained end-to-end theorem
proves total dyadic interior discretization error at most `1/N). The
Fourier coefficient, summability, alias, trapezoidal, and pair-budget
modules were added after the latest user-confirmed green build and await
validation.

The remaining numerical gap is executable rather than analytic: compute
certified fixed-point values of the periodized Gevrey integrand at the
`O((log N)^2)) trapezoid nodes and prove the bit-cost of those samples over
all actual pair evaluations.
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
high-mode harmonic sum as the shared product-fiber sum plus that error. The elementary uniform divisor bound `τ(m)≤C_ε m^ε` is build-validated in `HighBandWindowCost`. Commits `bcc328b`, `34bf939`, `9bcf5be`, `a7908a7`, and `1d3d4dc` add the repeated-`Nat.minFac` count with a setup/termination unit, prove it is bounded by `τ(m)`, transfer each cofactor's cost to the original-input envelope, and integrate the subpower cost proxy with the high-band work ledger; the user build-validated this arithmetic repeated-call layer on 2026-12-16. The user has build-validated the single-call subexponential bit-time bridge and its arithmetic-ledger instantiation through `99c681d`. `HighBandMachineContract` packages the external single-call implementation as a finite-alphabet `TM2ComputableInTime encodeNat encodeNat Nat.minFac` object, ties its encoded-input time to the `Nat.size` cost used by the ledger, and exposes the exact terminal-state contract: only the designated output stack is nonempty, containing `encodeNat (Nat.minFac m)`; all other stacks are empty and the finite internal state has returned to its initial value. `HighBandRestartTrace` now records an actual timed TM2 execution at each successive cofactor, proves that the emitted factors equal `Nat.primeFactorsList` and multiply to the original input, and proves that the total restarted-call time is `O(n^η)` for every positive η under the external subexponential single-call hypothesis. It also includes a call-count argument: every emitted factor is at least two, so `calls ≤ Nat.log 2 n < Nat.size n`. The output-buffer theorem `encodedFactorStorageCells_le_size_mul_size_add_one` gives the quadratic bound `Nat.size n * (Nat.size n + 1) ≤ 2 * Nat.size n^2`; the user confirmed it, along with the restart trace and call-count results, in the green build through `bf4822f`. New source commit `fc96c14` sharpens this to the linear bound `encodedFactorStorageCells ≤ 3 * Nat.size n` using the product of all emitted primes; the user confirmed that linear strengthening in the green build before the current TM2-lift work. The arithmetic charges for repeated extraction, quotient updates, and divisor-list generation are in source; the only remaining high-band implementation gap is the TM2 composition of repeated `Nat.minFac` calls into a complete-factorization machine, with its wrapper/runtime overhead. The companion `BandPartitionSmooth` and its ([1,4]) `partWeight`
evaluator remain outside the active high-band construction.

The `Cubic*` modules and their companion bridges establish the block algebra, query counts, and accuracy contracts. They do **not** implement Hiary's quadratic/cubic evaluator or prove its polylogarithmic bit cost. The actual evaluator plan and estimated scope are in `notes/3-10_hiary_formalization_plan.md`. The older `BandSmooth*` evaluator, lens/dual-table machinery, and stationary-row endpoint tower remain available for historical comparison and independent reuse; they are not silently treated as parts of the direct frequency-localized algorithm.
sample-error prototype. They do **not** by themselves discharge the roadmap's external Hiary-style
cubic evaluator primitive or its certified per-query complexity. Treat them as reusable groundwork,
not a completed evaluator. The older `BandSmooth*` evaluator, lens/dual-table machinery, and
stationary-row endpoint tower remain available for historical comparison and independent reuse;
they are not silently treated as parts of the direct frequency-localized algorithm.

## Current queue

1. **High-band kernel and Poisson lattice.** `BandWeight` proves the active-kernel transform average and stretched-exponential decay. `BandTail` reindexes the actual Poisson `HasSum` as the full bilateral integer lattice, with the zero-argument translate included exactly once. The user has build-validated this full-lattice bridge.

2. **High-band interior/tail split and finite assembly: standalone conditional certificate complete; global assembly pending.**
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
   * **High-band machine and standalone certificate: complete, using the proved companion
     single-call `Nat.minFac` theorem.** The public-input-to-halt TM2 chain, repeated factor
     extraction, decoded output/product correctness, and timed runtime theorem are user-build-green.
     `HighBandBernoulliMachineBridge.highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate`
     then composes the exact small-column Bernoulli identity with the restricted large-column
     high-band spectral replacement, the `2/N) error bound, once-per-product work, and the
     dual-cache bit-cost envelope (O(N^{3/10+\eta})). The user confirmed this theorem build-green
     after commit `c902e13`. A follow-up source change makes the canonical materialized cache an
     explicit argument to the whole restricted pair batch (`highBandEtaSpectralCachedPairApproxSum`);
     commits `67a96e8`, `1209d4e`, and `7eefdb5` are committed but await the next full build.
     The theorem supplying the single-call subexponential machine is already
     proved in `IsaacRudich/SubexponentialDeterministicFactoring`; the only
     remaining local closure is to port/import that v4.35.0 proof into this
     project's v4.37.0 toolchain. This is not an open mathematical factoring gap.

3. **Middle modes: Taylor blocks and evaluator accuracy bridges are formalized; the evaluator itself remains external.** `CubicShellMomentBlock` proves the exact prefix-moment expansion with `D+1=24 log2 N+7694` cubic moments. `CoeffMass` and `OraclePrecision` close the weighted error ledger under the evaluator accuracy hypothesis. `CubicHalfRecombine` proves real-coefficient recentering, binomial moment recombination, subblock admissibility, endpoint correction, and conjugation; `LowMidEvaluatorBridge` transfers a paper-form cubic evaluator directly to the middle ledger. Hiary's precomputation table is shared over admissible coefficient families for fixed scale/precision parameters, rather than built for each input triple. The shell-dependent exponent choice `K_X^(μ_X) ≥ max(1,Q_X)` matches the paper's range and gives the expected `N^(4/15+o(1))` aggregate precomputation scale, but exact parameter dependence and the Lean shell-cost proof remain open. See `notes/3-10_hiary_formalization_plan.md` for the full implementation audit and scope estimate.

4. **Low modes: aggregate error and call ledgers are in source; cubic evaluator contract covers the quadratic case.** `LowModeAggregateLedger` proves aggregate Taylor error `≤1/N`, and `LowModeMomentBlock` expands the low Taylor block into `D+1=672L+24 log₂N+6734` quadratic prefix moments (`q3=0`). `LowMidEvaluatorBridge` specializes the paper-form cubic evaluator to `q3=0`; the evaluator implementation and certified bit-operation complexity remain external. The quadratic Hiary algorithm is the sensible first implementation milestone.

5. **End-to-end:** combine high-mode interior and tail, middle-mode, low-mode, small-column (`a<X0`), and Sladkey low-forest contributions into one error bound `<=1/N` and total deterministic runtime `N^(3/10+o(1))`.

### Named low/middle evaluator contracts

`OracleContract.lean` names the external accuracy inputs as `QuadMomentSpec` and `CubicMomentSpec`, proves the rounded cubic key is in the implementation's `|q₃| ≤ 2K` range, and derives the closed `≤ 1/N` low- and middle-band oracle ledgers from those specifications. The associated research note `notes/3-10_low_mid_evaluator_contract.md` compares these contracts with Hiary's stated theorem ranges. `QuadMomentBridge` (`quadMomentSpec_of_paper`) and `CubicHalfRecombine` (`cubicMomentSpec_of_real`, `cubicMomentSpec_of_paper`) close the remaining Lean-side gap in R1: the exact real-coefficient recentering, binomial moment recombination, periodic reduction, and conjugation (`q₃ ≤ 0`) adapter are all in source and build the two named specs directly from a paper-form evaluator meeting Hiary's own stated accuracy contract (`PaperQuadAccuracy`, `PaperCubicAccuracy`). **`LowMidEvaluatorBridge` (new)** composes each bridge with the corresponding `OracleContract` ledger theorem, so `lowShell_oracle_error_le_inv_of_paper` / `cubicShell_oracle_error_le_inv_of_paper` close each band's `≤ 1/N` oracle ledger directly from a hypothesis of exactly the shape the literature theorems state, with no `QuadMomentSpec`/`CubicMomentSpec` bookkeeping left for the caller. It also formalizes the roadmap note's remark that the low band's evaluator can just be the `q₃=0` case of the middle band's cubic contract: `quadMomentSpec_of_cubicMomentSpec` specializes any `CubicMomentSpec` to `QuadMomentSpec` at `q₃=0` (no extra hypothesis needed, since `|0|≤2K` always holds), and `lowMid_oracle_error_le_two_inv_of_single_paper` closes *both* bands' ledgers (combined `≤2/N`) from one single paper-form cubic evaluator `G`, with no separate quadratic evaluator required at all. `CubicSubblockMoment` (an earlier, now-superseded partial draft of the same recombination) remains in source but is no longer the active path. What remains open for the middle band is R3 (the paper's `K^{4μ}` precomputation construction, which must be read from the proof, not just the theorem statement) and R5 (translating the papers' real-arithmetic operation count into a certified bit-operation count); neither is a gap in anything proved here, and an evaluator implementation itself is still external. These are accuracy contracts, not an evaluator implementation or a polylogarithmic-time proof.


## Dual-cached spectral high-band interior budget

`HighBandEtaSpectralPairBudget` packages the generated dual-cached
eta spectral floor-grid evaluator's once-per-product dyadic interior
replacement as an eventual `1/N` error bound. It weakens the proved
`O(N^{-2})` pair-sum estimate to the precision budget required by the
high-band interior/tail assembly. The module is imported by the
frequency-localized umbrella. The separate signed arithmetic-tail bound
remains a distinct term and is not silently included in this estimate.


## Low-mode evaluator construction (2026-12-22)

The low-mode analytic accuracy ledger is already closed by `LowEvaluatorInstance`, and the
integer fixed-point library now includes arithmetic, Horner/exp, π, √2, reciprocal/division,
and separate entire/Watson kernel branches. The user has confirmed the full build green through
the recursive Mordell coefficient/remainder modules and the one-step fixed-point coefficient
update.

`MordellCoefRecursive` and `MordellRemainderRecursive` give the finite coefficient recurrence
and its exact connection to the analytic kernel approximant. `MordellCoefFixedPointStep`
implements one rounded GFx convolution update with an explicit input-error/rounding ledger.
The new `MordellCoefFixedPointTable` source builds a persistent triangular GFx table, proves
that earlier entries are unchanged, and inductively propagates a stage-uniform coefficient
error budget across every stored entry. This table module is imported by the umbrella and
awaits the next local build.

`FixedPointUnitPhase` now supplies exact centered modular reduction and a certified GFx
approximation for every rational unit phase. It constructs the angle using the Machin π word
and rounded integer division, proves the angle error, and discharges the wide-exponential
range condition from q≥1 and P≥10. The final phase-word error is explicit.

The remaining low-mode queue is to construct the h/g coefficient input words at a scheduled
precision, bound the resulting error-budget recurrence with concrete Mordell coefficient
estimates, propagate coefficient errors through the factorial/rate-weighted `Rapprox` sum,
feed the theta prefactor/boundary rational arguments into `FixedPointUnitPhase`, and assemble
the complete kernel program and bit-cost ledger. The new phase module is imported by the
umbrella but awaits local build validation.

### 2026-12-23 low-mode fixed-point theta prefactor and boundary factor

ThetaRationalPhase.lean now has three connected pieces:

- Exact rational representations for the theta-prefactor phase and the
  natural-index boundary phase, with denominator bounds 8*S^2*D and
  8*S*D.
- thetaPrefactorAmplitudeFx and thetaPrefactorFx, which use sqrtRatFx
  for 1/sqrt(2*tau) and a rounded GFx multiplication with the phase word.
  thetaPrefactorFx_error includes the amplitude error, phase error, and
  multiplication rounding.
- thetaBoundaryTermFx, which combines a boundary phase word, a supplied
  fixed-point Mordell-kernel value, and the exact I/2 word. Its theorem
  propagates the kernel-value error and phase error through both rounded
  multiplications.

The boundary result is a precise integration interface, not yet a complete
boundary evaluator: the fixed-point Mordell-kernel input word must still
be constructed. The low-mode GFx/TM2 bit-cost schedule also remains open.
The module is imported by FrequencyLocalized.lean; this update awaits a
fresh local full build.

### 2026-12-23 low-mode Mordell coefficient input programs

MordellCoefFixedPointInputs.lean adds the actual integer input constructors
for the persistent coefficient table. The h-input is assembled from a
single rational division using piFx(P), the factorial, and the scale
powers, then rotated through the exact 1,i,-1,-i cycle. The g-input
uses the rational representation sigma=sn/sd and one rounded division
for each even Gaussian coefficient. Odd entries are exact zero.

The generic rational conversion error is at most half a scale-p ulp.
The h/g scalar conversion lemmas identify the produced words with the
corresponding rational coefficients evaluated at piHat=piFx(P)/2^P.
The subsequent finite-range perturbation estimate from piHat to pi
and concrete coefficient-table error budget are the next remaining step.
The new module is imported by the umbrella and awaits a local build.
