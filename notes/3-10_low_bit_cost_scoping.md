# Low band: scoping the series-terms → bit-operations translation (2026-12-20)

State: `thetaEval'` has accuracy (`thetaEval'_error`), polylog series-term ledger
(`thetaEvalCost'_polylog`, scale `⌊log₂ K²⌋+1` via `thetaEval'_scaleOK`) and a `τ=0` closed form with
denominator control (`ThetaZeroLeaf`). What is left is a certified machine-arithmetic model of the
real primitives the evaluator uses. Reading `MordellKernelEval`/`MordellKernelInstance` gives the full list.

| Primitive in `mordellKApprox` / recursion | Where | Status |
|---|---|---|
| `+`, `-`, rounded `×` on Gaussian fixed point, abs. error `≤ 2^-p` | `FixedPointArith` | done |
| Horner sums, certified `exp(it)`, `|t|≤1` | `FixedPointHorner` | done |
| `θ = e^{iπ/4} = (1+i)√2/2`, `π`, `√2` to `p` bits | `mordellTheta`, `mordellLin`, `mordellRate` | **missing** (Mathlib has `pi_gt_sqrtTwoAddSeries` iterates for arbitrary precision; `√2` by integer Newton/bisection) |
| complex division by `mordellRate(v)^{j+1}` (Watson, `Rapprox`) | `watsonApprox`, `Rapprox` | **missing** (fixed-point reciprocal; `|mordellRate v|` is bounded below since `v ≥ 1/2` in the sums) |
| `gaussMoment σ n = ∫₀^∞ y^n e^{-πσy²}` | `entireApprox` | **missing**: closed form needs `Γ((n+1)/2)/(2(πσ)^{(n+1)/2})`, i.e. `√σ`, `√π` and a rational for each `n`; recurrence `M_{n+2} = (n+1)/(2πσ) M_n` with `M_0, M_1` explicit gives it with one `√`, one `π` |
| `mordellCoef σ j` = Taylor coefficients of `sechGauss σ` at 0 (`Rapprox`) | `MordellSechSeries` | **missing and the real gap**: defined only through `cauchyPowerSeries`; no recursion. Need `sech·gauss` series by series division of `exp(-πσ z²)` by `cosh(πθ z)`, with error propagation for `Jr` terms |
| `unitPhase x`, `x` real with large `|x|` (`thetaPrefactor`, `thetaBoundary`) | recursion | rational `x`: reduce mod 1 exactly, then `exp(it)` with `|t|≤π`; range reduction **missing** (`expI` only for `|t|≤1`) |
| integer arithmetic: `q`'s, `thetaNZ`, `⌊2nτ⌋`, normalisation | recursion | exact rational arithmetic; denominators controlled by `ThetaTauRat`/`ThetaZRat` |

Order of attack: (1) `mordellCoef` recursion (pure algebra on power series, independent of bit model);
(2) Gaussian-moment recurrence; (3) constants `π, √2` and range-reduced `expI`; (4) fixed-point
reciprocal/division; (5) assemble `kernelApprox` as a `GFx` program with a step count, then charge bits.
Items 1 and 2 are the next Lean targets.

## Update (same day)
* `gaussMoment`: already done in `MordellMoments` (`gaussMoment_succ_succ`, `_zero`, `_one`); no new work.
* `mordellCoef`: `MordellCoefRecursion.lean` (new, unbuilt) proves
  `∑_{i≤j} hcoef i · mordellCoef σ (j-i) = gcoef σ j` with `hcoef i = a^i/i!` (i even), `a = πθ`,
  `gcoef σ j = (-πσ)^{j/2}/(j/2)!` (j even). Since `hcoef 0 = 1` this is the finite recurrence the
  evaluator needs. Route: `mordellCoef = f^{(j)}(0)/j!`, Leibniz on `cosh(az)·f = e^{-πσz²}`, the
  Gaussian ODE `g' = -2πσ z g`.


## Update (2026-12-22): explicit finite coefficient recursion wired into the kernel

- `MordellCoefRecursive.lean` now defines a finite-stage coefficient sequence by solving the
  convolution identity from `MordellCoefRecursion.lean` one coefficient at a time. Its diagonal
  entries are proved equal to the analytic `mordellCoef` values, and the successor theorem gives
  the explicit recurrence. This removes the Cauchy-series coefficient definition from the
  implementation-facing specification.
- `MordellRemainderRecursive.lean` substitutes those recursively generated coefficients into
  `Rapprox`, `halfApprox`, and `mordellKApprox`. The recursive versions are proved exactly
  equal to the existing analytic versions, so the established `2^{-p}` Mordell-kernel parameter
  theorem transfers without any extra error term.
- Both modules are imported by the frequency-localized umbrella. These are source additions and
  **await the next local build**. They do not yet constitute a fixed-point implementation or bit-cost
  theorem for the recurrence.


## Update (2026-12-22): recursive remainder coefficients and current primitive status

The fixed-point primitive audit above is now partially superseded by the following source:

| Primitive | Current Lean source | Status |
|---|---|---|
| Gaussian moments and recurrence | MordellMoments | proved: M₀, M₁, and Mₙ₊₂ recurrence |
| π, √2, and θ | FixedPointPi, FixedPointRecipSqrt | integer constructors and explicit approximation bounds present |
| Rounded complex multiplication, reciprocal, division | FixedPointArith, FixedPointHorner, FixedPointRecipSqrt | integer operations and error bounds present |
| Entire and Watson kernel branches | FixedPointEntire, FixedPointEntireInputs, FixedPointWatson, FixedPointWatsonInputs | separate fixed-point branch approximants and error theorems present |
| Sech-Gaussian Taylor coefficients | MordellCoefRecursion, MordellCoefRecursive | analytic convolution identity plus a finite coefficient recurrence, with exact identification to the Cauchy coefficients |
| Remainder / half-line / Mordell kernel composition | MordellRemainderRecursive | recurrence-based versions are source-added and proved exactly equal to the analytic approximants; parameterized accuracy transfers unchanged |
| Rational unit phases for theta prefactors/boundaries | FixedPointUnitPhase, FixedPointExpWide, FixedPointPi | exact centered modular reduction, Machin-π angle conversion by rounded integer division, and a GFx phase word with explicit error; caller-side adapters from theta recursion fields and the final bit-cost charge remain open |
| Low-mode bit-operation schedule | LowEvaluatorTerms, LowMidEvalCost, LowMidBitCost | term-count and paper-level cost ledgers exist; a full concrete GFx/TM2 operation ledger for the assembled Mordell kernel remains open |

The two new source modules `MordellCoefRecursive.lean` and
`MordellRemainderRecursive.lean` are imported by the frequency-localized umbrella.
They remove the Cauchy-series definition from the implementation-facing coefficient
specification and connect the finite recurrence directly to the kernel approximation with
no additional analytic error. **The user confirmed a full repository build green through these modules on 2026-12-22.**

The remaining implementation-critical work is to generate the convolution inputs and recurrence
inside GFx at a chosen precision, propagate fixed-point error through the coefficient table and
the remainder sum, implement rational unitPhase range reduction for the theta prefactor/boundary,
and then connect the complete kernel program to a bit-operation count. The existing entire and
Watson fixed-point branches are ingredients, not yet a selector/program for the whole kernel.


## Update (2026-12-22): fixed-point convolution step

`MordellCoefFixedPointStep.lean` adds an actual GFx operation for one coefficient update:
rounded products of the supplied fixed-point cosh coefficients with the previously generated
coefficient words, followed by a fixed-point sum and subtraction. Its generic error theorem is
[
delta_g+(n+1)left(2^{-p}+delta_h B_c+(B_h+delta_h)delta_cight),
]
where (delta_g) bounds the Gaussian coefficient error, (delta_h) the cosh coefficient error,
(delta_c) the previously accumulated coefficient-table error, and (B_h,B_c) bound the exact
coefficients. The theorem is also specialized directly to the Mordell recurrence.

The user confirmed the full repository build green through this one-step module.

## Update (2026-12-22): persistent GFx coefficient table

`MordellCoefFixedPointTable.lean` defines the stage-n table as a total function
`ℕ → GFx`. Its diagonal entry is generated by the rounded convolution step using the
previous-stage function as the coefficient lookup; entries with index at most n are
proved unchanged when the table advances to stage n+1.

The module also defines an explicit accumulated error budget
``E₀=δ₀,``
``Eₙ₊₁=Eₙ+δg+(n+1)(2^{-p}+δh B_c+(B_h+δh)Eₙ),``
and proves by induction that every stored entry through index n is within Eₙ of
`mordellCoefRec`. The hypotheses are uniform bounds for the fixed-point Gaussian/cosh
inputs and exact coefficient magnitudes, plus the initial c₀ error. This composes the
one-step error theorem into a genuine persistent-table accuracy theorem.

The table module is imported by the frequency-localized umbrella. It is source-added and
awaits the next local full-build confirmation. The h/g input constructors, concrete bounds
for the error-budget recurrence, the factorial/rate-weighted `Rapprox` sum ledger,
rational unit-phase reduction, and the complete kernel bit-cost model remain open.


## Update (2026-12-22): rational fixed-point unit phases

`FixedPointUnitPhase.lean` now handles rational phase inputs `a/b` with b>0:

- `centeredResidue` chooses the Euclidean residue in [-b/2,b/2], and
  `unitPhase_rat_centered` proves the phase is unchanged by this exact modular reduction.
- `ratUnitPhaseAngle` converts the reduced angle 2πr/b into an integer at scale 2^q
  using `piFx P` and `GFx.rdivG`. Its angle error is at most
  `2^(-(q+1)) + 20(P+1)/2^P`.
- `ratUnitPhaseFx` feeds that integer to `GFx.expIwide`. The theorem
  `ratUnitPhaseFx_error` gives the resulting complex phase error, including both the
  wide-exponential rounding error and the exponential Lipschitz remainder
  `epsilon * exp(epsilon)`.
- For q≥5 and P≥10 the wide-exponential input range is proved automatically:
  `ratUnitPhaseAngle_abs_le_four` uses the centered-residue bound, a π-word error
  of at most 1/4, and `Real.pi_lt_d4`. No caller-supplied range hypothesis remains.

The module is imported by the frequency-localized umbrella. This source addition awaits the
next local build. The remaining phase work is to instantiate these rational inputs directly
from the normalized theta-recursion parameters, use them for every prefactor/boundary phase,
and include the operation count in the full evaluator certificate.

## 2026-12-23: rational theta-prefactor and boundary phase adapters

Added ThetaRationalPhase.lean and imported it through FrequencyLocalized.lean.
For z = r/s from ThetaZRat S and τ = u/(2v) from ThetaTauRat D, the
prefactor phase has the exact representation
[
  1/8-z^2/(4\tau)=(s^2u-4r^2v)/(8s^2u),
]
where positivity of τ and τ≤1/4 give 0<u≤D and hence a positive
denominator at most 8S²D. The natural-index boundary phase
[
  m/2+(n-1/2)(z+\tau(n-1/2))
]
has an exact integer fraction with denominator at most 8SD.

The module constructs the corresponding GFx words by calling the existing
ratUnitPhaseFx program. Its two error theorems now apply directly to the
phase appearing in thetaPrefactor and the phase appearing in thetaBoundary,
with the full wide-exponential plus angle-rounding error retained. The
amplitude factor 1/sqrt(2τ), the other factors in the boundary term, and
the complete evaluator bit-cost integration remain open. This is
source-added and awaits the user's local build; no build success is claimed.

## 2026-12-23: fixed-point theta prefactor and boundary multiplication

The rational theta phase bridge now also includes the amplitude. Given
ThetaTauRat D τ with τ = u/(2v), the positive rational amplitude
1/sqrt(2τ) = sqrt(v/u) is represented by the existing integer
square-root constructor sqrtRatFx. The complete thetaPrefactorFx word
multiplies this amplitude word by the rational unit-phase word with one
rounded GFx multiplication. Its error theorem is
\[
  2^{-(q+1)}+
  ( (2\tau)^{-1/2}+2^{-(q+2)} )
  \,\varepsilon_{phase}(q,P),
\]
where epsilon_phase is the full rational unit-phase error from
FixedPointUnitPhase.

The same module now defines the exact scale-p word for i/2 and a
thetaBoundaryTermFx multiplication stage. It takes a supplied fixed-point
kernel value kHat for the boundary query, multiplies it by the rational
boundary-phase word and then by i/2. The proved error is
\[
  2^{-(q+2)}+
  \frac12\left(2^{-(q+2)}
      +(1+\varepsilon_{phase})\delta_K
      +\varepsilon_{phase}B_K\right),
\]
assuming ||kHat-K(u)||≤delta_K and ||K(u)||≤B_K at the queried boundary
argument. This is deliberately an interface theorem: the construction of
the fixed-point Mordell-kernel word kHat is still an independent task.

The umbrella imports ThetaRationalPhase.lean. The amplitude, complete
prefactor word, boundary multiplication and their explicit error ledgers
are source-added but still await local Lean validation. No evaluator
bit-cost certificate is claimed.

## 2026-12-23: concrete integer words for the Mordell h/g inputs

Added MordellCoefFixedPointInputs.lean and imported it into the frequency-localized
umbrella. The input streams expected by mordellCoefFxTable are no longer just
arbitrary functions:

- The Gaussian input g_(2k) is formed by one rounded integer division of
  (-1)^k*piFx(P)^k*sn^k*2^p by
  2^(P*k)*sd^k*k!, for the exact rational parameter sigma=sn/sd.
- The cosh input h_j is zero at odd j. At j=2k it is formed from
  piFx(P)^j*2^p divided by 2^(P*j)*j!, followed by the exact four-cycle
  component rotation i^k.

The module also proves a general real-rational-to-GFx conversion estimate:
one rounded integer division contributes at most 2^(-(p+1)) to the
represented real value. The h/g real input words are proved to equal the
corresponding expressions with pi replaced by the Machin rational piHat.
The remaining analytic input-error step is to propagate
|piHat-pi| through those powers with uniform bounds on the finite
coefficient range, then feed the resulting finite error budgets into the
persistent coefficient-table theorem. No full Mordell remainder or
low-mode bit-cost certificate is claimed yet.
