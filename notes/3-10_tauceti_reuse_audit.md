# Tau Ceti reuse audit for the 3/10 Hiary evaluators

**Audit date:** 2026-12-16  
**Chosen Tau Ceti revision:** `5eceea9073037a033fd61c84f586d182422eb7f2` (`main`, audited snapshot)  
**Target toolchain under the Tau Ceti-main plan:** `leanprover/lean4:v4.37.0`  
**Tau Ceti-compatible Mathlib revision:** `b19a33db3379b26e9dd8e640ee93c4f0548fca0a`

The current project is still on `v4.37.0-rc1` with Mathlib commit
`31ce06eaadf4a200c0e1407c5f10953cf606b8f8`. For the plan requested by
the user, assume a deliberate upgrade to the exact Tau Ceti-main snapshot
above, rather than treating the old release tag as the final dependency.
Pin Tau Ceti to the audited commit SHA and align Mathlib to the manifest
revision; do not track a moving `main` or silently update Mathlib.

## Reusable modules at the compatible tag

| Import | Relevant contribution | How it helps the Hiary implementation |
|---|---|---|
| `TauCeti.Analysis.SpecialFunctions.Gaussian.FourierTransform` | Fourier transform of complex Gaussians, including the even-dimensional closed form | Reuses the exact Gaussian transform identity behind Poisson/saddle calculations. |
| `TauCeti.Analysis.SpecialFunctions.Gaussian.LatticeSum` | Convergence, polynomially weighted Gaussian lattice sums, parameter derivatives and regularity | Supplies weighted Gaussian-series foundations and domination arguments. |
| `TauCeti.Analysis.SpecialFunctions.Gaussian.PoissonSummation` | Poisson/Fourier-series identity for a shifted Gaussian lattice sum | Useful for Gaussian periodization and transformed Gaussian tails. |
| `TauCeti.Analysis.Fourier.PoissonSummation` | Poisson summation for Schwartz functions on full lattices | Reuses the general lattice Poisson theorem, including its Fourier-sign convention. |
| `TauCeti.Analysis.Fourier.NonstationaryPhase` | Repeated integration-by-parts decay for a one-dimensional quadratic oscillatory integral with compactly supported smooth amplitude | Directly useful for Hiary's non-saddle integral estimates, after matching the exact phase and support hypotheses. |
| `TauCeti.Analysis.SpecialFunctions.Exp.ImaginaryTaylor` | Certified norm bound `‖exp (x * I) - Taylorₙ‖ ≤ |x|^n/n!` for every real `x` | Reuses the phase-exponential truncation estimate without imposing a small-argument restriction. |
| `TauCeti.Analysis.Asymptotics.Sum.EulerMaclaurin` | Arbitrary-order Euler–Maclaurin formula with Bernoulli-polynomial remainder | Supports the no-shortening/short-curvature branch and explicit sum-to-integral remainders. |
| `TauCeti.Analysis.Fourier.ZMod` | Discrete Fourier transform over `ZMod N`, including reduction and root-of-unity identities | Useful algebraic groundwork for finite Fourier transforms; it is **not** a radix-two FFT implementation. |

The most direct quadratic-evaluator wins are Gaussian Fourier/Poisson identities, quadratic non-stationary phase, exponential Taylor remainder, and Euler–Maclaurin. These should be imported and specialized rather than independently reproved. They do not themselves prove Hiary's particular finite-sum transformation, contour/saddle decomposition, admissible parameter ranges, or recursive complexity recurrence.

## Reusable foundations in the chosen Tau Ceti-main snapshot

The planned upgrade also makes the following analysis and numerical
foundations available:

| Import family | Verified content | Relevance and limitation |
|---|---|---|
| `TauCeti.Analysis.Fourier.ZMod.RadixTwo`, `...BitReversal`, `TauCeti.Data.Nat.Bit.Reverse` | Cooley–Tukey and Sande–Tukey Fourier-matrix factorizations for lengths (2^t), with butterfly/twiddle factors and bit reversal | Reuses the radix-two FFT algebra. The Hiary table layout, interval-valued twiddle approximations, accumulated error and bit complexity remain application work. |
| `TauCeti.Analysis.Fourier.StationaryPhase.*` | General holomorphic stationary-phase leading term, a quadratic Gaussian integral model, and repeated integration-by-parts decay away from critical points | Potentially discharges substantial saddle/non-saddle integral estimates after matching Hiary's phase, cutoff, dimension and derivative hypotheses. It does not prove the discrete finite-sum transformation or Hiary's recursive parameter bounds. |
| `TauCeti.Numerics.Interval.Expression` | Natural interval extensions for real expressions with domain conditions and range-inclusion theorems | Reusable semantic foundation for certified evaluator error propagation. Its expression/enclosure layer is noncomputable and does not by itself provide an executable numeric routine. |
| `TauCeti.Numerics.Interval.OutwardRounding` | Sound outward-rounding theory for floating-point formats, including faithful directed roundings and width estimates | Reusable proof layer for rounding soundness and error bounds. The rounding maps are specified by order properties; deterministic digit-level implementations and transition/bit-cost proofs still need to be supplied. |
| `TauCeti.Numerics.Interval.RoundedEnclosure` | Inclusion theorem showing rounded evaluation encloses the exact expression range | Directly useful for proving computed enclosures contain target values, but does not automatically instantiate all transcendental-function evaluators or bound executable costs. |

These additions are materially stronger than the pinned-tag audit:
under the chosen upgrade, general stationary-phase analysis, abstract
outward-rounded interval evaluation, and radix-two FFT factorization are
available for reuse. The important distinction is between a *sound
mathematical rounding model* and a *concrete deterministic finite
program* suitable for the final TM2/runtime theorem.

## Version boundary: modules unavailable before the upgrade

The interval, rounded-enclosure, radix-two FFT and stationary-phase
modules listed above are absent from the old `v4.37.0-rc1` tag, but are
included in the chosen main snapshot. The plan is to upgrade and reuse
them, not recreate them locally. They remain unavailable until the
dependency/toolchain upgrade is completed and the imported APIs compile
in this project.

## Dependency integration

Pin Tau Ceti at commit
`5eceea9073037a033fd61c84f586d182422eb7f2`, set the toolchain to
`leanprover/lean4:v4.37.0`, and reconcile the project's Mathlib revision
to `b19a33db3379b26e9dd8e640ee93c4f0548fca0a` from the audited Tau Ceti
manifest. This is a real dependency upgrade, not a harmless import-only
change: the full existing project must be rebuilt and any Mathlib API
drift repaired.

Suggested first compile-only imports, in order, are Gaussian Fourier and
Poisson summation, the general Poisson theorem, quadratic nonstationary
phase, stationary-phase quadratic integral/leading term, imaginary-axis
Taylor, Euler–Maclaurin, interval expressions/outward rounding/rounded
enclosures, and radix-two FFT. Replace matching local obligations one at
a time. Do not assume a module is integrated merely because its source is
available upstream.

## Effect on the line estimate

The 41k–80k line estimate in `3-10_hiary_formalization_plan.md` is a
**greenfield planning estimate**, not a measured lower bound. Under the
main-branch upgrade, it overstates the amount of foundational mathematics
that must be rebuilt: stationary-phase estimates, interval
enclosure/rounding theory, and radix-two FFT factorization can be reused.
A revised line estimate is deferred until the imported APIs compile in
this project and match the exact Hiary normalizations. The main remaining
work is application-specific: finite-sum transformations, uniform
saddle/remainder bounds in Hiary's parameter ranges, the cubic universal
table/interpolation proof, concrete transcendental and twiddle evaluation,
deterministic digit-level rounding/bit costs, and TM2 compilation.


## First downstream integration pass (2026-12-16)

The user has locally switched the project toolchain to Lean `v4.37.0`
and added the audited Tau Ceti package. Their build reached more than
19,000 of approximately 19,500 project modules with Tau Ceti on
`LEAN_PATH`, so Lake resolved the package and the selected toolchain well
enough to begin compiling the downstream repository.

The first compatibility failures were legacy unqualified Fourier names:
the new Mathlib snapshot exposes both deprecated root aliases and the
canonical `AddCircle.*` declarations. The affected local modules are
`Bernstein.lean` and `HigherSplineTailBound.lean`. Commits
`778d2c9`, `325439b`, `1a8e9f6`, and `37b4517` qualify those
references to the canonical `AddCircle` API. These repairs await the
user's next full build.

The same local build also surfaced an elaboration issue in the new
quotient-selector theorem; commit `6b81fc8` rewrites its execution proof
with explicit stack-state reductions. That theorem also awaits local
validation.

**Important:** the local dependency experiment is not yet a green full
build, and the new toolchain/Mathlib/Tau Ceti pins have not yet been
committed to this repository's tracked `lakefile.toml`,
`lean-toolchain`, and `lake-manifest.json`. Once the source repairs pass
the full build, record the generated manifest and commit those three files
together so the integration is reproducible.

## Addendum (2026-12-20): modules in the pinned snapshot that earlier notes missed

Read directly from the pinned checkout `5eceea9` (the project is already on this revision;
only `EulerMaclaurin` and `Gamma.IntegralComplexRate` are imported so far):

* **Airy functions DO exist** (this corrects "no Airy function in Tau Ceti" in
  `3-10_hiary_formalization_plan.md`, C6 and §8): `TauCeti/Analysis/SpecialFunctions/Airy/*`
  (Basic, Real, Equation, Maclaurin, Coefficients, CubicIntegral `Ai(z)=(√3/2π)∫₀^∞…`,
  RayIntegral, RealIntegral, Recessive, ModulusPhase, Incomplete, Wronskian, ZeroSeries, Scorer…).
  `Maclaurin`/`Coefficients` are the natural source for a certified Taylor evaluation of `Ai`.
* **FFT variants**: besides `ZMod/RadixTwo`, also `ZMod/Bluestein`, `ZMod/Rader`, `ZMod/GoodThomas`,
  `ZMod/CooleyTukey` (non-power-of-two lengths).
* **Oscillatory-integral tools**: `Analysis/Fourier/VanDerCorput`, `Fourier/NonstationaryPhase/*`,
  `Fourier/StationaryPhase/*`, `Analysis/Asymptotics/{Oscillatory,Bleistein,LaplaceMethod}`,
  `Analysis/Asymptotics/Sum/AbelPlana`.
* **Interval numerics**: `Numerics/Interval/{Expression,OutwardRounding,RoundedEnclosure,Newton,
  MeanValue,Krawczyk,…}`.
* `NumberTheory/CircleMethod/AdditiveCharacter` (`expTwoPiI`, `expTwoPiI_intCast_div`).

First use in the repo: `FrequencyLocalized/CubicTableFFTRow.lean` (table row = DFT = radix-two
Cooley–Tukey product, WP C8).  Still to do: audit Airy/VanDerCorput/StationaryPhase against
Lemmas 5.5/5.6 before proving any Airy-type estimate from scratch.

**Which of these the repo actually needs (2026-12-20, after reading the middle-band saddle route):**
the saddle evaluator in `Cubic*` already uses the elementary closed-form route (plan line ~385:
"replace Airy-type pieces by elementary closed forms"), so the Airy function is *not* on the
critical path.  Used so far: `ZMod/RadixTwo` (`CubicTableFFTRow`: table row = DFT = Cooley–Tukey
product), `Airy/RealIntegral` (`CubicAiryScaled`: scaled `∫₀^R e(cy³+xy)dy → Ai + i Gi`),
`VanDerCorput` (`CubicVanDerCorput`: `‖∫ₐᵇ e(cy³+βy²+xy)‖ ≤ 14(12πc)^{-1/3}` uniformly in `β,x,a,b`).
Still unused and potentially useful: `Interval/{OutwardRounding,RoundedEnclosure}` (certified
arithmetic, R5), `StationaryPhase/*`, `Bluestein` (non-power-of-two table lengths).
Open for the FFT table: row sparsity of the butterfly/twiddle factors (≤2 nonzeros per row) to turn
`polyExpSum_row_eq_fft` into an operation count, and the `(m₂, m₃)` grid-row count against `K^{4μ}`.

## Addendum (2026-12-21): Tau Ceti inventory at the pinned revision `5eceea9`

Checked with `git ls-tree` at the pinned SHA (not HEAD). Corrections and additions to the tables above:

* **Airy functions DO exist** (the C6 row of `3-10_hiary_formalization_plan.md` §8.2 says "no Airy function in Tau Ceti"; that is stale).
  `TauCeti/Analysis/SpecialFunctions/Airy/*` has `Basic`, `Equation` (ODE, Wronskian), `Maclaurin`, `Recessive` (`Real.abs_airyAi_le`, `Real.airyAi_pos`, decay/monotonicity,
  `exists_abs_airyAi_le_mul_exp_neg`), `LargeArgument` (asymptotic expansion), `CubicIntegral`, `RealIntegral`
  (`airyAi_cos_integral`, `airyAi_neg_cos_integral`, locally uniform limits of `∫₀^R exp(i(t³/3+ξt))`), `ModulusPhase`, `Incomplete`, `Kernel`, Scorer `Gi/Hi`, `Bessel` links.
  `CubicAiryScaled.lean` already uses `Airy.RealIntegral`. What is still missing for Lemmas 5.5/5.6 is quantitative uniform-in-`(R, xi)` truncation error for the
  Airy-type integral and the Hiary parameter bookkeeping, not the special function itself.
* **`NumberTheory/ExponentialSum/*`** is present at the pin: `Interval` (`intervalExpSum`), `VanDerCorput`, `IteratedVanDerCorput`, `Quadratic`, `FirstDerivativeCount`,
  `SecondDerivativeCount`, `FourierCount`, `NearIntegerCount`. (`KusminLandau` is only in newer Tau Ceti HEAD, not at the pin.)
* `Analysis/Fourier/VanDerCorput` (general-`k` van der Corput for integrals, weighted version with `psi`/`psi'`) is at the pin and is already imported by the repo.
  It is the natural tool for the one remaining regime of Lemma 5.5's outer `y`-integral (stationary point `(alpha - theta*y)/(2*beta)` crossing `[0,w]`),
  via the second-derivative test (`|phase''| >= 2*beta`) giving `O(beta^{-1/2})` without Fresnel-specific machinery.
* Not in Tau Ceti at the pin: Mordell/sech integrals, rigorous `erfc`/Faddeeva evaluators, a six-variable FFT table.
