# Tau Ceti reuse audit for the 3/10 Hiary evaluators

**Audit date:** 2026-12-16  
**Target toolchain:** `leanprover/lean4:v4.37.0-rc1`  
**Tau Ceti ref audited:** `v4.37.0-rc1`

This audit deliberately distinguishes the pinned tag from Tau Ceti's moving `main`. The user's Lean project and the Tau Ceti tag both use Lean `v4.37.0-rc1`; their manifests pin Mathlib commit `31ce06eaadf4a200c0e1407c5f10953cf606b8f8`.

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

## FFT support on Tau Ceti main (version-qualified correction)

The user's observation is correct: Tau Ceti's current `main` contains a
substantial radix-two FFT formalization at
`TauCeti.Analysis.Fourier.ZMod.RadixTwo`, together with
`TauCeti.Analysis.Fourier.ZMod.BitReversal` and
`TauCeti.Data.Nat.Bit.Reverse`. The radix-two file proves both the
Sande–Tukey and Cooley–Tukey factorizations of the Fourier matrix for
lengths (2^t), by explicit butterfly and twiddle matrices and a
bit-reversal permutation.

The qualification is the dependency pin: the exact `v4.37.0-rc1` tree
does not contain `Analysis/Fourier/ZMod/RadixTwo.lean` or its
`ZMod/BitReversal` dependency. Tau Ceti `main` currently targets
`leanprover/lean4:v4.37.0`, while this project targets
`v4.37.0-rc1`. Therefore the FFT matrix factorization is reusable after
a controlled toolchain/Mathlib upgrade, not by importing the moving
`main` module into the present pinned workspace.

This is not merely the finite DFT identity already available at the tag:
it is the radix-two butterfly/twiddle factorization itself. It still does
not provide the entire Hiary numerical evaluator: the project must connect
the matrix factorization to its particular coefficient/table layout and
supply certified numerical arithmetic, accumulated approximation error,
and deterministic bit-operation bounds. In other words, the FFT
factorization is no longer greenfield mathematics, but its evaluator-level
implementation and complexity proof remain open.

## FFT support on Tau Ceti main (version-qualified correction)

The user's observation is correct: Tau Ceti's current `main` contains a
substantial radix-two FFT formalization at
`TauCeti.Analysis.Fourier.ZMod.RadixTwo`, together with
`TauCeti.Analysis.Fourier.ZMod.BitReversal` and
`TauCeti.Data.Nat.Bit.Reverse`. The radix-two file proves both the
Sande–Tukey and Cooley–Tukey factorizations of the Fourier matrix for
lengths (2^t), by explicit butterfly and twiddle matrices and a
bit-reversal permutation.

The qualification is the dependency pin: the exact `v4.37.0-rc1` tree
does not contain `Analysis/Fourier/ZMod/RadixTwo.lean` or its
`ZMod/BitReversal` dependency. Tau Ceti `main` currently targets
`leanprover/lean4:v4.37.0`, while this project targets
`v4.37.0-rc1`. Therefore the FFT matrix factorization is reusable after
a controlled toolchain/Mathlib upgrade, not by importing the moving
`main` module into the present pinned workspace.

This is not merely the finite DFT identity already available at the tag:
it is the radix-two butterfly/twiddle factorization itself. It still does
not provide the entire Hiary numerical evaluator: the project must connect
the matrix factorization to its particular coefficient/table layout and
supply certified numerical arithmetic, accumulated approximation error,
and deterministic bit-operation bounds. In other words, the FFT
factorization is no longer greenfield mathematics, but its evaluator-level
implementation and complexity proof remain open.

## What is absent from this pinned tag

The following files were found on Tau Ceti `main`, but not in the `v4.37.0-rc1` tree audited here:

- `TauCeti.Numerics.Interval.Expression`
- `TauCeti.Numerics.Interval.OutwardRounding`
- `TauCeti.Numerics.Interval.RoundedEnclosure`
- `TauCeti.Analysis.Fourier.ZMod.RadixTwo`
- `TauCeti.Data.Nat.Bit.Reverse`
- the newer `TauCeti.Analysis.Fourier.StationaryPhase.*` modules

Tau Ceti `main` currently targets Lean `v4.37.0` and its lakefile tracks Mathlib `master`. Do not import those main-only modules into this project without an intentional toolchain/dependency upgrade and a full build. The pinned tag does **not** provide the later general interval arithmetic package or a proved radix-two FFT factorization. A verified rational/fixed-point evaluator, outward rounding, FFT construction and bit-cost proof therefore remain real work.

## Dependency integration

No Tau Ceti dependency or imports are added by this audit. The natural candidate is the exact `v4.37.0-rc1` tag, which matches the current Lean toolchain and Mathlib manifest commit. Before adding it to `DirichletDivisor/lakefile.toml`, resolve and lock the transitive Mathlib requirement explicitly; Tau Ceti's tag lakefile requests Mathlib `master`, while its own manifest pins the exact matching commit. Preserve the project's current Mathlib lock and check the resulting workspace manifest rather than allowing a silent Mathlib update.

Suggested first imports to test in a small compile-only module are the Gaussian Fourier transform, Gaussian Poisson summation, quadratic non-stationary phase, imaginary-axis Taylor, and Euler–Maclaurin modules listed above. Then replace corresponding local proof obligations one by one and run the full project build.

## Effect on the line estimate

The 41k–80k line estimate in `3-10_hiary_formalization_plan.md` is a **greenfield planning estimate**, not a measured lower bound. This audit identifies several substantial bodies of reusable mathematics, so the amount of new proof code should fall. It does not justify a numerical revised estimate yet: the savings depend on whether the imported theorem statements match the exact normalized sums, phase signs, interval endpoints, support conditions and precision parameters in the Hiary branches. The specialized Hiary transformations, uniform saddle remainders, cubic universal table/interpolation, executable numerical representation, FFT/rounding errors and TM2 bit-time analysis are still not supplied by the pinned tag.
