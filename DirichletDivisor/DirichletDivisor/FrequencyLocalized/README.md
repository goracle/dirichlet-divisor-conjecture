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
| `BandPoisson`, `BandWeight` | Smooth per-band Poisson identity and compactly supported ([2/3,2]) scaled band weight |
| `Exponents`, `CubicBalance` | Parameter/exponent balance for the (3/10) route |
| `Costs`, `CostPlan`, `LowSide` | Counted-call cost ledger and low-side Sladkey charge |

## Shared dependencies left in place

`Gevrey` and `FsDecay` remain general analytic infrastructure. Smoothing-defect,
box-spline, Bernoulli-reduction, and column-amplitude Poisson definitions remain in
`ThreeTen/`; the low-side recursion remains in `Sladkey/`. The moved modules reuse
these foundations instead of duplicating them.

The old module paths are retained as one-line import shims for existing dependents.
The root `DirichletDivisor.lean` now imports the consolidated
`DirichletDivisor.FrequencyLocalized` module.

## Intentionally not included

The older `BandPartition`/`BandPartitionSmooth` chain uses a ([1,4])-supported
partition, not the active ([2/3,2]) band weight. The older `BandSmooth*`
evaluator, lens/dual-table machinery, and stationary-row endpoint tower remain
available for historical comparison and independent reuse; they are not silently
treated as parts of the direct frequency-localized algorithm.

## Current queue

1. Prove the telescoping Gevrey partition for the active scaled band weight.
2. Prove the high-band spatial tail and handle the (ab=N) central contribution once.
3. Formalize cubic block factorization and the quartic Taylor remainder for middle frequencies.
4. Formalize the low-frequency polynomial evaluator and certified cubic-sum primitive interface.
5. Combine all regime errors and counted costs into the end-to-end (N^{3/10+o(1)}) ledger.
