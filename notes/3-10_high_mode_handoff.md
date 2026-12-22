# High-mode handoff (current source of truth, 2026-12-22)

The active architecture is the three-regime frequency decomposition under
`DirichletDivisor.FrequencyLocalized`. This note supersedes stale high-mode
snapshots in the append-only roadmap. Do not reopen the lens-cap/Farey-tree
thread; that approach is retired. Do not duplicate the completed Bernoulli
small-column evaluator.

## 1. Completed and user-build-green baseline -- do not redo

- High-band Poisson identity, kernel regularity/decay, Fourier bump-mass aliasing, generated trapezoid weights/phases.
- Spatial window and arithmetic tail: `highBand_all_columns_arithmetic_tail_abs_le_inv`; all-column and restricted-column harmonic-to-once-per-product replacements have error at most (2/N).
- Once-per-product arithmetic ledger and repeated-factorization TM2. The single-call `Nat.minFac` subexponential theorem is already proved in the companion `SubexponentialDeterministicFactoring` repository; only compatible import/port into this Lean 4.37 project remains.
- Spectral primitive, precision schedule, DFT/Taylor/Machin tables, materialized cache tables, evaluator identity bridge, and cached word/bit-cost contracts with amortized multi-query setup.
- **The small-column Bernoulli block is complete.** `highBand_splineBernS_zero_eq_real_B2` in `HighBandSplineFourierBridge.lean` is the exact (B_2(\{N/a\})) identity, while `highBand_middle_full_bernoulli_eval` gives the complete reciprocal-square Fourier evaluation. The finite-prefix/spline error estimates are also available, but they are not needed in the final high-mode split. Do not approximate the small columns with another truncated Fourier prefix.

## 2. Current combined high-mode theorem (user-build-green at c902e13; latest cache refactor build pending)

File: `FrequencyLocalized/HighBandBernoulliMachineBridge.lean`, imported by
`FrequencyLocalized.lean`.

The main theorem is
`highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate`.
It uses the correct exact split:

- Small columns (1\le a<A): exact spline/Bernoulli value
  [
  -2\pi^2\,\mathrm{splineBernS}(0,1,N,A-1)
  =\pi^2\sum_{a=1}^{A-1}a B_2(\{N/a\}).
  ]
- Large columns (A\le a\le Y): restricted high-band harmonic sum replaced by the already-built dual-cached floor-grid product-pair sum, with error at most (2/N).

The same theorem supplies:

1. The actual repeated-factorization TM2 output witness, canonical decoded factor list, exact product, and timed-output envelope, using the proved companion single-call `Nat.minFac` theorem once imported/ported into this project.
2. The once-per-product factorization/divisor-generation work bound.
3. The actual cache-query count (Q=J_{\rm band}\,|\mathrm{pairSet}|), proved bounded by the factorization-work ledger.
4. The complete multi-query cache bit-cost statement: shared setup, both Machin constants, and the Taylor table are paid once; per-pair/per-band queries are charged linearly in (Q).
5. A combined factorization-plus-cache bit-time bound (O(N^{3/10+\eta})) for every positive slack (eta).
6. A reusable table-input API: `highBandEtaSpectralKernelFloorGridValueFromTables` takes one materialized kernel cache plus a query frequency, and its canonical-table theorem proves exact equality with the floor-grid evaluator used in the pair sum. The cache can therefore be reused over the Q-query batch.

There is no finite-prefix approximation of the small columns and no terminal-band overhang in this final theorem. Those were an unnecessary intermediate route and were removed.

**Validation:** source is committed, but this theorem and its umbrella import still need a full local `lake build`. The user's earlier green build predates this source delta. GitHub currently reports no CI run/status for the new commits, so do not describe this bridge as compiled until the user confirms the build.

## 3. Remaining interface boundary

The high-mode theorem now has the exact small/large column split and its own analytic error/runtime statement. Global closure still requires Claude's low/middle evaluator outputs, the low-side Sladkey forest, and the small/large column boundary to be assembled into one full error and runtime theorem. That is a global three-regime assembly task, not a missing Bernoulli evaluator.

## 4. Working rules

- Do not add more word/bit-cost refinements; use the existing certified cache contracts.
- Treat the companion `Nat.minFac` subexponential theorem as proved; the task is compatible integration, not reproving it. Preserve the explicit parameter only until the import/port is available.
- Avoid expanding large schedule constants inside `omega` or broad simplification.
- Claude owns `Quad*`, `QuadI2*`, and `Cubic*` evaluator files. Do not edit them.


## 5. First bridge build feedback (2026-12-22)
The user's first compile attempt on the combined bridge reported an
unattached duplicate docstring, missing visibility of the materialized kernel
cache declarations, a floor-grid proof that degraded to an unresolved
placeholder after those missing identifiers, and a 200,000-heartbeat timeout
at the combined theorem. Source commit `c902e13` now imports
`HighBandEtaSpectralCachedTables` directly, removes the orphaned docstring,
replaces the floor-grid `simp` proof with the exact dyadic table identity,
and sets a 1,000,000 heartbeat budget for this file.

**Validation:** the user has since confirmed the full build green at
`c902e13`. The later explicit shared-cache refactor is still awaiting its
next build. All low/mid evaluator ownership boundaries remain unchanged.


## 6. User-confirmed high-mode certificate and explicit shared-cache batch (2026-12-22)

The user confirmed a full `lake build` green after commit `c902e13`.
Therefore the standalone theorem
`highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate`
is now build-validated. It is in range for all sufficiently large (N)
((N\ge N_0)), (Y^{30}\le N^{11}), (1\le A\le Y), and
(N^{1/15}\le H). It combines the exact small-column Bernoulli term with
the restricted large-column high-band harmonic sum; the latter is replaced
by the floor-grid spectral pair sum with error at most (2/N). It also
returns the actual repeated-factorization TM2 witness/product correctness,
the once-per-product work ledger, and the combined
(O(N^{3/10+\eta})) bit-time envelope. The only algorithmic factoring
premise remains the explicit external single-call `Nat.minFac)
subexponential bit-time contract.

The 95–98% estimate in the earlier roadmap referred to this high-band
package, not the complete global (3/10) result. **High-mode standalone
certificate: complete under its stated premise.** Global low/middle/high
assembly and the external low/middle evaluator implementation/cost gaps
remain separate.

Source commits `67a96e8`, `1209d4e`, and `7eefdb5` make cache reuse explicit in the
final certificate: `highBandEtaSpectralCachedPairApproxSum` accepts one
`HighBandEtaSpectralKernelCachedTables` argument outside both sums and
uses that same table for every (column, band) frequency query. A theorem
proves exact equality with the previous scheduled pair sum, so the analytic
(2/N) error proof is preserved. The main high-mode certificate now
expresses its approximation using this genuinely table-backed batch.

**Current build state:** the previous revision at `c902e13` is user-confirmed
green. The explicit shared-cache sum follow-up at `7eefdb5` is committed but
has not yet been compiled by the user. Do not call this latest revision
build-green until confirmed.
