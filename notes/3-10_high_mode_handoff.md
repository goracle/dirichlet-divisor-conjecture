# High-mode handoff (updated 2026-12-22)

Purpose: current high-mode source-of-truth for GPT and Claude. The active path is the three-regime frequency decomposition under `FrequencyLocalized`. Do not reopen retired approaches or duplicate completed low-plateau work.

## 1. Finished and user-build-green baseline -- do not redo

- High-band Poisson identity, kernel regularity/decay, Fourier bump-mass aliasing, generated trapezoid weights/phases.
- Spatial window and signed arithmetic tail: `highBand_all_columns_arithmetic_tail_abs_le_inv`; full harmonic sum to once-per-product interior replacement has error at most (2/N).
- Once-per-product arithmetic ledger and repeated-factorization TM2, conditional on the one external single-call `Nat.minFac` subexponential premise.
- Spectral primitive, certified parameter schedule, DFT/Taylor/Machin tables, word/bit ledgers, materialized cache evaluator bridge, and amortized multi-query word/bit-cost contracts.
- **Bernoulli/small-column block is complete.** `HighBandBernoulliPartition.lean` and `HighBandSplineFourierBridge.lean` provide the exact (B_2) main term, finite reciprocal-square Fourier tail, phase-varying small-column estimates, and `highBand_splineBernS_spectral_prefix_le`. This is not an open evaluator task. Do not re-derive it.

The user reported the complete repository build green before the new bridge commits below. That validation does not automatically cover source changes made after that report.

## 2. New high-mode composition added; awaiting the next full build

`FrequencyLocalized/HighBandBernoulliMachineBridge.lean` is now imported by `FrequencyLocalized.lean`. It contains:

1. Exact finite-prefix/full-support reconciliation. All lower dyadic bands vanish above the common cutoff; only the last band contributes an overhang.
2. A phase-varying terminal-overhang estimate using the actual phase (N/a) separately on each column.
3. `highBand_splineBernS_and_spectral_large_column_bit_cost_certificate`, which composes the existing spline/Bernoulli prefix with the dual-cached large-column spectral replacement and repeated-factorization TM2.
4. A query-count theorem showing that (J_{\rm band}\,|\text{pairSet}|) is bounded by the existing `highBandFactorizationWork) ledger.
5. A multi-query dual-cache bit-cost theorem charging setup, both Machin constants, and the Taylor table once, while charging each actual pair-band query separately.
6. `highBand_splineBernS_and_spectral_large_column_bit_cost_certificate`, the combined certificate exposing the value identity, full error bound, actual TM2 witness, arithmetic/factorization work, pair-band query count, and multi-query cached bit-cost statement.

All additions in this section are source-committed but **not yet validated by a local Lake build**. The immediately useful checkpoint is a full repository `lake build`; patch compiler diagnostics in the new bridge only, and do not edit Claude-owned `Quad*`, `QuadI2*`, or `Cubic*` evaluator files.

## 3. Remaining high-mode integration boundary

The combined certificate gives:

- analytic error (2/N + (A-1)^2/M + 2(A-1)^2/(H2^J));
- repeated-factorization/divisor-generation work (O(N^{3/10+\eta})) under the external `Nat.minFac` premise;
- an explicit (Q=J_{\rm band}|\text{pairSet}|) bound by that same work;
- a schoolbook bit-cost bound for one shared dual cache plus all (Q) queries.

The bit ledger is now tied to the *actual batch cardinality*, not to a fictitious single-query call. The final global theorem still needs to combine this package with the already-owned low/middle evaluators, small-column boundary conventions, and the Sladkey forest, then close the overall (1/N) error and (N^{3/10+o(1)}) runtime budget.

## 4. Working rules

- Do not add more word/bit-cost refinements. Reuse the certified cache contracts and the new multi-query composition.
- Keep the external `Nat.minFac) premise explicit; do not try to reproduce its external proof.
- Avoid expanding large schedule constants inside `omega` or broad simplification. State arithmetic over generic variables, then instantiate.
- Claude owns `Quad*`, `QuadI2*`, and `Cubic*` files. Pull before editing shared files.
