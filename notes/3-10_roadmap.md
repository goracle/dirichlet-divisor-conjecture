# Roadmap: the deterministic N^(3/10+o(1)) divisor-sum algorithm

**Status: 2026-12-14.** This is the compressed project map. Detailed derivations and audits stay in the linked technical notes.

## Target and balance

Evaluate the first Riesz mean and hence the divisor summatory function in deterministic N^(3/10+o(1)) time. The proved exponent balance is
[
L=N^{3/10},qquad Y=N^{11/30},qquad Q=N/Y^2=N^{4/15}.
]
Arch.lean proves the final exponent implication once its concrete evaluator, accuracy, cost, and scale fields are supplied.

**There is not yet an end-to-end 3/10 algorithm.** The arithmetic reduction, smoothing accuracy, finite-interval chirp recurrence, selected global K=8 remainder, and much of the evaluator architecture are formalized. The concrete S-side evaluator, lens-to-dual transfer, and several evaluator cost/accuracy obligations still prevent an ArchData instance.

## Solid formalized components

1. **Arithmetic and smoothing.** Hyperbola.lean proves the exact reduction
   [
   R(N)=2(S-mathrm{Corr})-mathrm{Box}+mathrm{Mid}.
   ]
   Bernoulli/Fourier identities, the mean-zero smoothing defect, box-spline moments, and the local smoothed-frequency decomposition are formalized. BandSmoothEval/Assembly/Fast give the local Taylor evaluator and the stated compact end-to-end error at Y=N^(11/30). This is an accuracy theorem, not a runtime theorem for the literal per-column implementation.

2. **B-process and finite chirp.** Column Poisson, row splitting, non-stationary estimates, the exact quadratic normal form, model chirp expansion, finite-interval K-fold recurrence, and saddle coefficients are formalized. FiniteChirpTopL1 reduces the K-fold remainder to integrability of only the top derivative.

3. **Global symbol at the selected K=8 order.** The user has confirmed a green Lake build through commit 6408a7a. GlobalSymbolUniform, GlobalSymbolTerms, GlobalSymbolChainBound, and GlobalSymbolVBound prove the m=16 physical-variable envelope
   [
   |g_{alpha,R}^{(16)}(v)|le C R^{16}(1+|v|)^{-12}
   ]
   uniformly for R≥16 and α≥0. They prove its L1 consequence and instantiate the finite-chirp remainder at K=8. This closes the previously missing high-α symbol estimate at the order actually used; it does not claim a theorem for every m≥4.

4. **Endpoint algebra.** EndpointAlgebra.Coefficients, ChangeOfVar, Bridge, Lattice, Cotangent, and Summability formalize arbitrary-order coefficient recurrences, invariance under the Morse coordinate, oscillatory integration-by-parts expansions, and exact full-lattice-minus-finite-band subtraction. The all-orders research audit tracks the common phase and K=8 transition-band conventions. What remains is a single formal bridge from the *actual finite Poisson-row evaluator*—including the finite-chirp central corrections near resonance—to the corresponding lattice subtraction and its error ledger. Smoothness or a numerical band match alone is not that bridge.

5. **Algorithm architecture.** Arch.lean, SSidePlan, LensRuns, BlockPlan, BalancedPlan, LowForestPlan, CorrectionPlan, and CostPlan provide explicit interfaces and exponent/cost bookkeeping. They deliberately leave concrete call sets and evaluator claims as obligations rather than treating abstract CostBound fields as implementations.

## Immediate task: sum the K=8 row remainder

For a positive stationary row (n,k), with x0^2=nN/k and lambda^2=nNk, the chirp remainder contributes a factor x0^2 lambda^(-8); including the existing n^(-2) outer weight gives
[
n^{-2}x_0^2lambda^{-8}=N^{-3}n^{-5}k^{-5}.
]
The new GlobalSymbolRowSum.lean source proves summability of the shifted reciprocal-fifth product, its factorization as the square of the shifted p-series, a finite-subset bound for any row call set, and this exact scale identity. Its row-kernel theorem yields a 1/N allocation under the explicit condition A\,Z_5^2≤N^2, where A includes the uniform R^16 and analytic constants. This new module is root-imported but still awaits the user's next Lake build; do not call it green until that build succeeds.

The analytic endpoint of this task is to connect that majorant to the actual row remainder term and sum the non-stationary/endpoint contributions on the same finite call set used by SSidePlan.

## Remaining proof-critical work

- **Concrete S-side assembly:** define the actual finite row/endpoint/bulk call sets; prove the assembly identity with exact plus/minus phase signs and Poisson index k+1; charge each call set to SSidePlan. The literal smoothed per-column loop costs at least Y=N^(11/30), so it is not a 3/10 implementation.
- **Endpoint/transition bridge:** connect the finite-chirp q_j endpoint package, its central Taylor corrections, and the incomplete Fresnel transition band to the all-order full-range lattice subtraction. Preserve the K=8 width and j=0,…,7 conventions. Then sum the endpoint, transition-band, and non-stationary errors with the same row set.
- **Lens transfer:** I1 prove root survival for the emitted LensRuns roots; I2 prove cut-to-balanced-dual accuracy with boundary and endpoint terms; I3 identify the unbalanced dual set with the actual S-side frequency set. The claim that the m≤P forest alone tiles the whole lens is false; retain the counterexample in 3-10_lens_partition.md.
- **Evaluator primitives:** prove FastBlocks moment evaluation and block accuracy; prove the actual low-forest exponent and polylog node cost; prove per-value correction accuracy (exact B-spline or certified quadrature). A query-count theorem without an evaluation/accuracy theorem is insufficient.
- **Common scales and ledger:** tie L,Y,P and dual length to one N, allocate every error within 1/N, construct the concrete ArchData, and invoke the final exponent theorem.

## Recommended order

1. Build-validate GlobalSymbolRowSum and connect it to the K=8 row remainder; sum over the S-side call set.
2. Prove the exact finite Poisson-row endpoint/transition identity, including central corrections and the K=8 band.
3. Instantiate the S-side CountedPlans and their accuracy/cost bounds.
4. Complete I1–I3 lens transfer, FastBlocks, low-forest, and correction evaluator proofs.
5. Tie the common scales and error ledger together and build ArchData.

## Progress estimate

**Approximately 47% complete toward the actual N^(3/10+o(1)) algorithm.** The selected K=8 global-symbol and finite-chirp analytic layer is now build-verified and is no longer a blocker. The estimate remains below half because the actual S-side finite evaluator/endpoint assembly, lens-to-dual transfer, and balanced, low-forest, and correction evaluator proofs are not yet joined into an end-to-end computation.

Detailed derivations remain in 3-10_endpoint_pairing_all_orders.md, 3-10_chirp_endpoint_accounting.md, 3-10_incomplete_chirp_expansion.md, 3-10_global_symbol_rho_coordinate.md, 3-10_balanced_1d.md, 3-10_wp_b1_b2_audit.md, 3-10_wp_b3_audit.md, 3-10_wp_b4_audit.md, 3-10_and_4-15_correction_region_cost.md, and 3-10_verification_and_convention.md.
