# Roadmap: deterministic N^(3/10+o(1)) divisor-sum algorithm

**Status: 2026-12-14 (repo HEAD 1c1b225).** This roadmap records proof dependencies, not a changelog. Source check at this HEAD: no `sorry` or `axiom` anywhere in the Lean tree; `GlobalSymbolRow` and `GlobalSymbolRowSum` are both imported in `DirichletDivisor.lean`; every declaration named in the row-ledger section below exists in source. Detailed derivations and audits remain in the linked notes.

## Target and chosen balance

Evaluate the first Riesz mean, and hence the divisor summatory function, in deterministic
N^(3/10+o(1)), with
L = N^(3/10), Y = N^(11/30), Q = N^(4/15).

`Arch.lean` proves the final exponent implication once supplied with a concrete evaluator, accuracy and cost bounds, and common-scale/error data.

**The end-to-end 3/10 algorithm is not yet proved.** The arithmetic reduction and substantial local analytic machinery are formalized. The remaining work is chiefly the connection from exact row formulas to the actual counted S-side evaluator, then lens transfer and executable accuracy/cost proofs.

## Build-validated mathematical core

The user confirmed a green build after normalizing affected source files to Lean's `module` / `public import` form. That green tree includes the arithmetic, smoothing, finite-chirp, global-symbol, row-sum, and original-row Morse-coordinate bridge sources.

1. **Arithmetic and smoothing.** `Hyperbola.lean` gives the exact first-Riesz-mean reduction. Bernoulli/Fourier identities, mean-zero smoothing, box-spline moments, and the local smoothed-frequency decomposition are formalized. `BandSmoothEval/Assembly/Fast` prove the local accuracy statement at Y = N^(11/30); the literal per-column implementation is still too expensive.

2. **Finite chirp calculus.** The B-process, quadratic normal form, exact finite-interval K-step expansion, Hadamard quotient recurrence, top-derivative-only remainder, and saddle-coefficient formulas are formalized. The expansion retains the incomplete Fresnel factor and the actual endpoint corrections.

3. **Global order-16 symbol.** `GlobalSymbolUniform`, `GlobalSymbolTerms`, `GlobalSymbolChainBound`, and `GlobalSymbolVBound` establish
   |(symGV_(α,R))^(16)(v)| ≤ C R^16 (1+|v|)^(-12)
uniformly for R ≥ 16 and α ≥ 0, and give the K=8 remainder using only the 16th derivative's integrability.

4. **Abstract row summation.** `GlobalSymbolRowSum.lean` proves
   n^(-2) x₀² λ^(-8) = N^(-3) n^(-5) k^(-5),
with x₀² = nN/k and λ² = nNk. The shifted reciprocal-fifth product sum is Z₅², so every finite row set is dominated by the corresponding rowKernel sum. The abstract budget theorem gives a 1/N allocation once A Z₅² ≤ N².

5. **Original row to Morse coordinate.** The user-confirmed green `GlobalSymbolRow.lean` proves the exact amplitude identity
   ampR(X(v)) X'(v) = x₀² symGV_(α,R)(v), with α = 2πnh/x₀,
and changes the original finite t-integral into the incomplete Fresnel integral on the true endpoints v_m and v_Y. No compact cutoff is introduced.

## Newly committed row-ledger and normalized-remainder layer; awaiting the next build

The current `main` now has an exact K-term ledger for the actual stationary row:

- `stationaryRowChirpExpansion` records the incomplete Fresnel main term, every q_j boundary correction for 0 ≤ j < K at both true endpoints, and the K-step integral remainder.
- `stationaryRow_finite_chirp_expansion` instantiates the generic finite-chirp identity on the stationary-row derivative tower.
- `stationaryRow_integral_expansion` inserts that ledger into the original Poisson-row integral after the exact Morse substitution.

This is an identity, not an estimate: no endpoint or q_j term is omitted.

The same source chooses one global `stationaryRowOrder16Constant`, proves the associated L¹ bound, and uses it in `finite_chirp_stationaryRow_remainder_le_fixed_constant`. The new `stationaryRowRemainderCoefficient` packages the resulting R^16 coefficient. Finally, `stationaryRow_remainder_le_rowKernel` combines the chirp scale, x₀² = nN/k, λ² = nNk, and the outer n^(-2) weight to dominate each positive-index row by `rowKernel A N (n-1,k-1)`. `stationary_row_weight_identity_pos` supplies the matching conversion from positive analytic indices to zero-based call-set coordinates.

These new declarations are committed but have not yet been included in the user's green build. They need a fresh `lake build` validation. Once green, the abstract finite-row sum theorem applies directly to any concrete finite active set of positive stationary rows.

## Immediate next proof obligations

1. **Instantiate the row sum on the actual active call set.** Identify the finite S-side stationary-row set and show it is the set actually evaluated. Apply `finite_rowKernel_sum_le` to that exact set, then prove the coefficient budget A_R Z₅² ≤ N² for the chosen smoothing order R. The per-row normalization is now in source; call-set identification and the numerical budget are not.

2. **Formalize endpoint pairing and transition accounting.** The Lean ledger exposes the q_j terms, but the endpoint note's decomposition
   -s^(j+1) q_j(v) = B_j(v) + R_j(v)
is not yet formalized. Pair ordinary B_j terms with opposite-phase terms using the cotangent-derivative identities. Keep the central Taylor corrections R_j combined with the incomplete-Fresnel transition near v_Y = 0. At the lower endpoint, convert the complete Fresnel-tail/q_j package back to the original damped t in (0,1] integral. For the selected K=8 implementation, retain and match all q₀,...,q₇ terms in the transition band.

3. **Concrete S-side call sets and assembly.** `SSidePlan.lean` provides abstract counted plans for bulk (n,b,j), endpoint (n,k), and elementary n. The concrete cone call sets, cardinalities, and identity assembling their outputs into c_S remain open. Counting calls without tying each output to the computation performed is insufficient.

4. **Lens transfer and evaluator primitives.** Complete I1–I3: low-forest/root survival and cut-subtree decomposition; cut-to-balanced-dual accuracy including boundary terms; and exact identification of the unbalanced dual set with the S-side frequency set. Then prove FastBlocks moment evaluation, low-forest exponent/polylog node cost, and per-value correction accuracy.

5. **Common scale and final ledger.** Tie L,Y,Q, the dual length, smoothing order, and all cutoffs to one N; allocate every error within 1/N; construct a concrete `ArchData`; invoke the exponent theorem.

## Progress estimate

**Approximately 50% complete toward the actual N^(3/10+o(1)) algorithm.** The user-build-validated base includes the order-16 global symbol, abstract reciprocal-fifth row majorant, and exact row-to-Morse substitution. The new q_j ledger, common global constant, and exact conversion of the weighted K=8 row remainder into `rowKernel` close the local analytic normalization layer, but await build validation. About half the project remains: actual call-set assembly, endpoint pairing/transition handling, lens transfer, and evaluator cost/accuracy are not yet connected.

Detailed derivations remain in `3-10_endpoint_pairing_all_orders.md`, `3-10_chirp_endpoint_accounting.md`, `3-10_incomplete_chirp_expansion.md`, `3-10_global_symbol_rho_coordinate.md`, `3-10_balanced_1d.md`, `3-10_wp_b1_b2_audit.md`, `3-10_wp_b3_audit.md`, `3-10_wp_b4_audit.md`, `3-10_and_4-15_correction_region_cost.md`, and `3-10_verification_and_convention.md`.
