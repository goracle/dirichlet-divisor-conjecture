# Roadmap: deterministic `N^{3/10+o(1)}` divisor-sum algorithm

**Status: 2026-12-14.** This roadmap records proof dependencies, not a changelog. Detailed analytic derivations and audits remain in the linked notes.

## Target and chosen balance

Evaluate the first Riesz mean, and hence the divisor summatory function, in deterministic
[
N^{3/10+o(1)},qquad
L=N^{3/10},quad Y=N^{11/30},quad Q=N^{4/15}.
]
`Arch.lean` proves the final exponent implication once a concrete evaluator, its accuracy and cost, and common-scale/error data are supplied.

**The end-to-end (3/10) algorithm is not yet proved.** The arithmetic reduction and substantial local analytic machinery are formalized. The missing work is now chiefly the connection from exact row formulas to the actual counted S-side evaluator, followed by lens transfer and executable accuracy/cost proofs.

## Build-validated mathematical core

The user has confirmed a green build after normalizing the affected source files to Lean's `module` / `public import` form. That build validates the existing arithmetic, smoothing, finite-chirp, global-symbol, row-sum, and original-row Morse-coordinate bridge sources.

1. **Arithmetic and smoothing.** `Hyperbola.lean` gives the exact first-Riesz-mean reduction. Bernoulli/Fourier identities, mean-zero smoothing, box-spline moments, and the local smoothed-frequency decomposition are formalized. `BandSmoothEval/Assembly/Fast` prove the local accuracy statement at (Y=N^{11/30}); the literal per-column implementation is still too expensive.

2. **Finite chirp calculus.** The B-process, quadratic normal form, exact finite-interval K-step expansion, Hadamard quotient recurrence, top-derivative-only remainder, and saddle-coefficient formulas are formalized. The expansion retains the incomplete Fresnel factor and the actual endpoint corrections.

3. **Global order-16 symbol.** `GlobalSymbolUniform`, `GlobalSymbolTerms`, `GlobalSymbolChainBound`, and `GlobalSymbolVBound` establish
   [
   |(operatorname{symGV}_{\alpha,R})^{(16)}(v)|
   le C R^{16}(1+|v|)^{-12}
   ]
   uniformly for (R\ge16), (\alpha\ge0), and give the K=8 remainder from only the 16th derivative's integrability.

4. **Abstract row summation.** `GlobalSymbolRowSum.lean` proves the exact scale
   [
   n^{-2}x_0^2\lambda^{-8}=N^{-3}n^{-5}k^{-5},
   \qquad x_0^2=nN/k,quad \lambda^2=nNk,
   ]
   and dominates every finite set by the shifted reciprocal-fifth product sum (Z_5^2). The resulting majorant fits (1/N) when its common coefficient is at most (N^2/Z_5^2). The theorem is abstract in the call set: it does not yet identify the actual active rows or prove that the analytic row remainder has this same normalized weight.

5. **Original row to Morse coordinate.** The user-confirmed green source `GlobalSymbolRow.lean` proves the exact amplitude identity
   [
   \operatorname{ampR}(X(v))X'(v)
   =x_0^2\operatorname{symGV}_{\alpha,R}(v),
   \qquad \alpha=2\pi nh/x_0,
   ]
   and changes the original finite (t)-integral into the corresponding incomplete Fresnel integral, with true endpoints (v_m,v_Y). No compact cutoff is introduced.

## Newly committed row-ledger layer; awaiting the next build

The current `main` adds three connected declarations in `GlobalSymbolRow.lean`:

- `stationaryRowChirpExpansion` is the explicit K-term ledger: incomplete Fresnel main term, the full boundary sum over (q_j) for every (j<K) at both true endpoints, and the K-step integral remainder.
- `stationaryRow_finite_chirp_expansion` instantiates the generic finite-chirp theorem on the actual stationary-row derivative tower.
- `stationaryRow_integral_expansion` inserts that ledger into the original Poisson-row integral after the exact Morse substitution.

This is an exact identity, not an estimate: no (q_j) term or endpoint has been dropped. The user's last green build predates these additions, so they still require `lake build` validation.

The same file now also defines `stationaryRowOrder16Constant`, a single chosen global envelope constant, proves its L¹ consequence, and states `finite_chirp_stationaryRow_remainder_le_fixed_constant`. This replaces a row-by-row existential constant with one reusable constant, a necessary prerequisite for summing the actual row remainders. These declarations are also awaiting that build.

## Immediate next proof obligations

1. **Validate and normalize the row remainder.** Prove that the fixed-constant K=8 remainder, with (c=nN), (\nu=k), (x_0^2=nN/k), (\lambda^2=nNk), and the outer (n^{-2}) weight, is exactly bounded by `rowKernel A N (n-1,k-1)) for one explicit (A=O(R^{16})). Then instantiate the existing (Z_5^2) sum and prove the coefficient budget at the selected (R). This must use one constant across all rows.

2. **Endpoint package, not just the formal (q_j) ledger.** The Lean identity now exposes every (q_j), but the endpoint accounting note's split
   [
   -s^{j+1}q_j(v)=B_j(v)+R_j(v)
   ]
   is not yet formalized. The ordinary (B_j) terms must pair with the opposite-phase terms through the cotangent-derivative identities; the central Taylor corrections (R_j) must stay combined with the incomplete-Fresnel transition near (v_Y=0). At the lower endpoint, the entire Fresnel-tail/(q_j) package must be converted back to the original damped (t\in(0,1]) integral. For the selected K=8 implementation, keep all eight (q_0,\ldots,q_7) terms and match the transition band at the same order.

3. **Actual S-side call sets and assembly.** `SSidePlan.lean` provides abstract counted plans for bulk ((n,b,j)), endpoint ((n,k)), and elementary (n). The concrete cone call sets, their cardinalities, and the identity assembling their outputs into (c_S) are still open. Counting calls without tying each output to the work performed is insufficient.

4. **Lens transfer and evaluator primitives.** Complete I1–I3: low-forest/root survival and cut-subtree decomposition; cut-to-balanced-dual accuracy including boundary terms; and exact identification of the unbalanced dual set with the S-side frequency set. Then prove FastBlocks moment evaluation, low-forest exponent/polylog node cost, and per-value correction accuracy.

5. **Common scale and final ledger.** Tie (L,Y,Q), the dual length, smoothing order, and all cutoffs to one (N); allocate every error within (1/N); construct concrete `ArchData`; invoke the exponent theorem.

## Progress estimate

**Approximately 49% complete toward the actual (N^{3/10+o(1)}) algorithm.** The current build-validated base includes the order-16 global symbol, abstract reciprocal-fifth row majorant, and exact row-to-Morse substitution. The new exact (q_j) ledger and common-constant remainder bridge make the row analysis substantially more usable, but have not yet been build-validated. More than half the project remains because the normalized actual row sum, endpoint pairing/transition package, concrete S-side assembly, lens transfer, and evaluator cost/accuracy are not yet connected.

Detailed derivations remain in `3-10_endpoint_pairing_all_orders.md`, `3-10_chirp_endpoint_accounting.md`, `3-10_incomplete_chirp_expansion.md`, `3-10_global_symbol_rho_coordinate.md`, `3-10_balanced_1d.md`, `3-10_wp_b1_b2_audit.md`, `3-10_wp_b3_audit.md`, `3-10_wp_b4_audit.md`, `3-10_and_4-15_correction_region_cost.md`, and `3-10_verification_and_convention.md`.
