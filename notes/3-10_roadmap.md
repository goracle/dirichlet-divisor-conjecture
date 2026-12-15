# Roadmap: deterministic N^(3/10+o(1)) divisor-sum algorithm

**Source review: implementation through 6cf393e; roadmap refresh committed as 415677b (2026-12-14).** This is a dependency map, not a commit diary. The user-confirmed green build is the tree through `1c1b225`. The full-lattice row-summation layer described below is newer and still needs `lake build`; do not treat it as build-validated yet.

## Target and balance

Evaluate the first Riesz mean, and hence the divisor summatory function, in deterministic
N^(3/10+o(1)), with
L = N^(3/10), Y = N^(11/30), Q = N^(4/15), and smoothing order r of logarithmic size.

`Arch.lean` proves the final exponent implication once supplied with a concrete evaluator, accuracy and cost bounds, and common-scale/error data.

**The end-to-end 3/10 algorithm is not proved.** The strongest validated work is the arithmetic/smoothing core plus the global stationary-symbol calculus and exact row-to-Morse transformation. The open work is now concentrated in endpoint assembly, tying the analytic row identities to the counted S-side evaluator, and completing the lens transfer and executable cost/accuracy proofs.

## User-build-validated core (through 1c1b225)

The user confirmed `lake build` green after normalizing affected files to Lean's `module` / `public import` convention. That validates:

1. **Arithmetic and smoothing.** `Hyperbola.lean` gives the exact first-Riesz-mean reduction. Bernoulli/Fourier identities, mean-zero smoothing, box-spline moments, and the local smoothed-frequency decomposition are formalized. `BandSmoothEval/Assembly/Fast` establish the local accuracy statement at Y = N^(11/30); the literal per-column implementation is still too expensive.

2. **Finite chirp calculus.** The B-process, quadratic normal form, exact finite-interval K-step expansion, Hadamard quotient recurrence, top-derivative-only remainder, and saddle-coefficient formulas are formalized. The expansion retains the incomplete Fresnel factor and all endpoint q_j corrections.

3. **Global order-16 symbol.** `GlobalSymbolUniform`, `GlobalSymbolTerms`, `GlobalSymbolChainBound`, and `GlobalSymbolVBound` establish
   |(symGV_(α,r))^(16)(v)| ≤ C r^16 (1+|v|)^(-12)
uniformly for r ≥ 16 and α ≥ 0. The bound uses one fixed global constant and gives an L¹ majorant for the K=8 remainder.

4. **Row geometry and normalization.** `GlobalSymbolRowSum.lean` proves
   n^(-2) x₀² λ^(-8) = N^(-3) n^(-5) k^(-5),
with x₀² = nN/k and λ² = nNk. The shifted reciprocal-fifth product is summable with total `rowZetaFive^2`.

5. **Exact row-to-Morse bridge.** The user-green `GlobalSymbolRow.lean` proves
   ampR(X(v)) X'(v) = x₀² symGV_(α,r)(v), with α = 2πnh/x₀,
and converts the original finite t-integral to the incomplete Fresnel integral on its actual endpoints. No compact cutoff is introduced.

## New full-Poisson-lattice remainder layer (committed; build pending)

The source theorem `gcol_poisson` sums over every positive Poisson index k (written k+1 from a zero-based `ℕ` index). The condition k ≥ Qn classifies rows whose stationary point lies in [m,Y]; it does not truncate the Poisson sum. Likewise, the product-frequency cutoff in earlier estimates was a hypothesis used by the preliminary bounded-α symbol estimate, not the domain of `gcol_poisson`. The later uniform symbol estimate removes that restriction. Thus the correct remainder target is the full positive (n,k)-lattice, not an invented finite active row set.

The new, not-yet-build-checked declarations make exactly that passage:

- `tsum_rowKernel_eq`, `tsum_rowKernel_le_one_div`, and `summable_rowKernel` give the full-lattice reciprocal-fifth mass.
- `stationaryRowRemainderBudgetConstant` factors the coefficient as C_row r^16, with C_row independent of N,n,k.
- `stationaryRowRemainderMass` packages the actual weighted K=8 remainder for each zero-based pair, allowing the endpoints to vary by row.
- `stationaryRowRemainderMass_le_rowKernel`, `summable_stationaryRowRemainderMass`, and `tsum_stationaryRowRemainderMass_le_one_div` dominate and sum those actual remainders over all positive n,k.

The resulting conditional estimate is
[
  \sum_{n,k\ge1} \text{weighted K=8 row remainder}_{n,k}
  \le N^{-1}
  \quad\text{provided}\quad C_{\rm row}r^{16}\le N^2.
]
This is the full Poisson row domain. It does not yet prove the remaining endpoint terms are accounted for, nor does it by itself instantiate r as the chosen integer-valued logarithmic smoothing order in the global scale ledger. These new declarations are committed but unverified until the next user build.

## Immediate proof obligations

1. **Instantiate the row-remainder scale.** Tie the `r` in `ampR` to the chosen logarithmic smoothing order and discharge C_row r^16 ≤ N² for all sufficiently large N. This should be a routine polylogarithm-versus-power absorption once the concrete integer choice of r and its threshold are in the common scale ledger.

2. **Finish endpoint pairing and the Fresnel transition.** The exact Lean ledger contains q₀,...,q₇ at both endpoints. Formalize
   -s^(j+1) q_j(v) = B_j(v) + R_j(v), pair the ordinary B_j terms with the opposite-phase row by the all-order cotangent-derivative sums, and keep the central corrections R_j combined with the incomplete-Fresnel transition across v_Y = 0. At t=1, recombine the lower q_j/Fresnel package to the original damped integral before bounding it. The research note gives the all-order formula and the full-range regularized lattice sum; the term-by-term Lean bridge and certified transition evaluator remain open.

3. **Connect the row expansion to the concrete S-side evaluator.** `SSidePlan.lean` has the abstract counted plans (bulk (n,b,j), endpoint (n,k), elementary n), but the actual calls, cardinalities, and identity assembling their outputs into c_S are missing. The untruncated k-domain of the Poisson row and the endpoint-only summations must not be conflated with the finite block-call set used by the evaluator.

4. **Complete lens transfer and evaluator primitives.** Prove I1–I3: low-forest/root survival and cut-subtree decomposition; cut-to-balanced-dual accuracy including boundary terms; and exact identification of the unbalanced dual set with the S-side frequency set. Then prove FastBlocks moment evaluation, low-forest exponent/polylog node cost, and per-value correction accuracy.

5. **Close the common scale and final ledger.** Tie L,Y,Q, the dual length, r, and every cutoff to one N; allocate all errors within 1/N; construct a concrete `ArchData`; invoke the exponent theorem.

## Progress estimate

**Approximately 50% complete toward the actual N^(3/10+o(1)) algorithm.** The build-validated base covers the arithmetic/smoothing core, K-step chirp identity, uniform order-16 symbol, reciprocal-fifth row normalization, and exact row-to-Morse bridge. The new full-lattice sum is a meaningful extension but is awaiting compilation. About half the overall work remains, chiefly all-order endpoint/transition matching, concrete S-side assembly, lens transfer, and evaluator cost/accuracy.

Detailed derivations and audits remain in `3-10_endpoint_pairing_all_orders.md`, `3-10_chirp_endpoint_accounting.md`, `3-10_incomplete_chirp_expansion.md`, `3-10_global_symbol_rho_coordinate.md`, `3-10_balanced_1d.md`, `3-10_wp_b1_b2_audit.md`, `3-10_wp_b3_audit.md`, `3-10_wp_b4_audit.md`, `3-10_and_4-15_correction_region_cost.md`, and `3-10_verification_and_convention.md`.
