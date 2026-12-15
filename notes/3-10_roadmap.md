# Roadmap: deterministic N^(3/10+o(1)) divisor-sum algorithm

**Source review: 2026-12-15.** The latest user-confirmed whole-tree green build includes the actual pulled-back `ampR`, the `1/(2πi)` normalization, and the logarithmic Jacobian transport through `bc6a89b`. The subsequent source additions `38cdd77`, `827e278`, and `5b871c8` specialize the half-line construction to the actual Poisson row `(n,k)`: they define its saddle and λ scale, identify both phases with `Fphase` and `FmR`, and identify the transported amplitude density with the Morse coordinate times the stationary-row symbol tower. This row-specialization layer awaits the next whole-tree build. No new axioms or sorry placeholders were added. This is a dependency map, not a commit diary.

## Target and balance

Evaluate the first Riesz mean, and hence the divisor summatory function, in deterministic
N^(3/10+o(1)), with
L = N^(3/10), Y = N^(11/30), Q = N^(4/15), and smoothing order r of logarithmic size.

`Arch.lean` proves the final exponent implication once supplied with a concrete evaluator, accuracy and cost bounds, and common-scale/error data.

**The end-to-end 3/10 algorithm is not proved.** The strongest validated work is the arithmetic/smoothing core plus the global stationary-symbol calculus and exact row-to-Morse transformation. The open work is now concentrated in endpoint assembly, tying the analytic row identities to the counted S-side evaluator, and completing the lens transfer and executable cost/accuracy proofs.

## User-build-validated core (through f0bff8a)

The user confirmed `lake build` green, including after normalizing affected files to Lean's `module` / `public import` convention. That validates:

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

## Full-Poisson-lattice remainder layer (build-validated)

The source theorem `gcol_poisson` sums over every positive Poisson index k (written k+1 from a zero-based `ℕ` index). The condition k ≥ Qn classifies rows whose stationary point lies in [m,Y]; it does not truncate the Poisson sum. Likewise, the product-frequency cutoff in earlier estimates was a hypothesis used by the preliminary bounded-α symbol estimate, not the domain of `gcol_poisson`. The later uniform symbol estimate removes that restriction. Thus the correct remainder target is the full positive (n,k)-lattice, not an invented finite active row set.

These declarations make exactly that passage:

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
This is the full Poisson row domain. It does not prove the remaining endpoint terms are accounted for.

**Smoothing order and scale budget (closed).** `stationaryRowLogOrder N` is ⌊log₂ N / 2⌋. For N ≥ 2^128 it satisfies r ≥ 64 and r^16 ≤ N (`stationaryRowLogOrder_ge64`, `stationaryRowLogOrder_pow16_le`), and `stationaryRowBudgetThreshold` with `stationaryRowLogOrder_scale_budget` discharges C_row r^16 ≤ N^2 past an explicit threshold. The combined result `tsum_stationaryRowRemainderMass_log_order_le_one_div` bounds the full-Poisson K=8 remainder by 1/N for all N past that threshold.

## Endpoint ledger: arbitrary-order splits (build-validated through 9362599)

The last green tree is substantially beyond the first-two-term state:

- `chainF_succ_eq_ordinaryL_add` gives the all-level recurrence
  `g_(j+1)(v) = (g_j(v)/v)' + g_j(0)/v²` off resonance, with
  `g_j(v) = chainF G j 0 v`.
- `finite_chirp_endpoint_split_succ` and its stationary-row specialization split every
  positive peeled level into an ordinary derivative term and two adjacent saddle corrections.
  `stationaryRow_boundary_rewrite_succ` rewrites both true Morse endpoints at every level;
  resonance is deliberately excluded from these separated terms.
- `finite_chirp_endpoint_sum_split` sums the complete q-ledger through any finite order,
  and `finite_chirp_endpoint_sum_split_derivatives` replaces each central value by
  (G^{(2j)}(0)/(2^j j!)). Thus the q₀,…,q₇ ledger needed at K=8 is covered by a
  uniform finite-K identity, not eight unrelated lemmas.

The two-endpoint aggregation lemmas
`finite_chirp_endpoint_boundary_sum_split` and
`stationaryRow_endpoint_boundary_sum_split` are now **user-build-validated** through
`071e0be`. They collect the complete q-ledger at both actual endpoints without
termwise estimates. The source addition `stationaryRowEndpointLedger` packages
that identity with every saddle value replaced by the explicit even-derivative
coefficient; its wrapper theorem `stationaryRow_endpoint_boundary_ledger` is also
user-build-validated through `02af045`.

## Endpoint research versus Lean status

The endpoint research note `3-10_endpoint_pairing_all_orders.md` now contains the all-order
plus-pairing argument, full positive Poisson-index evaluator with exact transition-band
subtraction, integer-resonance treatment, high-α tail argument, and the transition-band
termwise match. Its §§21–24 record a complete analytic proof structure for the global symbol
(L^1) bound, including the bounded-α case. Those estimates and numerical cross-checks
are research-level verification; they must not be silently counted as Lean theorems.

The Lean `EndpointAlgebra` layer formalizes the generic coefficient recurrence and
support, sign-independent two-phase polynomial expansion, abstract change-of-variable
invariance, smooth-function IBP bridge, full-range paired-lattice summability, and the
order-one cotangent closed form. The half-line double-factorial correction recurrence is
user-build-validated through `9362599`; the concrete inverse-Morse `ChainRule` instance
and its all-order `Q_j` transport are validated through `208d81d`. The physical
logarithmic half-line chart, its nonvanishing Jacobian, and the common-profile derivatives
of the two original row phases are user-build-validated through `a85e988`.

The new `EndpointAlgebra.MorseHalfLine` module adds the chart
`T(t)=X(x₀,σe^t)), its nonvanishing Jacobian `X'(x₀,σe^t)σe^t`, and the scaled
derivation `D_T=(T')^{-1}d/dt). It proves `D_T(T)=1` and
`D_T(1/T)=-(1/T)^2), then encodes the actual row phases
`F₊(T)=-λx₀/T-(λ/x₀)T` and
`F₋(T)=(λ/x₀)T-λx₀/T`. The two phase derivative identities now hold in the same
physical derivation:
`D_T F₊=λx₀/T²-λ/x₀` and
`D_T F₋=λx₀/T²+λ/x₀`.
This is precisely the common derivative profile needed for the original sign-paired
Lemma-A coefficients, while avoiding the false claim that the *v*-derivatives of the
two transformed phases have the same derivative. The chart module and the common-profile phase derivatives are user-build-validated
through `a85e988`; the nonvanishing profiles, smooth reciprocals, and arbitrary-amplitude
paired `Q_j` identity are user-build-validated through `42e0218`.

The actual `ampR` pullback, normalization, and logarithmic Jacobian transport are
user-build-validated through `bc6a89b`. The source additions `38cdd77`, `827e278`, and
`5b871c8` now specialize this to the true row parameters
`x₀=√(nN/k)`, `λ=√(nNk)`: the factor identities `λx₀=nN`, `λ/x₀=k` identify the two
phases with `Fphase` and `FmR`, while
`stationaryRow_morseLog_density_eq_coordinate_mul_tower` identifies the transformed
amplitude density with `v·x₀² symGV(α,R,v)`. The row-specific paired `Q_j` theorem is
also stated. This source layer awaits validation. The remaining endpoint interface is
to identify these transported `Q_j` terms directly with the finite-chirp `qF`/`chainF`
ledger, and to recombine the two nonresonant half-lines with the incomplete-Fresnel
package at resonance. Higher-order closed-form lattice evaluations and resonance
branches, and the connection of the central-correction/Fresnel transition package to
the finite block evaluator, also remain open. The transition match is numerically checked
in the research note, not yet an end-to-end Lean evaluator theorem.

## Immediate proof obligations

1. ~~Instantiate the row-remainder scale.~~ **Done** (half-log order, threshold, full-lattice 1/N remainder).

2. **Complete the all-order endpoint package.** The two-endpoint q-ledger aggregation,
   derivative-explicit `stationaryRowEndpointLedger`, half-line central correction,
   concrete Morse transport, common-profile phase derivatives, arbitrary-amplitude
   paired `Q_j` formula, and actual `ampR` logarithmic transport are green through
   `bc6a89b`. The source additions `38cdd77`, `827e278`, and `5b871c8` specialize this
   package to `(n,k)`, prove the exact saddle/frequency factorization, identify the two
   Poisson-row phases, and identify the transported density with `v` times the actual
   stationary-row symbol tower. This awaits whole-tree validation. Next identify the
   transported `Q_j` terms directly with the existing finite-chirp `qF`/`chainF` ledger;
   then recombine the two nonresonant half-lines with the incomplete-Fresnel package at
   resonance. Finally compose with the full-range paired-lattice evaluator and exact band
   subtraction.

3. **Finish the lower-endpoint package.** Recombine q₀,…,q₇ and the incomplete-Fresnel tail
   at t=1 to the original damped integral before applying the lower-tail sinc bound. This
   identity and its certified evaluator/cost are not yet an end-to-end Lean result.

4. **Connect the row expansion to the concrete S-side evaluator.** `SSidePlan.lean` has
   abstract counted plans (bulk (n,b,j), endpoint (n,k), elementary n), but the actual
   calls, cardinalities, and identity assembling their outputs into c_S are missing.
   Do not confuse the untruncated k-domain of Poisson rows with the finite block-call set.

5. **Complete lens transfer and evaluator primitives.** Prove I1–I3: low-forest/root survival
   and cut-subtree decomposition; cut-to-balanced-dual accuracy including boundary terms;
   and exact identification of the unbalanced dual set with the S-side frequency set. Then
   prove FastBlocks moment evaluation, low-forest exponent/polylog node cost, and per-value
   correction accuracy.

6. **Close the common scale and final ledger.** Tie L,Y,Q, dual length, r, and every cutoff
   to one N; allocate all errors within 1/N; construct concrete `ArchData`; invoke the
   exponent theorem.

## Progress estimate

**Approximately 54% complete toward the actual N^(3/10+o(1)) algorithm.** The validated base
covers arithmetic/smoothing, the finite K-step chirp expansion, the uniform order-16 symbol,
exact row-to-Morse coordinates, and the full-lattice K=8 remainder with its concrete
logarithmic smoothing order. The validated Lean endpoint work now includes arbitrary-level
splitting, finite-K summation of all q_j terms, and aggregation at both true endpoints.
This advances the endpoint formalization subtask but not the larger evaluator architecture:
the Morse-to-Lemma-A instantiation, Fresnel endpoint evaluation, S-side construction, lens
transfer, and evaluator cost/accuracy remain major dependencies. The generic double-factorial recurrence, actual stationary-row half-line central-correction specialization, phase reciprocals, paired `Q_j` addition, and `ampR` logarithmic transport are build-validated through `bc6a89b`. The actual `(n,k)` saddle/phase/density identification and row-specific paired `Q_j` specialization in `38cdd77`–`5b871c8` are source-added and await validation.
Detailed derivations and audits remain in `3-10_endpoint_pairing_all_orders.md`, `3-10_chirp_endpoint_accounting.md`, `3-10_incomplete_chirp_expansion.md`, `3-10_global_symbol_rho_coordinate.md`, `3-10_balanced_1d.md`, `3-10_wp_b1_b2_audit.md`, `3-10_wp_b3_audit.md`, `3-10_wp_b4_audit.md`, `3-10_and_4-15_correction_region_cost.md`, and `3-10_verification_and_convention.md`.
