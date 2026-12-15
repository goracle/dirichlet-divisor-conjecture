# Roadmap: deterministic \(N^{3/10+o(1)}\) divisor-sum algorithm

**Status: 2026-12-14.** This is the compressed project map. Detailed derivations and audits remain in the linked notes.

## Target and balance

Evaluate the first Riesz mean, hence the divisor summatory function, in deterministic
\(N^{3/10+o(1)}\) time. The selected balance is
\[
L=N^{3/10},\qquad Y=N^{11/30},\qquad Q=N^{4/15}.
\]
`Arch.lean` proves the final exponent implication once supplied with a concrete evaluator, accuracy, cost, and common-scale data.

**There is not yet an end-to-end \(3/10\) algorithm.** The analytic reduction and selected K=8 symbol/remainder machinery are substantially formalized, but the concrete S-side evaluator, the lens transfer, and several cost/accuracy proofs are still missing.

## Build-validated core

1. **Arithmetic and smoothing.** `Hyperbola.lean` proves the exact Riesz-mean reduction. Bernoulli/Fourier identities, mean-zero smoothing, box-spline moments, and the local smoothed-frequency decomposition are formalized. `BandSmoothEval/Assembly/Fast` prove the local accuracy statement at \(Y=N^{11/30}\); the literal per-column implementation is not the target runtime.

2. **Finite chirp and row calculus.** The B-process, quadratic normal form, finite-interval K-fold chirp expansion, quotient/Hadamard remainder bounds, and saddle coefficient formulas are formalized. The exact finite-interval identity retains the incomplete Fresnel factor and true endpoint corrections.

3. **Global order-16 symbol.** The user-confirmed green build includes `GlobalSymbolUniform`, `GlobalSymbolTerms`, `GlobalSymbolChainBound`, and `GlobalSymbolVBound`. These prove
   \[
   |(\operatorname{symGV}_{\alpha,R})^{(16)}(v)|
   \le C R^{16}(1+|v|)^{-12}
   \]
   uniformly for \(R\ge16\), \(\alpha\ge0\), and give the top-derivative-only K=8 finite-chirp remainder.

4. **Summed K=8 majorant.** The user has now confirmed a green build including `GlobalSymbolRowSum.lean`. For positive row indices, the exact scale identity is
   \[
   n^{-2}x_0^2\lambda^{-8}=N^{-3}n^{-5}k^{-5},
   \qquad x_0^2=nN/k,\quad \lambda^2=nNk.
   \]
   The shifted reciprocal-fifth product sums to \(Z_5^2\), so every finite row set has majorant at most \(A Z_5^2/N^3\). It fits the \(1/N\) allocation when \(A Z_5^2\le N^2\). The remaining work is to derive the actual row bound with the same constant and active call set; the abstract summability theorem alone does not do that.

## Current bridge in source; awaiting build validation

`GlobalSymbolRow.lean` is now on `main`. It establishes the exact pointwise Morse-coordinate identity
\[
\operatorname{ampR}(X(v))X'(v)
=x_0^2\operatorname{symGV}_{\alpha,R}(v),
\qquad \alpha=2\pi n h/x_0,
\]
and the exact finite-interval substitution
\[
\int_m^Y \operatorname{ampR}(t)e(F_{c,\nu}(t))\,dt
=e^{-4\pi i\sqrt{c\nu}}
\int_{v_m}^{v_Y}G(v)e^{-2\pi i\sqrt{c\nu}v^2}\,dv,
\]
with \(G\) represented by the stationary-row derivative tower. It also packages the scaled tower into a finite-\(v\)-interval K=8 remainder bound using only the 16th derivative's integrability. Thus the exact original-row-to-incomplete-Fresnel bridge is now in source, not merely the formal symbol identity.

**Still open at this point:** instantiate the generic finite-chirp expansion on the row to expose and organize all q\(_j\) boundary terms; expose a single row-independent L¹ constant and convert the K=8 remainder into `rowKernel`; sum it over the exact S-side call set. This new source has not yet been build-validated; the last user-confirmed green build predates it.

## Remaining proof-critical work

- **Original row to finite chirp:** prove the exact substitution on \([m,Y]\), identify its endpoint coordinates, and instantiate the finite-interval expansion on those endpoints. Preserve the incomplete Fresnel factor and all q-terms.
- **Endpoint/transition accounting:** connect the q\(_j\) boundary corrections and the lower-endpoint Fresnel tail to the all-order lattice subtraction, with the selected K=8 conventions. No endpoint or artificial split-point term may be silently discarded.
- **Actual K=8 row sum:** tie the new row remainder to `GlobalSymbolRowSum`, prove the coefficient condition for the chosen \(R\), and sum it over the exact finite stationary-row call set alongside the non-stationary and endpoint errors.
- **Concrete S-side evaluator:** define finite bulk, endpoint, and elementary call sets; prove the plus/minus phase and shifted Poisson-index assembly; prove cardinality bounds and attach each counted plan to the work actually performed. The literal per-column loop costs \(Y=N^{11/30}\), too much.
- **Lens transfer:** I1 prove exact low-forest/root survival and cut-subtree decomposition; I2 prove cut-to-balanced-dual accuracy including boundary terms; I3 identify the unbalanced dual set with the S-side frequency set. The claim that the \(m\le P\) forest alone tiles the whole lens is false; retain the counterexample in `3-10_lens_partition.md`.
- **Evaluator primitives:** prove FastBlocks moment evaluation and block accuracy; the actual low-forest exponent/polylog node cost; and per-value correction accuracy (exact B-spline or certified quadrature). Query counts alone are insufficient.
- **Common scale and error ledger:** tie \(L,Y,P\), dual length, and all cutoffs to one \(N\); allocate every error within \(1/N\); construct a concrete `ArchData` instance and invoke the final exponent theorem.

## Recommended order

1. Build-validate `GlobalSymbolRow.lean`; instantiate the generic finite-chirp expansion on the original row and expose its complete q-term boundary ledger.
2. Extract a row-independent global-symbol L¹ constant; convert the weighted K=8 remainder to `rowKernel` on the actual call set.
3. Complete concrete S-side call sets, assembly, and counted costs.
4. Complete I1–I3 lens transfer and the balanced, low-forest, and correction evaluator accuracy/cost proofs.
5. Tie all scales and error allocations together; construct and build `ArchData`.

## Progress estimate

**Approximately 47% complete toward the actual \(N^{3/10+o(1)}\) algorithm.** The global order-16 symbol and its finite-row reciprocal-fifth majorant are now user-build-verified. The actual transformed-amplitude bridge has been committed but is awaiting build validation. More than half the work remains because row-to-chirp endpoint assembly, the concrete S-side plan, lens transfer, and the evaluator/cost obligations are not yet connected into one computation.

Detailed derivations remain in `3-10_endpoint_pairing_all_orders.md`, `3-10_chirp_endpoint_accounting.md`, `3-10_incomplete_chirp_expansion.md`, `3-10_global_symbol_rho_coordinate.md`, `3-10_balanced_1d.md`, `3-10_wp_b1_b2_audit.md`, `3-10_wp_b3_audit.md`, `3-10_wp_b4_audit.md`, `3-10_and_4-15_correction_region_cost.md`, and `3-10_verification_and_convention.md`.
