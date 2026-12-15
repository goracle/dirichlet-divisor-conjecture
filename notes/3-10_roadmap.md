# Roadmap: the \(N^{3/10+o(1)}\) Hoying-sum algorithm

**Status: 2026-12-14 (evening; repo HEAD 6408a7a).** The user reports a
green Lake build for all files. The order-16 global-symbol theorem and its
K=8 finite-chirp remainder instantiation are now Lean theorems in the repo
(GlobalSymbolVBound). The Lean tree contains no `sorry` and no `axiom`.
This is the project map, not a commit diary. Detailed derivations remain in
the linked notes.

## Target and honest claim

Evaluate the first Riesz mean \(A_N=R(N+1)\), and hence the divisor summatory
function, in deterministic \(N^{3/10+o(1)}\) time. The exponent optimization
is proved and balances at
\[
 L=N^{3/10},\qquad Y=N^{11/30},\qquad Q=N/Y^2=N^{4/15}.
\]
Arch.lean proves the exponent theorem once its evaluator, accuracy, and cost
fields are instantiated.

**There is not yet an end-to-end \(3/10\) evaluator.** The arithmetic
decomposition and much of the analytic and evaluator infrastructure are
formalized, but the concrete S-side cost, lens-to-dual transfer, and several
primitive evaluator bounds are not assembled into ArchData.

## What is in place

1. **Exact arithmetic reduction.** Hyperbola.lean proves
   \[
   R(N)=2(S-\mathrm{Corr})-\mathrm{Box}+\mathrm{Mid}.
   \]
   The Bernoulli/Fourier identities, mean-zero smoothing defect, and
   box-spline moment/Fourier formulas are formalized.

2. **Exact smoothing identity and a strong local accuracy theorem.**
   BandSmoothDecomp.lean preserves the sinc multiplier and exactly splits the
   weighted frequency sum into middle frequencies, dyadic smoothed bands, and
   overhang. BandSmoothEval, BandSmoothAssembly, and BandSmoothFast prove the
   local Taylor evaluator and the compact end-to-end error estimate. With
   \(r=\lceil2\log N\rceil\), \(X_0=3\), \(B=2\), \(\kappa=50\),
   \(A=52\), and \(d=\lceil434\log N+217\rceil\), the error at
   \(Y=N^{11/30}\) is \(N^{-19/15+o(1)}\), under the stated scale hypotheses.
   This is an **accuracy result**, not a \(3/10\) runtime result.

3. **The literal smoothed S evaluator fails the target count.** In
   oscTruncSmoothFast, each of \(J=O(\log N)\) dyadic bands loops over the
   retained \(Y\) columns and calls evalBandLocal separately. In the first
   band, essentially all \(Y\) columns pass the Taylor branch at the intended
   scale. The direct implementation therefore performs at least
   \(Y=N^{11/30}\) local column evaluations, and in the displayed form
   \(O(JY)\), before their internal Taylor costs. Since \(11/30>3/10\), this
   route cannot be declared fast without a new batched/shared-column
   evaluator. Keep its proved error estimate; do not assign it a CountedPlan
   cost it does not have.

4. **The B-process framework and exact finite-interval recurrence are
   formalized.** Column Poisson, row splitting, the first-derivative
   non-stationary bound, model stationary phase, and endpoint infrastructure
   are present. FiniteChirp.lean proves the exact \(K\)-fold incomplete-chirp
   expansion on every finite interval. FiniteChirpL1.lean proves the
   whole-interval remainder bound from the \(L^1\) norm of the \(2K\)-th
   amplitude derivative. FiniteChirpCoeff.lean gives the exact saddle
   coefficients.

5. **Endpoint algebra is substantially further along than the older notes
   imply.** EndpointAlgebra.Coefficients proves the order-by-order
   coefficient recurrence and support; ChangeOfVar proves its invariance
   under the Morse-coordinate substitution; Bridge connects the smooth
   recurrence to osc_ibp_iter and gives the endpoint expansion; Lattice
   proves exact full-lattice-minus-transition-band subtraction;
   Cotangent handles order one; Summability handles every positive order.
   The newer all-orders research note also closes the analytic upper-endpoint
   ledger at the \(K=8\) operating point, including O-HA and the
   transition-band term match. These analytic estimates are documented
   research proofs, not yet a single Lean theorem instantiating the full row
   sum and error ledger. The earlier
   3-10_endpoint_l1_symbol_closure.md diagnosis that the B_j/F_m pairing
   lacked a definition is superseded by the later all-orders note and the
   EndpointAlgebra modules.

6. **The lens/evaluator architecture and exponent bookkeeping are real
   interfaces, not a completed algorithm.** Arch.lean derives the midpoint
   approximation from the low and balanced evaluator outputs. CostPlan.lean
   ties cost to an explicit CountedPlan call set. LensRuns.lean reduces the
   finite lens split to an emitted-root list and survival certificate.
   BlockPlan proves the degree-6 block query count. CorrectionPlan and
   LowForestPlan expose the corresponding counted interfaces.

## Closed: the \(K=8\) global-symbol chirp remainder

The m=16 global symbol bound is formalized and builds green:
\[
 \int_{\mathbb R}\left|\operatorname{iteratedDeriv}\,16\,
   g_{\alpha,r}(v)\right|\,dv \le C r^{16},
 \qquad 0\le\alpha,\quad 16\le r,
\]
and it is instantiated in FiniteChirpTopL1 at K=8. The chain of modules:

- GlobalSymbolUniform: uniform constants for the order-16 rho-derivative
  coefficients and for the derivatives of the composed symbol G.
- GlobalSymbolTerms: the three term estimates (small-rho, large-rho
  off-diagonal, large-rho diagonal), for arbitrary alpha.
- GlobalSymbolChainBound: defines symGV(alpha,R)(v) = symG(alpha,R)(r(v)),
  the symbol composed with the Morse coordinate, and assembles the 17 chain-rule
  terms into O(R^16 rho^16) for rho <= 1 and O(R^16 rho^-12) for rho >= 1.
- GlobalSymbolVBound: transfers both tails to the physical variable v with
  the majorant (1+|v|)^-12, proves integrability of the 16th derivative
  and `exists_integral_norm_iteratedDeriv_symGV_16_le`, and concludes
  `finite_chirp_remainder_symGV_8` and its fully combined form
  `exists_finite_chirp_remainder_symGV_8_bound`:
  the whole-interval K=8 remainder is at most
  (1/(4 pi |lam|))^8 * hadNorm(8,0) * C * R^16 * int (1+|v|)^-12.

The exponent bookkeeping is unchanged: with R of order log N the selected
finite-interval error is O(r^16 N^{1-19(8)/30}) = N^{-61/15+o(1)}, well
below the 1/N allocation. Two caveats on scope:

- The theorem is stated for the symbol amplitude alone. Nothing outside the
  GlobalSymbol* files and RhoAsymptotics references symGV yet, so it is **not**
  yet wired into RowAssembly/RowBand or any S-side ledger.
- The earlier Lean-vs-research-note gap is closed for this item only. The
  analytic endpoint-ledger estimates in 3-10_endpoint_pairing_all_orders.md
  (O-HA, transition-band term match) are still research proofs, not a single
  Lean theorem instantiating the full row sum and error ledger.

## Immediate target: the B-process row assembly

RowAssembly already proves the exact split J = window + outer pieces
(`row_split`) and the inequality `row_assembly`, with the window entering
only as a value Wmain and error epsW. Next:

1. Connect the saddle-free endpoint expansions and transition band to the
   exact Poisson rows, supplying the outer-piece remainders from the K=8
   finite-chirp bound above (the `h^L_J`, `h^R_J` terms).
2. Sum the non-stationary, endpoint, transition-band and whole-interval
   remainders over the same call sets used by SSidePlan.
3. Do not confuse an abstract recurrence or an endpoint research audit
   with a completed S-side evaluator.

## Other proof-critical obligations

### A. Lens split and balanced transfer

- **I1 — root survival.** Prove LensRoots.run_eq_nodeWeightSum for the
  actual emitted roots. This supplies the concrete low-forest/cut-subtree
  split.
- **I2 — cut-to-dual accuracy.** Show the first \(m>P\) cut subtrees equal
  the declared balanced-dual target, including boundary and endpoint terms
  and a quantitative error.
- **I3 — index identification.** Instantiate DualIndexPartition's
  unbalanced set as the actual S-side frequency/index set and its balanced
  set as the transferred lens contribution, with matching boundaries.

The claim that the \(m\le P\) forest tiles the whole lens is false; the
counterexample in 3-10_lens_partition.md rules it out. Do not revive
lens_branch_small or use the pruned-forest count as a bound for the full lens.

### B. Evaluator primitives and accuracy

- **Balanced side.** The degree-6 block query count reaches \(3/10\) at the
  target dual length. FastBlocks still needs a polylogarithmic evaluator for
  all \(D+1\) moments of a block and a block-output accuracy theorem.
  The reciprocal degree-2 candidate has an \(11/36\) query-count bound but
  lacks counted moment evaluation and its per-band identity.
- **Low forest.** The node recursion is counted, but the exponent bound for
  the actual root family and a justified polylog cost per node remain open.
- **S-side.** SSidePlan has bulk, endpoint, and elementary CountedPlan
  interfaces. Its concrete call sets, cardinality bounds, and assembly
  identity remain open. The direct smoothed per-column implementation above
  is not a valid \(3/10\) instance.
- **Correction.** The window call count is proved. The per-value defect
  evaluator still needs certified accuracy, via exact B-spline evaluation or
  a certified numerical rule.
- **Scales and ledger.** Tie \(L,Y,P\), and dual length to the same \(N\);
  instantiate every component error within its \(1/N\) allocation.

Conditional.lean remains the weaker specification with independent
midpoint and low-cost fields. Use Arch.lean and the CountedPlan
constructions as the target. A free CostBound field is not an algorithmic
cost proof. Classical factoring in \(N^{o(1)}\) is allowed, but does not
discharge analytic evaluator obligations.

## Recommended order

1. ~~Prove the fixed-order \(m=16\) global symbol bound and instantiate
   the \(K=8\) finite-chirp remainder.~~ **Done** (GlobalSymbolVBound).
2. Assemble the B-process row evaluator and sum its stationary-endpoint,
   transition-band, non-stationary, and whole-interval remainder costs.
3. Prove I1 root survival, then I2 cut-to-dual accuracy and I3 index
   identification.
4. Finish FastBlocks and its accuracy, low-forest cost, the concrete S-side
   CountedPlans, and correction accuracy.
5. Instantiate the common scales and error ledger; build actual ArchData and
   invoke the proved exponent theorem.

## Progress estimate

**Approximately 47% complete toward the actual \(N^{3/10+o(1)}\) algorithm**
(up from 46%: only the global-symbol/K=8 item closed, and it was a small
fraction of the remaining work). The arithmetic reduction, exponent
optimization, smoothing identity and local accuracy theorem, finite-interval
chirp recurrence with its K=8 global-symbol remainder, endpoint algebra, and
much of the evaluator architecture are solid. The percentage remains below
half because the B-process row assembly, concrete S-side CountedPlan,
lens-to-dual transfer, and balanced, low-forest, and correction evaluator
bounds still block an end-to-end ArchData instance.

Detailed work remains in 3-10_balanced_1d.md, 3-10_wp_b1_b2_audit.md,
3-10_wp_b3_audit.md, 3-10_wp_b4_audit.md,
3-10_endpoint_pairing_all_orders.md,
3-10_chirp_endpoint_accounting.md,
3-10_and_4-15_correction_region_cost.md, and
3-10_verification_and_convention.md.
