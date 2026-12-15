# Roadmap: the \(N^{3/10+o(1)}\) Hoying-sum algorithm

**Status: 2026-12-14.** The user reports a green Lake build after the
BandSmoothFast reciprocal rewrite. This is the project map, not a commit
diary. Detailed derivations remain in the linked notes.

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

## Immediate analytic/formalization target: close the \(K=8\) chirp remainder

The all-orders endpoint analysis chooses \(K=8\); therefore the global
incomplete-chirp recurrence needs the \(m=16\) symbol derivative, not an
arbitrary family of orders. The remaining key analytic theorem is
\[
 \int_{\mathbb R}
   \left|\operatorname{iteratedDeriv}\,16\,
     g_{\alpha,r}(v)\right|\,dv
 \le C r^{16},
 \qquad 0\le\alpha\le 2\pi,\quad 16\le r,
\]
followed by its instantiation in FiniteChirpL1 at \(K=8\). The research notes
give the all-\(\alpha\) estimate, but it is not yet formalized in Lean.

The best formalization coordinate is
\[
 \rho=\frac{v+\sqrt{v^2+4}}2,\qquad
 v=\rho-\rho^{-1},\qquad
 \frac{d}{dv}=\frac{\rho^2}{1+\rho^2}\frac{d}{d\rho}.
\]
In this coordinate the symbol amplitude is
\[
 \widetilde g_{\alpha,r}(\rho)
 =\frac{2\rho^5}{1+\rho^2}
   \operatorname{sinc}(\alpha/\rho^2)^r,
\]
and the Jacobian is \((1+\rho^2)/\rho^2\). This removes square roots and
makes both tails rational. The detailed derivative-coefficient recurrence
and two-tail envelope are in
[3-10_global_symbol_rho_coordinate.md](3-10_global_symbol_rho_coordinate.md).
The selected finite-interval error is
\[
 O(r^{16}N^{1-19(8)/30})
 =O(r^{16}N^{-61/15})
 =N^{-61/15+o(1)},
\]
comfortably below the \(1/N\) allocation.

Formalization status of that theorem (2026-12-14): the coordinate identities
(RhoCoordinate/RhoAsymptotics), the coefficient layer (RhoDerivNumerators/
RhoDerivLarge: small-rho, large-rho off-diagonal, diagonal), the exact chain
rule (RhoChain), the uniform sinc-power bound (SincPow), the u>0 tail bound
(SincTail), the closed-form sinc composition estimate (SincChain), the crude
prefactor derivative estimate (PDeriv), and the product-rule estimate
(GlobalSymbolRho) are all present. The user confirmed these files build green
before the latest L1-interface and tail-comparison patches.

The m=16 pointwise envelope now has a short, explicit assembly:
- for rho <= 1, rhoDerivCoeff(16,j) = O(rho^(16+j)) and
  G^(j) = O(R^j rho^(-j)), so every chain-rule term is O(R^16 rho^16);
- for rho >= 1, off-diagonal coefficients are O(rho^(-(18-j))),
  G^(j) = O(R^j rho^(4-j)), giving O(R^16 rho^-14), while the diagonal
  term is O(R^16 rho^-12).
The new tail comparisons in RhoAsymptotics convert these to
O(R^16 (1+|v|)^-12). The sharp small-rho P-derivative lemma supplied by
Claude is a valid optional strengthening, but is not needed for this
m=16 envelope: the existing crude PDeriv bound already gives the needed
rho^(-j) factor after the product rule.

FiniteChirpTopL1 adds the missing top-derivative-only interface:
integrability of G^(2K) alone propagates inward through the nested Hadamard
quotients, and bounds the K-fold remainder by
(4*pi*|lambda|)^(-K) * hadNorm(K,0) * integral ||G^(2K)||.
This avoids the old unnecessarily strong assumption that every G^(j) is
integrable. The latest FiniteChirpTopL1 and RhoAsymptotics tail-comparison
commits have not yet been confirmed by a fresh local Lake build. The remaining
formal work in this subproblem is to assemble the fixed-order v-space
pointwise envelope, prove its L1 bound, and invoke FiniteChirpTopL1 at K=8.

After this theorem, finish the concrete row assembly: connect the saddle-free
endpoint expansions and transition band to the exact Poisson rows, and sum
the non-stationary and endpoint remainders with the same call sets used by
SSidePlan. Do not confuse an abstract recurrence or an endpoint research
audit with a completed S-side evaluator.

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

1. Prove the fixed-order \(m=16\) global symbol bound in the \(\rho\)
   coordinate, then instantiate the \(K=8\) finite-chirp remainder.
2. Assemble the B-process row evaluator and sum its stationary-endpoint,
   transition-band, non-stationary, and whole-interval remainder costs.
3. Prove I1 root survival, then I2 cut-to-dual accuracy and I3 index
   identification.
4. Finish FastBlocks and its accuracy, low-forest cost, the concrete S-side
   CountedPlans, and correction accuracy.
5. Instantiate the common scales and error ledger; build actual ArchData and
   invoke the proved exponent theorem.

## Progress estimate

**Approximately 46% complete toward the actual \\(N^{3/10+o(1)}\\) algorithm.**
The arithmetic reduction, exponent optimization, smoothing identity and local
accuracy theorem, finite-interval chirp recurrence, endpoint algebra, and
much of the evaluator architecture are solid. The global-symbol ingredients
are now largely formalized, but the order-16 v-space envelope and its L¹
instantiation are not yet a Lean theorem. The percentage remains below half
because the concrete S-side CountedPlan, lens-to-dual transfer, and balanced,
low-forest, and correction evaluator bounds still block an end-to-end
ArchData instance.

Detailed work remains in 3-10_balanced_1d.md, 3-10_wp_b1_b2_audit.md,
3-10_wp_b3_audit.md, 3-10_wp_b4_audit.md,
3-10_endpoint_pairing_all_orders.md,
3-10_chirp_endpoint_accounting.md,
3-10_and_4-15_correction_region_cost.md, and
3-10_verification_and_convention.md.
