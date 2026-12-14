# Roadmap: the \(N^{3/10+o(1)}\) Hoying-sum algorithm

**Status: 2026-12-14.** The current main build is green (user-reported after
8ddc8e2). This document is the project map, not a commit diary. Detailed
derivations and audits remain in the linked notes.

## Target and present claim

The target is the first Riesz mean \(A_n=R(n+1)\), from which the divisor
summatory function follows, with a deterministic \(N^{3/10+o(1)}\) evaluation.
The exponent optimization is proved: the four original cost terms balance at
\[
  L=N^{3/10},\qquad Y=N^{11/30},\qquad Q=N/Y^2=N^{4/15}.
\]
The evaluator-aware architecture also proves the exponent theorem once its
evaluator, accuracy, and cost hypotheses are instantiated.

**What is not yet proved:** a concrete end-to-end evaluator satisfying all
those hypotheses. In particular, the current conditional theorem is not itself
a 3/10 algorithm: the lens-to-dual identities and several evaluator accuracy
and cost bounds remain open.

## What is genuinely in place

1. **Exact arithmetic reduction.** Hyperbola.lean proves
   \[
   R(N)=2(S-\mathrm{Corr})-\mathrm{Box}+\mathrm{Mid}.
   \]
   The real Bernoulli identity, Fourier expansion of \(B_2\), compact mean-zero
   defect identity, and box-spline moment/Fourier formulas are formalized.

2. **The smoothed frequency identity is now exact.** BandSmoothDecomp.lean
   regroups the actual frequency-smoothed Fourier sum and decomposes it into
   middle frequencies, dyadic smoothed bands, and an explicit overhang. The
   multiplier \(\operatorname{sinc}(2\pi n h/a)^r\) stays in the identity.
   This supersedes the old interface mismatch described in
   [3-10_smoothing_gap.md](3-10_smoothing_gap.md).

3. **A compact error theorem for the smoothed S-approximation is proved.**
   BandSmoothEval.lean, BandSmoothAssembly.lean, and BandSmoothFast.lean
   give the local Taylor evaluator, aggregate its error, and prove
   smoothS_box_fast_approx_compact. The concrete local choices are
   \[
   r=\lceil2\log N\rceil,\quad X_0=3,\quad B=2,\quad
   \kappa=50,\quad A=52,\quad d=\lceil434\log N+217\rceil.
   \]
   Under the theorem's scale hypotheses, with \(J=O(\log N)\), its error at
   \(Y=N^{11/30}\) is
   \[
      O\!\left(Y^2\log N\,N^{-2}\right)
        =N^{-19/15+o(1)}.
   \]
   This is a strong **accuracy** result, not yet a runtime result: the displayed
   evaluator has not been connected to a CountedPlan with a proved
   \(N^{3/10+o(1)}\) call count.

4. **The classical B-process infrastructure is formalized.** Frequency-first
   regrouping and column Poisson summation (OscRegroup.lean), finite-interval
   Poisson, row splitting, non-stationary estimates, model stationary phase,
   endpoint pairing, and the finite-interval chirp peeling/L1 API
   (FiniteChirp*.lean) are present. The old row-based route is a viable
   framework, but its quantitative global-symbol and endpoint packages below
   are still open. It should not be treated as complete merely because its
   identities and Lean interfaces build.

5. **The lens and evaluator architecture are substantially more honest.**
   Arch.lean derives the midpoint approximation from low-forest and balanced
   evaluator outputs instead of accepting an unrelated free hMid. CostPlan.lean
   makes output and cost sums use the same explicit finite call set.
   LensRuns.lean derives the finite-sum lens decomposition down to an actual
   root list plus a root-survival certificate.

6. **The correction and exponent bookkeeping are reduced.** CorrQuadrature
   reduces correction accuracy to per-defect evaluation; the correction plan
   counts the actual window. Exponents.lean, BalancedExponents.lean, and
   Arch.lean prove the parameterized exponent comparisons, including the
   Li \(9/28\) configuration and the research \(3/10\) configuration.

## The remaining proof-critical obligations

### A. Finish the S-side as an actual fast evaluator

This is the immediate go/no-go question after the new compact smoothing theorem.

- Instantiate the cutoff inequalities for \(h\), \(H_{\max}\), \(M_c\), \(J\),
  and the local Taylor parameters. With \(h=L/r\), the condition
  \(3Y\le 2\pi H_{\max}h\) requires \(H_{\max}\) on the order of
  \(N^{1/15}\log N\); the other dyadic and truncation inequalities must be
  made simultaneous.
- Turn the middle-frequency and smoothed-band outputs into explicit primitive
  calls. In particular, compress or otherwise accelerate the column sums:
  a sum over \(J\) bands and \(Y\) columns is not by itself a 3/10 cost proof.
  Define the same finite call sets for output and cost, prove their cardinality
  bound, and connect the resulting output to cS and the hS error ledger.
- If this route cannot supply the required call count, resume the row/B-process
  route rather than silently assigning it a fast cost. Its main outstanding
  analytic pieces are the global L1 symbol bound for the incomplete chirp,
  the uniform t=1,Y endpoint corrections (including the Fresnel transition),
  and the summed non-stationary remainders. See
  [3-10_incomplete_chirp_expansion.md](3-10_incomplete_chirp_expansion.md),
  [3-10_chirp_endpoint_accounting.md](3-10_chirp_endpoint_accounting.md),
  and [3-10_finite_interval_bprocess.md](3-10_finite_interval_bprocess.md).

### B. Finish the lens split and the balanced transfer

These are separate mathematical identities, not bookkeeping.

- **I1 — exact lens split.** LensRuns.lean has reduced this to the
  LensRoots.run_eq_nodeWeightSum survival certificate: prove that each
  emitted root's actual weighted Sladkey run equals its exact node-weight sum.
  This supplies the concrete low-forest/cut-subtree split.
- **I2 — cut-to-dual accuracy.** Prove that the contribution of the first
  \(m>P\) cut subtrees equals the declared balanced-dual target, with all
  boundary and endpoint terms and a quantitative error. This is the main lens
  analytic transfer.
- **I3 — index identification.** DualIndexPartition.fullValue_eq proves the
  abstract disjoint partition. Instantiate its unbalanced set as the actual
  frequency/index set used by the S-side evaluator and its balanced set as the
  transferred lens contribution, with matching boundary conventions.

The old shortcut that the \(m\le P\) forest tiles the entire lens is false;
the counterexample in [3-10_lens_partition.md](3-10_lens_partition.md) rules
it out. Do not revive lens_branch_small or use the pruned-forest count as a
bound for the full lens.

### C. Discharge the evaluator costs and remaining accuracy fields

- **Balanced side.** BlockPlan.lean proves the degree-6 block call count with
  exponent \(N^{1/14}M^{4/7}\), which reaches \(3/10\) at the target dual
  length. FastBlocks (polylog cost to evaluate the \(D+1\) moments of one
  block) and the block-output accuracy are still open. The reciprocal
  degree-2 candidate proves accuracy and an \(11/36\) query-count bound, but
  does not count moment evaluation, prove its per-band analytic identity, or
  meet the 3/10 target; it is not yet a FastBlocks instance.
- **Low forest.** LowForestPlan.lean counts nodes visited by the same recursion
  that computes the pruned forest. The matching exponent bound for the actual
  root family, plus a justified polylog per-node cost, still needs to be
  supplied.
- **S-side.** SSidePlan.lean provides the counted-plan interface for bulk,
  endpoint, and elementary terms. Concrete call sets, their cardinality
  bounds, and the assembly identity remain to be proved.
- **Correction.** The window call count is proved. The per-value defect
  evaluator's accuracy must still be supplied (exact B-spline evaluation or a
  certified numerical rule).
- **Scales and ledger.** Tie \(L,Y,P\), and the dual length to the same \(N\);
  then make every component error fit its \(1/N\) ledger allocation.

Conditional.lean remains the earlier, weaker specification with independent
midpoint and low-cost fields. Use Arch.lean plus the counted-plan constructions
as the target architecture; do not call a free CostBound field an algorithmic
cost. Classical factoring in \(N^{o(1)}\) is an allowed input, but it does not
discharge the analytic evaluator obligations.

## Recommended order of work

1. **Cost-test the new smoothed S evaluator.** First produce the explicit
   call set and its count, or establish that its column sums cannot meet
   \(N^{3/10+o(1)}\). This determines whether it replaces the old B-process
   route or only supplies its accuracy layer.
2. Prove the LensRoots survival certificate and instantiate I1.
3. Define the concrete balanced/unbalanced dual index sets; prove I2 and I3
   with the correct endpoint conventions.
4. Complete the balanced FastBlocks primitive and accuracy, the low-forest
   count, the S-side counted plans, and correction accuracy.
5. Instantiate the scales and error ledger; construct an actual ArchData
   and apply the already-proved exponent theorem.

## Progress estimate

**Approximately 40% complete toward the actual \(N^{3/10+o(1)}\) algorithm.**
This is a judgment about proof-critical mathematics and runtime, not lines of
Lean or volume of scaffolding. The algebraic reduction, exponent optimization,
smoothing identities, local evaluator error, and much of the architecture are
solid. The remaining work is concentrated in the global S-side cost,
lens-to-dual transfer, and per-call evaluator primitives—the obligations that
turn a conditional specification into a real algorithm.

For detailed derivations, retain the specialized notes rather than duplicating
them here: 3-10_balanced_1d.md, 3-10_wp_b1_b2_audit.md,
3-10_wp_b3_audit.md, 3-10_wp_b4_audit.md,
3-10_and_4-15_correction_region_cost.md, and
3-10_verification_and_convention.md.
