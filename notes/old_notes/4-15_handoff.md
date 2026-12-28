# Handoff: 4/15 work (2026-12-06)

> 3/10 reuse of these files (what fits, what does not, the cut-residual gap): see `../3-10_4-15_reuse_plan.md`.

## Working rules
- Repo: github.com/goracle/dirichlet-divisor-conjecture (public). Lake project: `DirichletDivisor/`.
- The owner builds Lean locally and reports errors. Do not install Lean or Mathlib in a cloud workspace.
- Give Lean fixes as whole theorems (or whole files), ready to paste. Not fragments.
- If you cannot commit, say so and hand over complete files with their paths.
- New files must also be imported in `DirichletDivisor/DirichletDivisor.lean`.
- Check for name clashes first (`Paired.regionSum` already existed).

## Status
**4/15 is NOT proved.** The high side is open. Today's Lean work is exactness plumbing for the low side.

Built green: everything up to `TruncatedCertificate.lean` (64d5198).
Pushed, build result not yet reported: `TruncatedSpines.lean` (3d4a2ee).

## Added under `DirichletDivisor/Paired/`
| File | Content |
|---|---|
| `RootBranchStability.lean` | fixed (`abs_add_le`, `add_le_add`) |
| `FourThreshold.lean` | `cumSet`, `cumSum`, `cumSum_eq_four_thresholds` |
| `ConditionalFourFifteen.lean` | `FourFifteenData`; `output_eq`, `totalCost_le` (conditional) |
| `GeneralWeightPartition.lean` | `nodeWeightSum`; branch and strip splits for any weight |
| `TruncatedRun.lean` | `truncRun`, `TruncCert`, `truncRun_exact`, `truncRun_cut_mIdx` |
| `TruncatedCertificate.lean` | `stripOK_of_invariant`, `truncCert_leaf`, `truncCert_branch` |
| `TruncatedSpines.lean` | `corners_of_spines_of_fireBounds`, `truncCert_branch_of_spines` |

## Caveats
- `FourFifteenData.lowVal` is a free function, not yet tied to `truncRun`. As stated, low could be zero
  with everything in high, so the theorem is bookkeeping only.
- `truncRun` evaluates leaves, strips and polygons as specification sums. No cost bound.
- `truncRun` returns `(0, [])` at fuel 0; `TruncCert` excludes that case.
- Spine and K/A bounds are still hypotheses in `truncCert_branch_of_spines`.

## Next steps
1. From root data, construct `TruncCert` for every node reached with `mIdx <= P`. Start from
   `weightedRunNodeData_of_rootDataWide` (`Sladkey/WeightedTopRunBridgeWide.lean`). Not yet checked whether
   it can be reused or must be mirrored.
2. Assemble the roots into `cumSum` at each of the four thresholds; replace the free `lowVal`/`split_exact`.
3. Cost: polynomial-weight moments (polygon, rows, columns), node count, and a link to the
   `N^(1/6) sqrt(P)` estimate in `4-15_spine_length_charge.md` sections 1-4 and 7.
4. Approximation error of the correction by `Pm`, `Pp`, and integer rounding of the thresholds.
5. **Open problem:** evaluate everything cut at `m > P` within `N^(4/15+o(1))`.

## High side, as far as read (notes were only partly read)
- `4-15_nonnull_bulk_self_duality.md` sec. 5: remaining sum
  `sum_{m >= q0+1} D_{q0}(m) m^(-5/4) e(-2 sqrt(N m) - 1/8)`, with `D_{q0}` a truncated divisor count.
- Recorded failures: absolute truncation, a second B-process (returns the original sum), naive 2D Poisson.
- `4-15_q1_q2_phase_aggregation.md` (new): the `(q_1,q_2)` phase-table has no exploitable
  structure. Keys fill the full `K^3` table (certified, uniform-random occupancy), full keys
  are all distinct, binomial = monomial count. Binomial coords `(theta_1,theta_2,theta_3)` are
  canonical (equivalence lattice = Z^3); fixed-B keys lie on a 1-D ray `theta = alpha_1*mu(B)`,
  but the real coefficient relation washes out mod 1. `M^{3/4}` phase-table cost is not reducible
  this way; `M^{4/7}` needs cancellation in the shell sum, not the table. Scripts in
  `notes/old_notes/q1_q2_scripts/`.
- `4-15_spine_length_charge.md` sec. 7: four independent thresholds, so no paired low tree is needed.
  The older gap list in `4-15_proof_ledger.md` still mentions a common traversal.
- The link between the recorded cut nodes and that analytic sum has not been established in this work.

## Conditional \(3/10\) candidate (2026-12-08)

See [3-10_conditional_case.md](3-10_conditional_case.md). This is a separate partial-first-Riesz/box-spline architecture, not the compact-spatial-cone construction in 4-15_nonnull_bulk_self_duality.md.

Its proposed parameters are
\[
L=N^{3/10},\quad Y=N^{11/30},\quad Q=N/Y^2=N^{4/15},
\quad M=N^{2/5+o(1)}.
\]
The local correction costs \(L N^{o(1)}\) expected time; the conditional low-spine charge with frontier \(P=Q\) costs \(N^{1/6}\sqrt Q\,\mathrm{polylog}N=N^{3/10+o(1)}\); the restricted high-cone table has shell cost
\[
\widetilde O\!\left(X^{3/4}+\sqrt N\,Q^{-3/2}X^{1/2}\right)
\]
and reaches \(N^{3/10+o(1)}\) at \(X\le M\). Under Li's contiguous normalized blocks, the cubic condition \(NaK^8/B^7\ll N^{-1/3}\) holds uniformly; the discarded quartic term is \(O(N^{-1/6})\), so the cubic table suffices. A quartic table is a conservative alternative, not required.

**Conditional only.** The exact partial-Riesz/low-forest split \(P=Q\), the finite-interval B-process (especially the \(a=Y\) incomplete saddle), the uniform analytic block-weight bound, exact high-child coverage, and the global error/rounding ledger remain open. No Lean build or theorem is implied.

Keep \(Q=N/Y^2\) distinct from the \(q_0\asymp N/H^2\) parameter in the other compact-spatial-cone transform. Also, the \(3/10\) table estimate budgets the full \(K^3\) first-two-coordinate table and does not rely on the occupancy experiment in 4-15_q1_q2_phase_aggregation.md; reconcile that note's stride-block convention with Li's contiguous normalized blocks before importing its detailed key-equivalence claims.

**Low/high partition on the REAL recursion:** see [3-10_low_forest_real_recursion.md](3-10_low_forest_real_recursion.md). Instrumented the actual weighted-Sladkey recursion (cuberoot/weighted_sladkey.py, computes A_n exactly) with the m>P frontier cut. Verified at n=1e9..1e13, P=n^{4/15}: (a) the split is EXACT and prefix-closed -- low_total+cut_total == recursion == hoying_sqrt(n), so every m>P high child is counted exactly once; (b) every low leaf has m<=P (injects into pairs(P)), injection sum within 4 sqrt(P)(1+logP/2); (c) low-branch count is N^{3/10+o(1)} -- a naive power fit reads 0.40, but the two-parameter fit is n^{0.295}(log n)^{2.6}, constant to +-1% vs n^{3/10}(log n)^{2.5}, so it is 3/10 with a nontrivial polylog (worth noting the o(1) hides ~(log)^{2.6}); (d) adding a D<=0.62t survival cutoff changes nothing -- m<=P already implies D<=0.62t, so the low forest terminates at the certified fallback automatically. STILL OPEN (structural): this cuts the FULL A_n recursion (a proxy); the actual low side is the smoothed-correction forest (sec 5.1), and the cut<->dual identification (cellwise sec 5) is separate. Scripts: transfer_check.py, tree_exponent.py, survival_cutoff.py.

**Finite-interval B-process + a=Y endpoint formula:** see [3-10_finite_interval_bprocess.md](3-10_finite_interval_bprocess.md). Derives the exact finite-interval B-process for each smoothed reciprocal row via truncated Poisson + incomplete stationary phase, giving the a=Y endpoint as the explicit closed form E_n = -sum_nu (phi(x_nu)/sqrt(kappa_nu)) Re[e(-2 sqrt(nN nu)) Phi(u_+)] / n^2, with Phi(w)=int_w^inf e^{-i pi u^2} du = (1/2)e^{-i pi/4} erfc(e^{i pi/4} sqrt(pi) w) a single complex erfc (Fresnel C,S). The a=1 endpoint is killed by smoothing (x_nu >= N^{3/10} in range). Verified numerically: adding the Fresnel factor removes ~75-85% of the interior-dual residual, and the leftover (cubic-saddle + amplitude-gradient) decreases with N (~N^{-0.2}), so the leading endpoint is asymptotically exact. Cost: O(polylog) per boundary row, <=N^{1/15} rows, rides inside the block evaluator at no extra exponent. STILL OPEN: the uniform certified bound on the higher-order remainder r_nu, the nonstationary tail constants, and coupling the Fresnel weight through the Li Chebyshev interpolation. Scripts: endpoint_formula.py, endpoint_decay.py.

**Analytic-pipeline checks:** see [3-10_analytic_pipeline_checks.md](3-10_analytic_pipeline_checks.md). Verified: Bernoulli expansion (3.1) and smoothing correction (2.2) exact (note: c_L(v) should be -E_L(-v), a sign fix); the B-process dual transform (3.3)-(3.7) with its SP constant 1/sqrt2 and phase +pi/4 reproduces the smoothed primal to 4 digits (smooth-cutoff test); the sharp-cutoff residual is order-one (~20% in three numerical tests) and is consistent with a leading incomplete-Fresnel endpoint. The active dual rows satisfy n<=sqrt(M/Q)=Y/h=N^{1/15+o(1)}, but this row count alone does not prove an O(N^{1/15+o(1)}) endpoint evaluator: the uniform endpoint formula, treatment of nonresonant k, and certified error/cost bound are still required; the low-side spine charge (growth lemma, spine length < n^{1/6}/sqrt m, injection pair-sum, total branch count 4 n^{1/6} sqrt P log P) all hold in the idealized forest, giving N^{3/10} at P=N^{4/15}. Still open: the exact partial-Riesz<->low-forest transfer/survival hypotheses, and the global bit/error ledger. Scripts in notes/old_notes/q1_q2_scripts/.

**Reconciliation + verification done:** see [3-10_verification_and_convention.md](3-10_verification_and_convention.md). The operative blocks are Li's contiguous blocks with normalized `t=j/K` in `[0,1)`; the curvature condition is `Na K^8 << B^7`. The prompt's literal `b=B+Kt, t=0..K-1` (stride-K integer) is an artefact giving the spurious `Na K^16 << B^7`; that is what `4-15_q1_q2_phase_aggregation.md` §4.4 used, now corrected. Verified in high-precision arithmetic: the R=3 cubic truncation error is o(1) (~1e-4) across the whole range `Q<=X<=M`, so the cubic table suffices and retaining q_4 is a harmless O(1) coordinate (same exponent); `|alpha_3|<=rho_X/8` and the cubic key collapses near X=M; and all four costs (M^{3/4}, sqrt N Q^{-3/2}X^{1/2}, L, N^{1/6}sqrt Q) = N^{3/10} exactly. The (q1,q2) keys still fill K^3 under the contiguous convention, so the q1_q2 note's fill conclusion is convention-robust and 4/15 stays blocked. Scripts in notes/old_notes/q1_q2_scripts/.

The \(4/15\) goal remains a reach target: it needs a genuinely faster aggregate evaluator (at least \(M^{4/7+o(1)}\) in the simplified smoothing/table balance, plus control of the restricted cubic-coordinate range), not a small adjustment to the present table.

