# Handoff: 4/15 work (2026-12-06)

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
  `notes/q1_q2_scripts/`.
- `4-15_spine_length_charge.md` sec. 7: four independent thresholds, so no paired low tree is needed.
  The older gap list in `4-15_proof_ledger.md` still mentions a common traversal.
- The link between the recorded cut nodes and that analytic sum has not been established in this work.
