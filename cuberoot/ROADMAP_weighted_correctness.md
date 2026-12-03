# Roadmap: finishing the Lean correctness proof for the weighted Sladkey evaluator

Audience: GPT (and anyone else pushing to this repo).
Reviewed after the user-confirmed green build through commit `4b7e082` (2026-12-02). The latest
five-twelfths HKA API is committed separately and awaits the next local build. Paths are relative to
`DirichletDivisor/DirichletDivisor/Sladkey/`.

## 0. Goal

Prove in Lean that the default weighted evaluator computes A078567, i.e.

    (weightedEvaluateDefault n : ℝ) = weightedDivisorTarget n     -- Σ_{m≤n} d(m)(n+1−m)

for all n ≥ N₀ := 1562500000000^3 (≈ 3.8·10³⁶), with no `hstep` hypothesis. Together with
the already-proved Θ(n^(1/3) log n) operation count, this is the full statement.

Scope decision (owner to confirm): N₀ is forced by `rootLoop_head_rootDataWide`
(needs t ≥ 1.5625·10¹²). Small n is out of scope of the Lean theorem and should be
stated as such in the final docstring. Do not silently weaken or change N₀.

## 1. Current state (verify before trusting)

### Done
- No `sorry` / `admit` / `axiom` anywhere in the repo.
- **Complexity is finished and unconditional:**
  `weightedEvaluateDefaultOperationCount_theta_rpow` (`WeightedRootLoopComplexity.lean`),
  n ≥ N₀. `hDL` is discharged by `hDL_of_roots_wide` (`SurvFinal.lean`). The weighted cost
  equals the unweighted cost model exactly (`rootLoopWeightedOperationSum_eq_rootLoopFullSum`).
- **Target identities:** `weightedDivisorTarget_eq_pairTarget`, reflection formula
  (2·half − square), `weightedS1+S2+S3 = sqrtHalfRegion` (`WeightedTarget.lean`, `WeightedTop.lean`).
- **Top-level reduction:** `weightedEvaluateDefault_eq_weightedDivisorTarget_of_stateStepExact`
  (`WeightedTarget.lean:468`) holds assuming
  `hstep : ∀ a2 x2 y2 c2, WeightedTopSquareRootState n a2 x2 y2 c2 → weightedTopStepExact n (min (ceilCubeRoot (2*n)) (Nat.sqrt n)) 10 a2 x2 y2 c2`.
- **Local step exactness:** `weightedTopNodeRunStep_eq_of_sqrt`, `weightedTopStepExact_of_sqrtState_certificate`
  (`WeightedTopRunBridge.lean`) reduce one active top step to a
  `WeightedRunCertificate n 10 (Nat.sqrt n) (root node)`. Zero-height and empty-width/height
  nodes were handled in the 12-02 commits.
- `weightedRun_eq_regionSpec_of_certificate` (`WeightedRunCorrectness.lean`) turns a certificate into exactness.
- Root-level invariant data for emitted roots: `rootLoop_weightedRunInvariant_of_emitted`.
- The dedicated `WeightedTopRunBridgeWide.lean` module already contains
  `mkRoot_weightedHKA_wide` and `weightedRunNodeData_of_rootDataWide`: the root itself has complete
  data for the full `RootDataWide` range, with zero-length source spines.
- `rootDataWide_dimension_sum_le_sqrt` in `WeightedTopRunBridge.lean` provides the wide root's
  square-root fuel budget.
- **Wide certificate framework (build-confirmed):** `lctxWideG_D` and `rctxWideG_D` propagate
  `6 ≤ D` along source contexts; `weightedRunCertificate_of_spineDataWideG` is the wide analogue
  of the narrow certificate induction; `weightedRunCertificate_of_rootDataWide_spineData` wraps
  it at a `RootDataWide` root. The user confirmed a green build after the subsequent fixes.
- **Paired source paths (build-confirmed):** `WeightedRunSpinePaths` and
  `weightedRunSpinePaths_of_ctxWideG` extract left/right chains through the current node;
  `weightedRunSpinePaths_invariantCore` and `weightedRunInvariant_of_spinePaths` recover the
  non-box invariant fields. Commit `4b7e082`.
- **New weak entry interface (build-confirmed):** `rightStart_offsetBounds` isolates the
  right-child offset identity without curvature. `rightStart_weightedEntryBounds` and
  `leftStart_weightedEntryBounds` ask only for `D ≤ (5/12) * sqrt(n/D)`, using
  `eps1_child2_le_six` / `eps2_child1_le_six` and the direct left-child offset range. The three
  `WeightedTangentGeometry` parent/spine/tree adapters consume this weaker curvature.

### Not done (this is the work)
`hstep` is not discharged. Root-only wide node data already exists in
`WeightedTopRunBridgeWide.lean`. The wide recursive induction and root wrapper are build-confirmed.
The latest commit also extracts paired wide-context paths and the base invariant, but the wrapper
still assumes
`hData : ∀ M, LCtxWideG n 10 0 M → RCtxWideG n 10 0 M → WeightedRunNodeData n 10 M`;
the descendant provider is still the critical missing theorem.

### Stale documents (do not treat as current)
`cuberoot/upper_bound_status.pdf`, `upper_bound_theorem.pdf`, `lean_roadmap.pdf`,
`weighted_sladkey_notes.pdf`, and §2 of `a078567_lean_summary.pdf` list (DL)/(SL)/TreeHq as open
assumptions or say complexity is open. The Lean code supersedes them.

## 2. Work packages

Dependency order: WP1 ‖ WP2 ‖ WP3 → WP4 → WP5. WP1 is the critical path and the main risk.

### WP1 (critical): certificates for head roots, s ≤ rootLoopHeadLimit t = ⌈t/11⌉

Problem. The root wrapper `weightedRunCertificate_of_rootDataWide_spineData` now uses the
wide contexts, but it still takes `hData : ∀ M, LCtxWideG n 10 0 M → RCtxWideG n 10 0 M →
WeightedRunNodeData n 10 M` as a *hypothesis*. Root-only data exists; data for *descendant* nodes
does not. The new wide induction is only the recursion framework, not the analytic provider.

Deliverables (names are suggestions):
1. `rootDataWide_dimension_sum_le_sqrt` : **implemented and build-confirmed** in `WeightedTopRunBridge.lean`.
2. `weightedRunNodeData_of_ctxWide` : still open. For `LCtxWideG n 10 0 M` and `RCtxWideG n 10 0 M`, produce `WeightedRunNodeData n 10 M`
   (invariant plus a `WeightedRunSpineData`: `IsLeftSpine`/`IsRightSpine` chains, `leftEps/leftOffset/rightEps/rightOffset`,
   post-strip boxes, and the `leftK/leftDepth/rightK/rightDepth` bounds at every spine index).
3. **Implemented and build-confirmed:** `lctxWideG_D`, `rctxWideG_D`, and
   `weightedRunCertificate_of_spineDataWideG`, extending the two contexts through the same
   branch induction as `treeSpan3_ind_wide` and using propagated `D ≥ 6` for opposite-head restarts.
4. **Wrapper implemented and build-confirmed:** `weightedRunCertificate_of_rootDataWide_spineData`.
   It proves the requested root certificate conditional on the still-open universal wide node-data
   provider; it is not yet the unconditional deliverable.

How to attack deliverable 2.
- Entry bounds at spine heads: `mkRoot_weightedEntryBounds`, `leftStart_weightedEntryBounds`,
  `rightStart_weightedEntryBounds` (`WeightedSpineEntryBounds.lean`, `WeightedTopRunBridge.lean`).
- K/depth bounds along a spine: `SurvSpineHKA.lean` has exact coefficient `4/5` in its cross-survival lemmas. The original
  versions assumed parent curvature `D_j ≤ (2/5)√(n/D_j)` (equivalently the stricter
  `25 D_j^3 < 4n`). The new `*_five_twelfths` variants use only
  `D_j ≤ (5/12)√(n/D_j)`: cubing gives the exact `25/144` bound already accepted by
  `hK_core`. This is important for right-spine parents, where the geometric theorem naturally
  gives `5/12`, not `2/5`. In contrast, `DLSpine.lean`'s general endpoint route returns `92/100`,
  still too weak for the `4/5` depth field.
- Exact open inequalities for a non-root chain head and its spine:
  (a) when a head is a child of parent P, derive the entry-compatible curvature
  `(P.F.D : ℝ) ≤ (5/12) * sqrt ((n : ℝ) / (P.F.D : ℝ))`, now required by the
  weighted entry bounds (the root and left-head cases already get the stronger `2/5`); the old `1/25`-scale requirement was only needed for the stronger
  lineage `mu` estimate and has been removed from this interface. Current `LeftHeadWideG` /
  `RightHeadWideG` assumptions still only give `P.F.D ≥ 6`;
  (b) for a chosen chain `N 0,...,N m`, derive the survival-crossing hypotheses
  `((N 0).F.p : ℝ) ≤ t/10000` (left) or `((N 0).F.q : ℝ) ≤ t/10000` (right), the
  entry product `50 ≤ p₀q₀`, the endpoint cube bound `q₀^3 ≤ (25/144)n` (left) /
  `p₀^3 ≤ (25/144)n` (right), and parent curvature
  `∀ j < m, D_j ≤ (5/12)√(n/D_j)`. The previous `4/25`/`2/5` parent restriction is
  stronger than needed for the weighted HKA estimates.
  The wide root itself is now handled separately by `mkRoot_weightedHKA_wide`, so these
  conditions concern non-root heads or positive-length root spines.
- Check whether branch dimensions `w,h ≥ 11` imply (a) and the parent-only curvature
  condition in (b). If not, isolate the failed branch-to-curvature implication as a standalone
  theorem statement before attempting the full context provider.
- `WeightedTangentGeometry.lean` (the no-second-strip estimates) is what consumes these bounds to produce `hGeom`.
  Read its interface before choosing the spine data shape.

Acceptance: supply `weightedRunNodeData_of_ctxWide` so `weightedRunCertificate_of_rootDataWide_spineData`
can be called with no analytic hypothesis beyond `RootDataWide n N` and `0 < n`.

### WP2: certificates for tail roots, ⌈t/11⌉ < s ≤ rootLoopLastRoot n (rootLoopXMin n)

`SurvHexLoopHeadTailUpper.lean` (docstring of `rootLoopFullSum_upper`) states every later emitted root has span ≤ 20
and is a one-step terminal or empty leaf of work ≤ 11. Find the lemma that proves this (it is used in that file) and
reuse it.

Deliverable: `rootLoop_tail_weightedRunCertificate` : for such s, `WeightedRunCertificate n 10 (Nat.sqrt n) (mkRoot s (rootLoopW n s) (rootLoopH n s) (rootLoopC1 n s) (rootLoopC2 n s))`
via `.empty` / `.terminal` / `.fallback`.
- `hInv` from `rootLoop_weightedRunInvariant_of_emitted` (valid for any emitted root, not just small s).
- The only real content is the outside-edge conditions `hVOutside` / `hUOutside` on the post-strip node
  (`n < H …`). See `weightedTerminalChoice_eq_regionSpec_of_selectedBoundary` and `WeightedBranchBoundary.lean`.
- Check the fallback constructor's selected axis (`w ≤ h` vs the terminal `w ≤ C`) so the right edge fact is proved.

Do **not** pivot to `C1 = 3` (`SurvHexLoopC3.lean`). `rootLoopFullSum` and the Θ theorems are hardwired to
`rootLoopXMin` (C1 = 1), so a pivot forces redoing complexity. Keep it only as an emergency fallback.

### WP3: reachable state ⇒ root index

Deliverable: if `WeightedTopSquareRootState n a2 x2 y2 c2` and the active condition of `weightedTopStepExact`
holds (`xMin < sqrt (n/(a2+1)) < sqrt n`), then `1 ≤ a2 ≤ rootLoopLastRoot n (rootLoopXMin n)`,
`x2 = rootLoopX2 n a2`, `y2 = rootLoopY2 n a2`, `c2 = rootLoopC2 n a2`, and the node in `weightedTopStepExact`
is `mkRoot a2 (rootLoopW n a2) (rootLoopH n a2) (rootLoopC1 n a2) (rootLoopC2 n a2)`.
Use `rootLoopStopA1` (a `Nat.find`) minimality; `sqrt (n/a1)` is antitone in a1, so the stop condition is monotone.
Existing helpers: `rootLoop_candidate_emitted` (converse direction), `rootLoopSignedDimensions_of_emitted`.
Also confirm the zero-width / zero-height cases dispatch to the lemmas added on 12-02 rather than to WP1/WP2.

### WP4: discharge `hstep`

Deliverable: for n ≥ N₀ (so t := n^(1/3) ≥ 1.5625·10¹²), `hstep` of
`weightedEvaluateDefault_eq_weightedDivisorTarget_of_stateStepExact`.
Case split on s ≤ ⌈t/11⌉ (WP1 + `weightedTopStepExact_of_sqrtState_certificate`) vs the tail (WP2).
Needs the `weightedTop_x4Big_of_defaultCutoff` / `weightedTop_crossingWindow_of_defaultCutoff` inputs; these are
specific to the default C1 = 1 cutoff, which is what we use.

### WP5: final theorem and packaging

- `weightedEvaluateDefault_correct (n) (hn : N₀ ≤ n) : (weightedEvaluateDefault n : ℝ) = weightedDivisorTarget n`.
- A combined theorem stating correctness and the Θ(n^(1/3) log n) bound for the same n ≥ N₀.
- Docstring stating scope (n ≥ N₀), the Lean/Python correspondence caveat below, and the A078567 index convention
  (`weightedDivisorTarget n` = Σ_{m≤n} d(m)(n+1−m)).
- Add the new modules to `DirichletDivisor.lean` (note `WeightedFloorProofs` is imported twice there; harmless).
- Update `a078567_lean_summary.pdf`/`.tex` so it stops listing discharged assumptions.

## 3. Risks and open questions

1. **WP1 spine-end hypotheses** (above). Highest risk. If the unweighted survival proof does not yield reusable
   spine data for every node, this needs new math. Report this early, with the exact inequality needed.
2. **Lean/Python fidelity.** The Lean `step` / `weightedRun` / `weightedEvaluate` is matched to
   `weighted_sladkey.py` by inspection and testing only. `weightedEvaluate` is `noncomputable`, so Lean cannot be
   run against Python. If feasible, add a computable mirror and compare on small n. Not required for the theorem
   but it closes the transcription gap. Also note `floorLinSqrt` clamps a negative discriminant to 0 where Python raises;
   the offset invariant is what reconciles them on reachable nodes.
3. **Threshold consistency.** N₀ must be identical across correctness and complexity statements.

## 4. Working conventions

- No `sorry`, no `axiom`. If something cannot be proved yet, state it as an explicit hypothesis of a theorem
  (the repo's existing style: "cited inputs ⇒ conclusion") and list it in the file docstring.
- Keep hypotheses of new theorems minimal; do not add a hypothesis to make a goal go through unless it is
  also listed as an open obligation in this file.
- Commit small and often; each commit should leave `lake build` green.
- When a work package is finished or blocked, update the "Current state" section of this file in the same commit.
- Past-commit names that reference "stale" PDFs: prefer the Lean statements over any PDF dated before 2026-11-29 10:43.

## 5. Definition of done

`lake build` is green with no `sorry`/`axiom`, and the repo contains an unconditional theorem

    ∀ n ≥ 1562500000000^3, (weightedEvaluateDefault n : ℝ) = weightedDivisorTarget n

alongside `weightedEvaluateDefaultOperationCount_theta_rpow`.

### Fresh work after the 12-02 review

- **WP1 curvature progress (Claude's commit `cdeadef`, extended by subsequent commits):**
  `WeightedHeadCurvature.lean` is imported by the project root. It contains
  `rootDataWide_curvature` for wide roots, `left_child_curvature_of_branch` for a left child
  that itself branches (2/5), and `right_head_curvature_of_right_parent` for the right-of-right
  case (5/12). The latter uses `right_block_kappa_band` plus `right_child_B`; the full local
  curvature toolkit is build-confirmed, but it is not yet the universal curvature provider
  required for every selected source-spine parent.

- **WP2 short-tail control-flow progress:** `SurvHexLoopTail.lean` now has
  `step_empty_or_terminal_of_span_le_20`: at (C=10), span at most 20
  excludes fallback and branching. `WeightedTopRunBridgeWide.lean` has
  `rootLoop_tail_weightedRunCertificate_of_outsideCorners` and the matching
  exactness adapter. These are still conditional on the selected post-strip
  outside-corner bounds (`hVOutside` / `hUOutside`); those geometric bounds
  have not yet been proved for every emitted tail root.

- The namespace and dependent-case equality issue in
  `SurvHexLoopTail.lean` was corrected in commit
  `598d92054f8c94b7a30da527c987786fe952ca20`. That correction is awaiting
  the user's next `lake build`.


- **WP3 root-index recovery (build-confirmed):** `weightedTopSquareRootState_rootLoopIndex`
  identifies the active square-root state with its emitted root-loop index using the
  minimality of `rootLoopStopA1`.


- WP3 is now packaged more tightly in `WeightedTopRunBridgeWide.lean`:
  `weightedTopSquareRootState_rootLoopIndex` no longer needs a separate
  `9 ≤ n) hypothesis, since the active-state assumption already contains
  both strict square-root bounds. The companion
  `weightedTopSquareRootState_activeNode_eq_rootLoop` identifies the exact
  Farey rectangle built by `weightedTopStepExact` with the concrete
  `mkRoot a2 ...` node at that index. The main
  `DirichletDivisor.lean` aggregate now imports
  `WeightedTopRunBridgeWide`, so these declarations are included in the
  normal project build. These latest changes await build verification.


- **WP1(a) right-parent curvature (Claude, build-confirmed):** `WeightedHeadCurvature.lean` now also has
  `left_child_B` (`1560 p_P D_P^2 <= n` for a branch `P` with wide left child), `leftHeadCurv_arith`,
  `left_head_curvature_of_qle` and `left_head_curvature_of_right_parent` (`P` a right child, so `q <= p`,
  `D <= 5p`). Together with the root and left-child lemmas, curvature of `P` is now covered for every head
  except **head = right child `R'` of a right child `P`**. There the available bounds (block bound at `P`,
  `right_child_K_small` at `R'`: `1560 q_P D_P^2 <= n`) only give `n >= 5.76 D^3` (numeric worst case
  `(p,q) = (39388,165)`), short of `6.25 D^3`. Curvature constant `k = 5/12` would suffice there; either
  find a sharper estimate or check whether the entry bounds tolerate `k = 5/12` instead of `2/5`.

- **WP1(a) right-of-right: constant weakening (Claude, build-confirmed):** numerically, for a right child `P`
  whose right child is a branch head, the two available facts (`right_block_node`'s two-term inequality and
  `right_child_K_small`'s `1560 q D² ≤ n`) only give `n/D³ ≥ ≈5.99` over all Farey pairs `(p,q)`, `q ≤ p`,
  `249.6 q < D < 1000 q` (worst `(3867934, 16880)`; searched `m ≤ 3·10⁵`, `pq = m(m+1)`). That is `k ≈ 0.4086 < 5/12`
  but not `2/5`. The weighted entry bounds only conclude `eps ≤ 13/2` pre-strip, and `k = 5/12, c = 2` gives `ε' ≤ 1 + 5 = 6`.
  So: `eps1_child2_le_six` / `eps2_child1_le_six` (`EntryBounds.lean`) and `rightStart/leftStart_weightedEntryBounds`
  now take curvature `5/12`; `curv_two_fifths_le_five_twelfths` adapts existing `2/5` callers (one site in
  `WeightedTangentGeometry.lean`). Still open: (i) an analytic Lean proof of `D ≤ (5/12)·sqrt(n/D)` for the
  right-of-right head, i.e. `144 D³ ≤ 25 n`, from the two facts above (band `D/q ≤ 249.6` is covered directly by
  `1560 q D² ≤ n`; the band `249.6 < D/q < 1000` needs the block inequality; `D/q ≥ 1000` is `right_block_kappa`);
  (ii) propagating `5/12` up through `hκ` in the `from_parent` / `spines_and_lineageBounds` / `treeSpines` chain.


- **WP1(a) right-of-right curvature proof added (ChatGPT, build-confirmed):** WeightedHeadCurvature.lean now has
  right_child_B (the right child's K-survival estimate in the parent's coordinates),
  rightHeadCurv_arith, and right_head_curvature_of_right_parent. The arithmetic proof splits at D = 270q:
  for D ≤ 270q, 1560qD² ≤ n directly gives n ≥ (144/25)D³; for D > 270q,
  the right-block inequality plus K² = 4pq+1 forces p ≥ (8819/10000)D, which gives the
  same 5/12 curvature. The bounded D < 400 case is covered by the wide-root scale
  n ≥ 20000³. The node-level theorem assumes P is a right child, P branches, its
  right child branches (so it can start the left spine), and the parent post-strip box.
  This replaces the previous finite numerical scan with a uniform arithmetic argument.
  The WeightedTangentGeometry adapters from_parent, and_lineageBounds, and of_treeSpines
  now carry the 5/12 interface, so this weaker curvature reaches the weighted branch geometry.
  Both code updates were subsequently included in the user's green build.

- **WP1's precise remaining gap:** the universal provider `weightedRunNodeData_of_ctxWide` must
  supply `WeightedRunSpineData` for arbitrary paired wide contexts. `SurvLeftEntryWide.lean` and
  `SurvRightEntryWide.lean` already construct shifted source spines with exact `4/5` depth and
  `39/250` K bounds, but they require endpoint smallness
  `m(M) ≤ c t` and `D(M) ≤ 9 c t`, with `c ≤ 1/10000`. Arbitrary `LCtxWideG` / `RCtxWideG`
  contexts do not include these endpoint inequalities. The new `5/12` HKA API removes the
  stricter parent-curvature requirement, but does not manufacture the missing small-entry and
  product/cube inputs. Thus the remaining theorem is a genuinely global descendant-survival
  statement, or the certificate constructors must be redesigned to avoid requiring full HKA
  fields at every leaf. `box2''_post_wide` and `treeSpan3_ind_wide` provide useful box infrastructure,
  but still need to be converted into the exact per-spine `leftBoxes` / `rightBoxes` fields.
  WP2 still has the selected outside-corner inequalities; WP3 is implemented and build-confirmed.

- **Build-fix pass (Claude, build-confirmed):** `WeightedRunCorrectness.lean` hκ now `5/12` in the three
  `weightedRunCertificate_branch_from_parent*` wrappers (matches the Tangent theorems). In `WeightedHeadCurvature.lean`
  the failing `rightHeadCurv_arith` was removed; `right_head_curvature_of_right_parent` now uses the new
  `WeightedRightBlockBand.lean` (`right_block_kappa_band`, block inequality for `270 q ≤ D`, via the rationalization
  `E·Q = 3p − q − K`) plus `right_child_B`, so `hBig` is only used for `n ≥ 10⁶`. Also fixed: `hg` needs
  `eps1 + (if FireCol then 1 else 0)`, `hn` ordering, `right_child_B` `q·` factor and Nat cast.

- WP1 survival-HKA curvature alignment (ChatGPT, pending user build): SurvSpineHKA.lean now adds
  left_hKA_entry_cross_survival_five_twelfths and
  right_hKA_entry_cross_survival_five_twelfths. They retain the exact 4/5 depth output and
  the same entry bounds (p₀ or q₀ small, product at least 50, opposite initial cube at most
  25n/144), but weaken every parent-curvature requirement to
  D_j ≤ (5/12)√(n/D_j). This is precisely the curvature delivered by the right-of-right
  parent theorem, and cubing it gives the 25/144 coefficient consumed by hK_core. The older
  stricter lemmas remain available to avoid breaking existing callers. The declarations are
  pending the next user lake build.

- Latest confirmed build: the user reported `lake build` green after commit `4b7e082`
  (Extract paired wide-context source spines). The next source commit `b759d15` adds the
  five-twelfths HKA variants and is not yet build-confirmed. Paired paths and base invariants
  are build-confirmed, but no general `WeightedRunSpineData` provider exists. WP3 is complete;
  WP2 remains conditional on selected outside-corner inequalities.

