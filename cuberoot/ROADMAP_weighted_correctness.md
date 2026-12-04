# Roadmap: finishing the Lean correctness proof for the weighted Sladkey evaluator

Audience: GPT (and anyone else pushing to this repo).
Reviewed after the user's 2026-12-02 confirmation that the current main-branch state builds green,
including the enriched source-spine box packaging and parent-box recursion from `3c21757`.
The source refinements in `3925a87` and `1aa73c4` initially failed the user's build. The reported
errors were repaired in `35bc7b4`, `2bd1d4c`, and `c8064a8`; the subsequent heartbeat refactor
was committed in `854bda9`, and the user has confirmed the build is green through `82ab512`.
Paths are relative to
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
  `weightedRunSpinePaths_of_ctxWideG` extracts paired left/right chains through the current node (its left context now carries the parent-box enrichment);
  `weightedRunSpinePaths_invariantCore` and `weightedRunInvariant_of_spinePaths` recover the
  non-box invariant fields. Commit `4b7e082`.
- **New weak entry interface (build-confirmed):** `rightStart_offsetBounds` isolates the
  right-child offset identity without curvature. `rightStart_weightedEntryBounds` and
  `leftStart_weightedEntryBounds` ask only for `D ≤ (5/12) * sqrt(n/D)`, using
  `eps1_child2_le_six` / `eps2_child1_le_six` and the direct left-child offset range. The three
  `WeightedTangentGeometry` parent/spine/tree adapters consume this weaker curvature.

### Not done (this is the work; refreshed 2026-12-03)
`hstep` is not discharged. Root-only wide node data exists, and the wide recursive induction,
root wrapper, paired path extraction, and inherited left-head parent-box transport are build-confirmed.
The actual descendant provider remains absent:
`hData : ∀ M, LCtxWideG n 10 0 M → RCtxWideG n 10 0 M → WeightedRunNodeData n 10 M`.
The new `WeightedRunSpinePaths_branchEndpointGeometry` supplies post-strip boxes and all strict-parent
`5/12)-curvature at genuine branch endpoints. The conditional
`weightedRunSpinePaths_branchEndpointHKA` then reduces all spine K/depth fields to the two heads'
small-axis and product inequalities, plus an opposite-axis cube estimate only for a zero-length spine.
The strip-sensitive branch-certificate constructor now avoids HKA altogether when neither strip fires.
Thus the next critical task is to derive the head-entry bounds from the actual paired context ancestry
(or strengthen the certificate interface so it only asks for HKA in cases where it is mathematically used),
then assemble the descendant provider. Do not mistake the HKA assembler for that provider.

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

- The namespace and dependent-case equality issue in `SurvHexLoopTail.lean` was corrected in
  commit `598d92054f8c94b7a30da527c987786fe952ca20`; it is included in the user's subsequent
  green build.


- **WP3 root-index recovery (build-confirmed):** `weightedTopSquareRootState_rootLoopIndex`
  identifies the active square-root state with its emitted root-loop index using the
  minimality of `rootLoopStopA1`.


- WP3 is packaged in `WeightedTopRunBridgeWide.lean`:
  `weightedTopSquareRootState_rootLoopIndex` uses the active-state bounds directly, and
  `weightedTopSquareRootState_activeNode_eq_rootLoop` identifies the exact Farey rectangle built
  by `weightedTopStepExact` with the concrete `mkRoot a2 ...` node. The aggregate module imports
  `WeightedTopRunBridgeWide`; the user has confirmed the build.


- **WP1(a) head curvature (build-confirmed):** the following older notes about the right-child
  case are superseded by the analytic `5/12` proof described below. `WeightedHeadCurvature.lean`
  now covers the wide root, left-child head, left-child of a right parent, and right-of-right head;
  the final case uses `right_block_kappa_band` and `right_child_B`. The weighted entry interfaces
  accept the weaker `5/12` constant, so no `2/5` upgrade is required for that case.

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
  supply the entry, HKA, and box fields of `WeightedRunSpineData` for arbitrary paired wide
  contexts. `SurvLeftEntryWide.lean` and `SurvRightEntryWide.lean` construct shifted source
  spines with exact `4/5` depth and `39/250` K bounds, but they require endpoint smallness
  `m(M) ≤ c t` and `D(M) ≤ 9 c t, with `c ≤ 1/10000`. Arbitrary `LCtxWideBoxG` /
  `RCtxWideG` contexts do not include these endpoint inequalities. The new `5/12` HKA API
  removes the stricter parent-curvature requirement, but still needs the small initial axis,
  product lower bound, and opposite-axis initial cube bound.

  **Box subproblem narrowed (ChatGPT, commit `9967774`, pending build):**
  `WeightedRunSpinePaths` now retains sibling nodes, branch weights, step equations, and the
  interior-wide conditions. `weightedRunSpinePaths_boxFamilies` derives every
  `leftBoxes` / `rightBoxes` field from the two head boxes, the current node invariant, and
  the existing wide-head lineage lemmas. The right-spine head box is automatic (root box or
  free left-child box). For a non-root left-spine head, the sole extra input is `BoxAt` at
  its parent; `boxAt'_right_child` then gives the required head `BoxAt'`. Thus the generic
  box fields are no longer a separate open proof: they reduce to this one ancestor-parent box
  input. What remains is to derive that parent box and the HKA entry-crossing data from the
  recursive tree ancestry, then assemble the provider. WP2 still has the selected
  outside-corner inequalities; WP3 is implemented and build-confirmed.

- **Build-fix pass (Claude, build-confirmed):** `WeightedRunCorrectness.lean` hκ now `5/12` in the three
  `weightedRunCertificate_branch_from_parent*` wrappers (matches the Tangent theorems). In `WeightedHeadCurvature.lean`
  the failing `rightHeadCurv_arith` was removed; `right_head_curvature_of_right_parent` now uses the new
  `WeightedRightBlockBand.lean` (`right_block_kappa_band`, block inequality for `270 q ≤ D`, via the rationalization
  `E·Q = 3p − q − K`) plus `right_child_B`, so `hBig` is only used for `n ≥ 10⁶`. Also fixed: `hg` needs
  `eps1 + (if FireCol then 1 else 0)`, `hn` ordering, `right_child_B` `q·` factor and Nat cast.

- WP1 survival-HKA curvature alignment (ChatGPT, commit `b759d15`, build-confirmed):
  `SurvSpineHKA.lean` adds `left_hKA_entry_cross_survival_five_twelfths` and
  `right_hKA_entry_cross_survival_five_twelfths`. They preserve the exact (4/5) depth
  output and the entry bounds (small initial p/q, product at least 50, opposite initial cube
  at most (25n/144)), while weakening every parent-curvature requirement to
  (D_j le (5/12)\sqrt{n/D_j}). Cubing gives the (25/144) coefficient accepted by
  `hK_core`. Older stronger lemmas remain unchanged. These declarations were included in the user's subsequent green build.

- **Box infrastructure:** `Box2''` is asymmetric in the required way:
  `Kind.left` supplies `BoxAt'`, and `Kind.right` supplies `BoxAt`.
  `box2''_post_wide` and `treeSpan3_ind_wide` prove these along the recursion tree.
  The newer `weightedRunSpinePaths_boxFamilies` adapter converts the head and interior
  lineage facts to the precise per-spine post-strip box fields; commits `9967774` /
  `3c21757` additionally transport the non-root left-head parent box through recursion.

- Latest confirmed build: the user confirmed `lake build` green on the latest pre-`3925a87` main
  state (2026-12-02). This includes the paired paths, enriched source-spine boxes, parent-box
  inheritance through recursive restarts, (5/12) geometry/HKA compatibility, and exact (4/5)
  depth estimates. The curvature adapters in `3925a87` are pending build confirmation. No general
  `WeightedRunSpineData` provider exists. WP3 is complete; WP2 remains conditional on selected
  outside-corner inequalities.

- **Source-spine box-family packaging (ChatGPT, commits `9967774` and `3c21757`, pending build):**
  `WeightedRunSpinePaths` now preserves the context sibling arrays, branch weights, step
  equations, and interior-wide facts, plus the fact that its selected endpoint index is the
  path length. The new `weightedRunSpinePaths_boxFamilies` theorem proves both post-strip box
  families from the current `WeightedRunInvariant` and the enriched left-head parent-box data. It
  handles root heads using `weightedRunNodeData_of_rootDataWide`, non-root right-child heads
  using `boxAt'_right_child`, non-root left-child heads using the free `boxAt_left_child`
  theorem, and every interior path node using `leftHead_g_wide` / `rightHead_gw_wide`.
  This is a box-layer adapter, not yet the universal provider. Commit `3c21757` removes
  the helper's external parent-box premise by introducing `LeftHeadWideBoxG` /
  `LCtxWideBoxG`: a non-root left-spine head now carries its parent's post-strip `BoxAt`.
  A new certificate-induction variant, `weightedRunCertificate_of_spineDataWideBoxG`,
  transports this proof down the tree. When restarting the left context at a branch's right
  child, it obtains the required parent box directly from the current node invariant. The
  matching root wrapper is `weightedRunCertificate_of_rootDataWide_boxSpineData`. This
  fully packages the box inheritance mechanism, conditional only on the still-missing
  quantitative `WeightedRunNodeData` provider. The additions in `3c21757` await the user's
  next build.

- **Parent-box inheritance through recursive restarts (ChatGPT, commit `3c21757`, pending build):**
  The non-root left-head box premise is now carried in `LeftHeadWideBoxG` and
  `LCtxWideBoxG`. The new `weightedRunCertificate_of_spineDataWideBoxG` induction keeps this
  evidence when extending a left context and, at each branch, constructs the right child's new
  left-head context with `BoxAt n (postStrip n parent)` obtained from the current node's
  `WeightedRunInvariant.hBox`. The paired path extractor now accepts the enriched context,
  and `weightedRunSpinePaths_boxFamilies` no longer has an external parent-box argument.
  The corresponding root wrapper is `weightedRunCertificate_of_rootDataWide_boxSpineData`.
  This closes the box-inheritance subproblem at the recursion-framework level; it does not
  resolve the small-axis/product/cube inputs needed for the K/depth estimates.



- **Spine-local curvature refinement (ChatGPT, commit `3925a87`, pending build):**
  `WeightedTopRunBridgeWide.lean` now derives 2/5 curvature at every non-head interior
  node of a left source spine directly from `left_child_curvature_of_branch`. It also
  derives 2/5 curvature at a positive-length right-spine head (root or left-child head).
  For each non-head interior node of a right source spine it exposes a 5/12 adapter using
  `right_parent_curvature_of_wide_child`; the only exposed wide-child input is
  `11 ≤ sibling.w ∨ 11 ≤ nextRightChild.h`. The latter alternative is already supplied
  at strictly interior edges by the path's `rightWide` field; the final edge remains a
  boundary obligation. Thus the distributed parent-curvature estimates are now reduced
  to the left head and right terminal-edge cases, rather than being an undifferentiated
  all-indices obligation. This does not yet produce the HKA small-axis, product, or
  opposite-axis cube inputs.


- **Spine boundary curvature refinement (ChatGPT, commit `1aa73c4`, pending build):**
  `weightedRunSpinePaths_leftHeadCurvature_of_twoSteps` handles a left-spine head
  whenever it is a root, or its first left child is an interior-wide node (path length
  at least two). The root case uses `rootDataWide_curvature`; the non-root case uses
  `left_head_curvature_of_right_parent`. The new
  `weightedRunSpinePaths_rightInteriorCurvature_of_lastWide` packages the interior
  right-spine curvature adapter so its only extra hypothesis is the final-edge
  disjunction: the last left sibling has width at least 11, or the endpoint has height
  at least 11. Earlier right edges get the wide right child from `rightWide).
  The two unresolved curvature boundaries are now sharply exposed: a non-root
  left-spine head with a single (possibly narrow) left-child edge, and the final
  right-spine edge when neither side of the disjunction is known. The HKA scale,
  entry-product, and opposite-axis cube hypotheses remain separate open obligations.


- **Compiler repair pass (ChatGPT, commits `35bc7b4`, `2bd1d4c`, `c8064a8`, pending rebuild):**
  The user's diagnostics identified stale `LeftHeadWideG` types in the enriched path extractor,
  a missing close parenthesis in the right box-family conclusion, unreduced
  `(j - 1) + 1` indices in both spine-curvature adapters, and two missing head-data facts
  (positivity of a right-spine parent's `p), and `OffInv)/positive-`p` at a non-root left head).
  The path extractor now carries `LeftHeadWideBoxG` consistently; the parent indices are
  normalized; right-spine parent-`p` positivity uses the established monotonicity lemma
  `right_p_ge`; and left-head invariant/positivity are obtained from `step_branch_inv`
  and `step_branch_F`. This is a source-level correction only; no local build or CI run has
  verified it yet.


- **Heartbeat refactor (ChatGPT, commit 854bda9, build-confirmed by the user):** the user's next build
  reached `weightedRunSpinePaths_boxFamilies` but timed out while constructing the root-head
  post-strip boxes. The root branch had projected `spines.leftBoxes` / `spines.rightBoxes` from
  `weightedRunNodeData_of_rootDataWide`, which forced Lean to normalize the full noncomputable
  node-data constructor (including unrelated entry and HKA fields) merely to obtain a box.
  The adapter now uses a small private `rootDataWide_postStrip_boxFamilies` lemma that
  unpacks `RootDataWide` and calls `root_boxAt'` / `root_boxAt` directly, then transports
  just those fields through `weightedBoxAt'_postStrip` / `weightedBoxAt_postStrip`.
  Both root-head projections now use this minimal helper. No heartbeat setting was raised.
  The user confirmed lake build green after this refactor.


- **Branch-endpoint curvature adapters (ChatGPT, commit eee9e07, pending rebuild):**
  Added a small wrapper around the already-used branch-dimension calculation: if the current
  endpoint itself branches, then its original width and height are both at least 11. This closes
  two boundary inputs in the curvature layer for the branch case:
  (a) a one-edge left source path now gets the head's wide-left-child hypothesis from the
  endpoint's width, so its head curvature is available whenever the left path has positive
  length (length at least two still uses the existing interior-wide argument);
  (b) a branching endpoint supplies the height alternative for the final right-spine edge, so
  the right-interior curvature adapter no longer needs an external final-edge hypothesis in
  that case. The adapters are conditional on step n 10 N being a branch. They do not solve
  the corresponding leaf-endpoint cases or the zero-length non-root left-head curvature case,
  and they do not yet provide the small-axis/product/cube hypotheses for HKA.
  This commit is source-level only until the user's next build.

- **Declaration-order repair (ChatGPT, commit `a11529a`, pending rebuild):**
  The user's compiler diagnostic showed that
  `weightedRunSpinePaths_rightInteriorCurvature_of_endpointBranch` called
  `weightedRunSpinePaths_rightInteriorCurvature_of_lastWide` before the latter theorem was
  declared. Lean does not permit this forward reference. The existing `..._of_lastWide`
  declaration has been moved, unchanged, before its caller. This is only a declaration-order
  fix; it changes no proof assumptions or heartbeat limits and still needs the user's rebuild.

- **Build confirmation (user, 2026-12-02):** the user reports `lake build` is green
  after commit `a11529a`. This confirms the branch-endpoint adapters from `eee9e07`
  and the declaration-order move from `a11529a` compile together.

- **WP2 corner coordinates (Claude, `WeightedTailCorners.lean`, build-confirmed 2026-12-02):**
  `mkRoot_H_xy` writes a root's hyperbola form as `y·x` with `y = T−S`, `x = (s+1)S − sT`.
  `rootLoop_topLeft_H` / `rootLoop_bottomRight_H` give the pre-strip corners
  `H(1,h) = (X₅+1)(Y₅−s)` and `H(w,1) = (X₂−1)(Y₂+s+1)`
  (`X₂ = ⌊√(n/s)⌋`, `Y₂ = ⌊n/X₂⌋`, `X₅ = ⌊√(n/(s+1))⌋+1`, `Y₅ = ⌊n/X₅⌋`).
  `mkRoot_H_xy_colShift` / `_rowShift` record the strip shifts
  `(x,y) ↦ (x−s, y+1)` (column) and `(x,y) ↦ (x+s+1, y−1)` (row).
  The top row of a root is the lattice line `P₅ + k(−s,1)`, `k = 1..w`, `P₅ = (Y₅, X₅)`,
  so `H(k,h) = f(k) := (Y₅ − ks)(X₅ + k)` (concave in `k`, `f(0) ≤ n`).

- **WP2 exact remaining statements (numerically checked on every emitted tail root,
  n ∈ {10¹²+3, 10¹⁵+11, 3·10¹⁶+1}, ≈ 4·10⁵ roots, no counterexample):**
  The `.empty` certificate needs no corner facts, so only roots whose step is `.terminal`
  (post-strip `w, h > 0`) matter. On those:
  (T1) post-strip `w ≤ 10`, so `hUOutside` is vacuous;
  (T2) `X₂ − X₅ ≥ 2`;
  (T3) if the column strip fires (`f(1) ≤ n`) then `f(2) > n`; if it does not fire, `f(1) > n`
       is the strip test itself (`weightedPostStrip_topOutside_of_noColumnStrip`).
  WARNING: (T3) is false without the non-empty hypothesis — about half of all emitted tail
  roots have `f(1) ≤ n` and `f(2) ≤ n`, but every one of them is `.empty` (pre-strip
  `w = 0`/`h = 0`, or the row strip empties `h`). So the proof must use non-emptiness
  (via `X₂ − X₅ ≥ 2`), not a uniform estimate. Suggested route: rewrite
  `rootLoop_tail_weightedRunCertificate_of_outsideCorners` so its corner inputs are
  needed only in the `.terminal` branch, then prove T1–T3 from the floor
  definitions of `X₂, Y₂, X₅, Y₅` and the tail range `t/11 < s+1 ≤ rootLoopLastRoot+1`.

- **Build confirmation (user, 2026-12-02):** the user reports `lake build` is green after
  commits `cc41252` and `a624b13`. This confirms the endpoint-wide factoring and the fallback
  endpoint dimension/curvature adapters. The terminal-endpoint and HKA obligations below remain
  open.

- **Selected-side leaf certificates (ChatGPT, commits `adbccdb` and `056b7b8`, pending rebuild):**
  Split the post-strip corner proof into
  `weightedRun_postStripTopCorner_of_leftSpine` and
  `weightedRun_postStripRightCorner_of_rightSpine`. The new
  `weightedRunCertificate_terminal_of_selectedSpines` requires left-spine HKA data only
  when the terminal choice is columns (`postStrip.w ≤ C)`, and right-spine HKA data only
  when it is rows. The fallback counterpart selects the left spine when
  `postStrip.w ≤ postStrip.h`, otherwise the right spine. The existing
  `weightedRunCertificate_leaf_of_nodeData` now calls these constructors.
  This is an interface improvement: `WeightedRunSpineData` still stores both HKA bounds,
  so the universal provider has not yet been weakened to exploit this conditional requirement.
  The branch constructor still needs both source-spine bounds. No new endpoint-smallness theorem
  is claimed. Rebuild pending.
- **WP2 terminal-only wrapper (Claude, `WeightedTailTerminal.lean`, build-confirmed 2026-12-02):**
  `rootLoop_tail_weightedRunCertificate_of_terminalCorners` / `..._weightedRun_eq_regionSpec_of_terminalCorners`
  need the corner facts only when `step n 10 N = .leaf .terminal k`; `postStrip_pos_of_step_terminal`.

- **WP2 (T3) integer core (Claude, `WeightedTailTopLeftArith.lean`, pending build):**
  `tl_shifted_corner_outside` proves `n < (Y5−2s)(a+2)` (the post-strip top-left corner when the
  column strip fires) from the floor facts, `h ≥ 1`, `w ≥ 2`, and the row-strip fact at `h = 1`.
  Key identities: `w = d − h` (`d = X₂ − X₅`), `f(2) − n = 2X − ρ` with `X = Y5 − sa − 2s`,
  `ρ = n − aY5`. Cases `a ≤ 8s+2`, `a ≥ 8s+5`, `a = 8s+4`, `a = 8s+3`. Brute-forced on 2.4·10⁶
  integer tuples with free `a, b`, no counterexample.
  Remaining for T3: instantiate with `a = X₅`, `b = X₂` (floor facts from `Nat.sqrt`/`Nat.div`), and
  translate "post-strip non-empty + column strip fired" into `h ≥ 1`, `w ≥ 2`, row fact via
  `rootLoop_topLeft_H`, `rootLoop_bottomRight_H` and the strip definitions.
  Remaining for T1: `hUOutside` (`10 < post w`) — either prove post `w ≤ 10` (heuristically
  `w ≈ d/2`, `d ≤ 20`, so this is tight) or prove the bottom-right analogue
  `(Y2+2(s+1))(b−2) > n` by the mirror-image argument.

- **Outcome-sensitive branch certificates (ChatGPT, commits `bf679c9` and `e103e75`, pending rebuild):**
  Added `weightedRunCertificate_branch_of_selectedSpines`. It inspects the actual two strip
  tests at the parent. If the first (row) strip does not fire, it uses
  `weightedRegionSpec_branch_eq_children_of_leftSpine`, needing only left HKA. If the row strip
  fires but the subsequent column strip does not, it uses
  `weightedRegionSpec_branch_eq_children_of_rightSpine`, needing only right HKA. If both strips
  fire, it uses the existing two-spine geometry theorem and needs both sides. The general
  `weightedRunCertificate_branch_of_nodeData` now delegates to this selected-side constructor.
  This removes unnecessary HKA dependencies from the local branch certificate interface, but
  `WeightedRunSpineData` still stores both sides unconditionally, so it does not yet complete the
  descendant provider. No endpoint-smallness or new curvature estimate has been proved here.
  Rebuild pending.

- **Build confirmation (user, 2026-12-02):** the user reports `lake build` is green after
  commits `adbccdb`, `056b7b8`, `bf679c9`, and `e103e75`. The selected-side terminal,
  fallback, and branch certificate paths and their wiring into `WeightedRunNodeData`
  constructors compile. The universal data provider is still open.
- **WP2 (T3) integer core build-confirmed (user, 2026-12-02).**
- **WP2 (T1) mirror integer core (Claude, `WeightedTailBottomRightArith.lean`, pending build):**
  `br_shifted_corner_outside` proves `n < (Y2+2(s+1))(b−2)` (post-strip bottom-right corner
  when the row strip fires) from floor facts, `s ≤ b`, `h ≥ 2`, `w ≥ 1`. Cases `b ≤ 8s+8`
  (via `d ≥ 3`, `Y5 < (s+1)a`) and `b ≥ 8s+9` (via `Y2 ≤ sb+2s`); no gap. This replaces the
  need to prove post-strip `w ≤ 10`: `hUOutside` follows from the corner directly.
  Remaining WP2: node-level instantiation of both integer dispatchers
  (`a = X₅`, `b = X₂`, strip-fire cases ↔ `f(1)`, `g(1)`), then call
  `rootLoop_tail_weightedRunCertificate_of_terminalCorners`.

- **Inherited mixed-boundary certificate route (ChatGPT, commits `300ab2f`,
  `3ca416d`, `25db3ce`, `d7ed8d9`, `914c8a0`, `5f7b8bd`,
  `b2444fc`, and `3bed2a9`; pending rebuild):** Added
  `weightedLeftChild_rightmostColumnOutside`, which excludes the last interior
  column of a left child using only `Vfloor(u4)=v4`; this does not require the
  strict adjacent-floor drop `v5 < v4). Added mixed terminal/fallback certificate
  constructors accepting either an inside corner or a full outside edge on each
  side, and a branch-cover propagation theorem that gives the left child a full
  top edge plus its inside right corner, while giving the right child both full
  outside edges. Added a leaf constructor from inherited mixed boundaries.
  In `WeightedTopRunBridgeWide.lean`, added a wide-endpoint invariant builder
  from the two source contexts using only the lineage `g≤0` and `g_w≤0`
  estimates, and a fallback-leaf adapter that avoids descendant HKA data.
  **This is partial progress, not yet the universal provider:** the recursive
  induction has not yet been rewritten to transport the parent mixed-boundary
  package into its children, and terminal/branch leaves still need corresponding
  adapters. No proof of the remaining HKA endpoint estimates is claimed.

- **Compiler feedback / correction (user + ChatGPT, commit `a23ff1b`, 2026-12-02):**
  The user reported missing `terminalMixed` and `fallbackMixed` alternatives in
  `weightedRunCertificate_mono`. Both cases have now been added, preserving the
  same inherited boundary witnesses while increasing fuel. The corresponding
  `weightedRun_eq_regionSpec_of_certificate` induction already has cases for
  both constructors. Rebuild pending; the prior green build predates the mixed
  boundary additions and does not cover them.

- **Wide-endpoint compiler repair (ChatGPT, commit `1599cc3`, pending rebuild):**
  The user reported three clusters of type errors in
  `WeightedTopRunBridgeWide.lean`. Restored the small root-only
  `rootDataWide_postStrip_boxFamilies` projection, deriving both root boxes
  directly with `root_boxAt` / `root_boxAt'` and transporting only those
  fields through `postStrip`; this avoids unfolding full root node data.
  The left-head curvature call now converts
  `LeftHeadWideBoxG → LeftHeadWideG → LeftHeadWide`, matching the imported
  `leftHead_g_wide` signature. The endpoint box-family outputs are rewritten
  along the two endpoint equalities before being transported back to `N`.
  Finally, the fallback adapter now packages its witness as
  `LeafKind.fallback r` for the generic inherited-boundary leaf constructor.
  The duplicate-namespace messages were warnings only and were not changed.
  No build confirmation yet.

- **Endpoint-equality ordering repair (ChatGPT, commit `b5aec27`, pending rebuild):**
  The user's rebuild found that the endpoint box transport used `hLeftEnd` /
  `hRightEnd` before those local equalities had been introduced in
  `weightedRunInvariant_of_ctxWideG_of_wideEndpoint`. Added both equalities
  immediately after extracting the spine invariant core, using the stored
  endpoint-index equalities and `leftNode_eq` / `rightNode_eq`. The
  subsequent simplifications of the two post-strip box-family endpoints can
  now rewrite to `N). No mathematical assumptions or proof obligations were
  changed. Rebuild pending.

- **Build confirmation (user, 2026-12-02):** the user reports `lake build`
  green after commits `1599cc3`, `fadf12c`, and the endpoint-ordering repair
  `b5aec27` (roadmap commit `c204b8f`). This confirms the root-only post-strip
  box projection, the two-step left-head coercion, rewriting endpoint box
  families through the stored path equalities, and the inherited-boundary
  fallback adapter's `LeafKind.fallback` packaging. The inherited mixed-boundary
  route is now build-confirmed through these adapters; it remains to thread
  parent-propagated boundary evidence through the recursive certificate
  induction and close the terminal/branch cases without the universal HKA
  provider.

- **Wide-bridge namespace cleanup (ChatGPT, commit `cbcc169`, pending rebuild):**
  Removed the accidental second `namespace DirichletDivisor / namespace Sladkey`
  opening in `WeightedTopRunBridgeWide.lean`, so the root-tail and later
  source-spine declarations now live in the intended
  `DirichletDivisor.Sladkey` namespace. Removed the duplicate private
  `rootDataWide_postStrip_boxFamilies` proof and reused the earlier minimal
  root-box projection. This also addresses the duplicate-namespace linter
  warnings previously reported around the root-tail and WP3 declarations.
  No theorem assumptions or proof content were changed; rebuild pending.

- **Build confirmation (user, 2026-12-02):** `lake build` is green after `cbcc169`. The wide-bridge namespace consolidation and root-box helper deduplication are confirmed. The universal `WeightedRunNodeData` provider remains the WP1 blocker; the next work is to thread inherited mixed boundaries through recursion and separate leaf certification from branch geometry.

- **WP2 shifted root-corner coordinate identities (ChatGPT, commit `fbde7ea`, pending rebuild):**
  Added `rootLoop_topLeft_H_shifted` and
  `rootLoop_bottomRight_H_shifted` in `WeightedTailCorners.lean`. These
  identify the two shifted points used by the integer dispatchers:
  `H(2,h) = (Y5-2s)(sqrt(n/(s+1))+3)` and
  `H(w,2) = (Y2+2(s+1))(X2-2)`. The existing lemmas record only the
  unshifted pre-strip corners `H(1,h)` and `H(w,1)`; the new identities
  isolate the root-coordinate algebra needed before proving the two
  post-strip transports and instantiating T1/T3. This is a helper layer only;
  no emitted-tail outside-corner theorem is claimed yet.

- **WP2 strip-coordinate transport (ChatGPT, commits `a861c4e` and `306a294`, pending rebuild):**
  In `WeightedTangentGeometry.lean`, exposed the row and column hyperbola
  shift identities and added two post-strip corner transports. When the column
  strip fires, the post-strip top-left corner equals the original node's
  `H(2,h)); when the row strip fires, the post-strip bottom-right corner equals
  the original node's `H(w,2)). These connect the existing T3/T1 shifted root
  identities from `WeightedTailCorners.lean` to the recursion's actual
  `postStrip` operation. The common width equality was hoisted above the
  bottom-right case split after source review. Rebuild pending.

- **WP2 T1 build-status correction (user, 2026-12-02):** the user's green
  build after `cbcc169` includes `WeightedTailBottomRightArith.lean`, so its
  earlier "pending build" label is superseded. Both the T3 and T1 integer
  dispatchers are therefore build-confirmed; their emitted-root and post-strip
  instantiations remain to be proved.

### Post-strip corner transport repair (pending rebuild)

- Commit `629e24b` fixes the four reported `WeightedTangentGeometry.lean`
  errors. In the column-strip branch, the known column-fire condition is now
  supplied when reducing the second strip's unchanged height. In the
  no-row-strip branch, the unchanged height of `strip2` is made explicit
  before applying the shifted-`H` lemma. In the row-strip/column-strip
  branch, positivity is expressed directly as `strip1.w - 1 > 0`, so the
  width equation follows by arithmetic.
- This is a source-level repair only; the new commit has not yet been
  build-confirmed.

### Row-strip height arithmetic follow-up (pending rebuild)

- Commit `d1b39a5` moves the post-strip positivity fact ahead of the parent
  height identity, reduces it explicitly to `0 < N.h - 1`, and then proves
  the height increment with `Nat.sub_add_cancel`. This replaces the failed
  attempt to let `omega` see through the conditional `strip1` record.
- Build confirmation is still pending.

### Post-strip coordinate transport build-confirmed

- The user reports `lake build` is green after commit `d1b39a5`.
  Therefore the strip-shift and post-strip corner-transport lemmas in
  `WeightedTangentGeometry.lean`, including the row-strip height arithmetic
  repair, are now build-confirmed.
- WP2 can proceed from the emitted-root corner identities to the concrete
  terminal outside-corner obligations.

### WP2 emitted-tail certificate complete (user build-confirmed, 2026-12-02)

- The user reports `lake build` green after `d1b39a5`. The aggregate
  `DirichletDivisor.lean` imports `WeightedTailNodeCorners`, so this build
  includes the emitted-root instantiations: terminal-only top-left and
  bottom-right outside-corner proofs, their T3/T1 arithmetic dispatch, and
  `rootLoop_tail_weightedRunCertificate` / exactness for every emitted
  tail root. The just-added shifted-coordinate transport layer is also
  build-confirmed, although the existing tail instantiation uses equivalent
  established strip bookkeeping.
- WP2 is now closed. Work returns to WP1: eliminate the universal
  `WeightedRunNodeData` provider gap by propagating inherited boundary data
  through the recursive certificate construction.

### WP1 branch-endpoint geometry package added (pending rebuild)

- Source commit `7ab2e00` adds
  `weightedRunSpinePaths_branchEndpointGeometry` in
  `WeightedTopRunBridgeWide.lean`. Given the two wide-context spine paths
  and a genuine branch endpoint, it packages the post-strip left/right box
  families and proves the `5/12)-curvature bound at every strict parent
  index on both paths. The left head and interior use the existing stronger
  `2/5) estimates; the right head and interior use their respective
  `2/5)/`5/12) results.
- This isolates the complete branch-parent curvature input for
  `left_hKA_entry_cross_survival_five_twelfths` and its right-spine mirror.
  It does not yet construct the HKA entry estimates or the universal
  `WeightedRunNodeData` provider. Build confirmation is pending.

### WP1 branch-endpoint geometry build-confirmed (2026-12-02)

- The user reports `lake build` green after source commit `7ab2e00`.
  Therefore `weightedRunSpinePaths_branchEndpointGeometry` is
  build-confirmed: both post-strip box families and the strict-parent
  `5/12)-curvature bounds on the two source spines compile at genuine
  branch endpoints.
- Next: turn this geometric package plus the existing root/right-child entry
  estimates into quantitative HKA survival data for branch endpoints. The
  remaining issue is the head-entry route for a left source spine whose
  head is a non-root right child, and the corresponding right-spine case.

### WP1 conditional branch-endpoint HKA assembler added (pending rebuild)

- Source commit `8d18d11` adds
  `weightedRunSpinePaths_branchEndpointHKA` to
  `WeightedTopRunBridgeWide.lean`, importing `SurvSpineHKA` explicitly.
  It combines the branch-endpoint boxes/curvature package with the two
  five-twelfths entry-cross survival theorems, yielding all four K/depth
  fields across both spines.
- The assembler isolates the remaining head-entry inputs: small initial
  left (p) / right (q), the two initial product lower bounds (pq≥50),
  and the two initial opposite-coordinate cube bounds. The cube bounds are
  automatic from the strict-parent curvature package whenever a path has
  positive length; the zero-length endpoint still needs a direct head
  estimate. The small-coordinate and product bounds remain the substantive
  open entry problem.
- The new assembler is pending the user's next build confirmation.

- Follow-up source commit `70bb1c0` refines the conditional HKA assembler:
  the opposite-coordinate cube estimate at a spine head is now derived
  automatically from the strict-parent curvature bound whenever that spine
  has positive length. Only a zero-length spine needs the corresponding
  head-cube estimate as an explicit premise. The source changes remain
  pending build confirmation.

### WP1 strip-sensitive branch-certificate interface added (pending rebuild)

- Source commit `7373bf9` narrows
  `weightedRunCertificate_branch_of_selectedSpines` in
  `WeightedRunCorrectness.lean`: left-spine HKA is now requested only when
  the second (column) strip fires; right-spine HKA remains requested only
  when the first (row) strip fires.
- In the case where neither strip fires, the constructor now obtains both
  post-strip corner exclusions directly from
  `weightedPostStrip_topOutside_of_noColumnStrip` and
  `weightedPostStrip_rightOutside_of_noRowStrip`, then uses the existing
  shifted-tangent partition theorem. This removes a needless HKA dependency
  in the no-strip/no-strip branch without changing the certificate's
  correctness statement.
- This is an interface/branch-case reduction, not yet a resolution of the
  universal `WeightedRunNodeData` provider. The commit is pending rebuild.

### Fix for user-reported build errors in the no-strip branch (pending rebuild)

- User reported two errors in source commit `7373bf9`, both in
  `weightedRunCertificate_branch_of_selectedSpines`.
- Source commit `fcc5a25` fixes them:
  - supply the existing invariant's explicit width fact
    `Nat.succ_le_of_lt hInv.hw` to the no-row-strip edge theorem, instead
    of asking `omega` to recover the original width from post-strip split
    coordinates;
  - rename the local geometric right-edge proof to `hRightEdge`, avoiding
    shadowing the recursive right-child certificate `hRight`.
- The latest source commit is `fcc5a25`; rebuild status is pending.


### Weighted branch-endpoint HKA signature syntax repair (pending rebuild)

- The user's rebuild reported a parser error at line 1519 of
  `WeightedTopRunBridgeWide.lean`: Lean encountered the theorem's `:= by`
  while still parsing the final right-spine depth-bound proposition.
- Source commit `e797dd4` adds the missing closing parenthesis around that
  final `∀ j` conjunct. This is a syntax-only correction; the theorem
  statement's intended proposition and its proof are unchanged.
- The repair is pushed, but the build has not yet been confirmed.


### Latest syntax/build confirmation (user, 2026-12-02)

- The user reported the parser error at line 1519 of
  `WeightedTopRunBridgeWide.lean` (`unexpected token ':='`) and now confirms
  `lake build` is green. Source commit `e797dd4` supplies the missing
  closing parenthesis around the final right-spine depth-bound conjunct in
  `weightedRunSpinePaths_branchEndpointHKA`.
- The same green build also confirms the earlier no-strip constructor repair
  from `fcc5a25`: explicitly use `Nat.succ_le_of_lt hInv.hw` for the
  no-row-strip right-edge lemma and avoid shadowing the right-child
  certificate with the local edge proof.
- Current WP1 state: paired wide-context paths retain a `LeftHeadWideBoxG`
  ancestor box, both post-strip box families are packaged, and branch-endpoint
  strict-parent curvature is available. The conditional HKA assembler has
  the 39/250 K and 4/5 depth estimates at all indices once the head-entry
  inequalities are supplied. The universal non-root `WeightedRunNodeData`
  provider is still not implemented; proceed by deriving those head-entry
  bounds from context ancestry, not by adding them as unconditional
  assumptions to the provider.


### WP1 selected-side branch HKA split (pending rebuild, 2026-12-02)

- Source commit `87c4bcb` adds two independently callable helpers in
  `WeightedTopRunBridgeWide.lean`:
  `weightedRunSpinePaths_branchEndpointLeftHKA` and
  `weightedRunSpinePaths_branchEndpointRightHKA`.
  Each constructs only its own spine's K/depth estimates from that side's
  head-entry bounds and the already-proved branch-endpoint geometry.
- The existing two-sided `weightedRunSpinePaths_branchEndpointHKA` is now a
  thin composition of these two helpers. This matches the strip-sensitive
  certificate interface: a column strip consumes the left-spine estimate,
  a row strip consumes the right-spine estimate, and no-strip branches
  consume neither.
- This is an API/assembly improvement, not a proof of the active-side entry
  bounds and not the universal descendant provider. The unresolved inputs
  remain the active head's small coordinate and product lower bound (plus
  the opposite-coordinate cube bound only at a zero-length path). Root heads
  must use the root-specific wide-start estimates rather than assume the
  non-root two-generation product bound.
- Build status for `87c4bcb`: pending user rebuild.


### WP1 selected-side branch HKA split build-confirmed (user, 2026-12-03)

- The user confirms `lake build` is green after source commit `87c4bcb`.
  The independently callable
  `weightedRunSpinePaths_branchEndpointLeftHKA` and
  `weightedRunSpinePaths_branchEndpointRightHKA` helpers compile, and
  `weightedRunSpinePaths_branchEndpointHKA` is now only their composition.
- This confirms the selected-side HKA assembly layer is sound: a column-strip
  branch can request only the left estimates, a row-strip branch only the
  right estimates, and the no-strip branch requests neither.
- The universal `WeightedRunNodeData` provider remains open. In particular,
  the helpers still require the active spine head's small coordinate and
  product lower bound; root heads use the separate root-wide route. The
  provider must derive these facts from the actual context ancestry or supply
  inherited geometric boundary data through recursion. No unconditional
  descendant-provider theorem is claimed by this build.


### WP1 dual-depth curvature closure added (pending rebuild, 2026-12-03)

- Source commit `eaa307e` adds
  `weightedRunNodeCurvature_of_strongLeftK_and_dualDepth` to
  `WeightedTopRunBridgeWide.lean`. Given a completed
  `WeightedRunNodeData), its left and right endpoint depth inequalities,
  and the stronger `39/250` K-bound on the left coordinate, the theorem
  derives the node's `5/12) Farey-denominator curvature bound.
- The arithmetic is explicit: each depth inequality gives
  `p ≤ t/5` and `q ≤ t/5`; the strong K-bound gives
  `K ≤ 11t/100`; hence `D = p+q+K ≤ 51t/100`, which is stronger than
  the `5/12)-curvature threshold.
- Follow-up source commit `6007c0d` supplies `hk_of_cube`'s explicit
  nonnegativity argument for the constant `5/12). The pair
  `eaa307e`/`6007c0d` is pending user rebuild.
- This is a downstream closure lemma, not a solution to the initial-entry
  circularity: it applies after both depth bounds and one strong K-bound
  have already been obtained. The provider still needs an ancestry-based
  way to establish the active spine head's small-coordinate/product inputs,
  and a route for cases where the opposite-side HKA is not available.

- Follow-up source commit `f963e26` makes the fourth- and third-power
  monotonicity steps explicit via `mul_self_lt_mul_self`, avoiding reliance
  on a strict-power monotonicity lemma's exponent argument. Build status for
  `eaa307e`, `6007c0d`, and `f963e26` remains pending.


### WP1 curvature-closure compiler repair (pending rebuild, 2026-12-03)

- The user's rebuild reported three type mismatches in
  `WeightedTopRunBridgeWide.lean` inside
  `weightedRunNodeCurvature_of_strongLeftK_and_dualDepth`:
  `mul_self_lt_mul_self` produces multiplication-form inequalities, while
  the subsequent steps expected powers; and `hk_of_cube` expects the
  threshold in the form `(5/12)^2 * n), not the numerically equal
  `25/144 * n).
- Source commit `22e8e48` repairs the two square comparisons with explicit
  power-typed intermediates and `simpa [pow_two]`. It also converts the
  established `25/144 * n` cube bound to the exact `(5/12)^2 * n)
  shape before calling `hk_of_cube`.
- The deprecated `push_neg` and unused-`ht` messages were warnings only;
  they were not part of the reported failure and remain nonblocking.
  Build confirmation is pending. This repair changes no theorem assumptions
  or mathematical bounds.


### WP1 dual-depth curvature closure compiler repair build-confirmed (user, 2026-12-03)

- The user confirms `lake build` is green after source commit `22e8e48`.
  The explicit power-form square comparisons and the normalized
  `(5/12)^2 * n` argument to `hk_of_cube` therefore compile.
- The helper `weightedRunNodeCurvature_of_strongLeftK_and_dualDepth`
  is build-confirmed. Its mathematical role remains downstream: it closes
  curvature once dual depth and strong left-K data are present; it does not
  itself establish those head-entry hypotheses or resolve the universal
  `WeightedRunNodeData` provider.


### WP1 zero-length right-spine cube derived at branch endpoints (pending rebuild, 2026-12-03)

- Source commits `5bcf91c` and `2c2d66f` add
  `weightedRunSpinePaths_rightHeadPCube_of_branch`. When the right source
  spine has length zero and its endpoint is a genuine branch, its head is
  that endpoint. If the head is a root, `rootDataWide_curvature` supplies
  the required curvature. Otherwise the head is a left child of its recorded
  parent, and because the head itself branches,
  `left_child_curvature_of_branch` gives the standard (2/5) bound, which
  is strengthened to (5/12). The Farey inequality (ple D) then gives
  the required (p^3 le 25n/144).
- The new wrapper
  `weightedRunSpinePaths_branchEndpointRightHKA_of_branch` feeds this
  automatically derived cube into the existing right-side HKA assembler.
  Its remaining assumptions are the right-head small-(q) estimate and
  head product lower bound; neither is yet derived from arbitrary context
  ancestry.
- This removes one zero-length side condition for branch endpoints only.
  It does not cover terminal/fallback endpoints, does not resolve the
  symmetric left-head opposite-cube case, and does not close the universal
  `WeightedRunNodeData` provider. The source change is pending user rebuild.


- Follow-up source commit `46e648b` moves the convenience wrapper below
  the existing right-HKA assembler it invokes, preserving Lean's
  declaration-order requirement. The full source sequence
  (`5bcf91c`, `2c2d66f`, `46e648b`) is still pending the user's build.


### WP1 automatic right-head cube build-confirmed (user, 2026-12-03)

- The user confirms the source sequence `5bcf91c`, `2c2d66f`,
  and `46e648b` builds.
- The right-head curvature-to-cube helper and the wrapper that feeds it
  into the right endpoint HKA assembler are therefore compiler-confirmed.
  The remaining small-(q)/product entry assumptions are unchanged, and
  the symmetric left zero-length cube obligation remains open.


### WP1 left zero-length cube under a wide-descendant alternative (pending rebuild, 2026-12-03)

- Source commits `247e766` and `5844dc7` add
  `weightedRunSpinePaths_leftHeadQCube_of_branch_of_wideChild`. If the
  left-spine length is zero, its head is the endpoint (N). For a root,
  root curvature gives the opposite (q)-cube. For a non-root head, it is
  the right child of its recorded parent; if either the endpoint's left
  child has width at least 11 or its right child has height at least 11,
  `right_parent_curvature_of_wide_child` gives the required (5/12)
  curvature, hence (q^3 le 25n/144).
- The convenience constructor
  `weightedRunSpinePaths_branchEndpointLeftHKA_of_wideChild` obtains the
  endpoint's post-strip box from branch-endpoint geometry and discharges the
  zero-length cube side condition automatically. It still assumes the
  small-head-(p) and head-product bounds, as well as the endpoint branch's
  wide-child alternative.
- This does not yet settle the symmetric zero-length case when both
  (L.w le 10) and (R.h le 10), nor derive the small-head/product entry
  bounds from arbitrary contexts. The source revision is pending user build.


### WP1 left zero-length cube wide-child route build-confirmed (user, 2026-12-03)

- The user confirms that source commit `5844dc7` builds green. This includes
  the left-head zero-length opposite-coordinate cube lemma and the convenience
  wrapper that uses the branch endpoint's wide-child alternative.
- The helper gives the left-head cube bound when the endpoint's left child
  has width at least 11 or its right child has height at least 11. The narrow
  alternative (both relevant child dimensions at most 10) remains open.
- The left-head small-coordinate and head-product assumptions are still not
  derived from arbitrary paired wide contexts. Thus this is a local HKA-input
  improvement, not the universal `WeightedRunNodeData` provider.


### WP1 left-endpoint wide-child requirement restricted to zero-length spines (pending rebuild, 2026-12-03)

- Source commit `00fee04` refines
  `weightedRunSpinePaths_branchEndpointLeftHKA_of_wideChild`: the endpoint
  branch is now separated from a conditional child-width premise
  `P.leftLength = 0 → ...`.
- This matches the exact use-site distinction in
  `weightedRunSpinePaths_branchEndpointLeftHKA`: for positive left-spine
  length, branch-endpoint geometry supplies the opposite-coordinate cube
  bound directly, so no width condition on the endpoint's own children is
  needed. The wide-child alternative remains only for a zero-length left
  spine (and still does not settle that narrow-child case).
- Build status for this source revision is pending. This API refinement does
  not derive the head small-coordinate/product hypotheses or close WP1.


### WP1 narrow-child branch alternative reduced to leaf certificates (analysis, 2026-12-03)

- The source recursion identifies the narrow alternative exactly. In a branch,
  `L.w = u4` and `R.h = v5), with both positive. If `L.w ≤ 10`, then
  `step n 10 L` cannot be a branch or fallback (both outcomes force both
  original axes at least 11), so it is an empty or terminal leaf. Likewise,
  `R.h ≤ 10` forces the right child to be an empty or terminal leaf.
- Thus the still-open case `L.w ≤ 10 ∧ R.h ≤ 10` is not another hidden
  curvature case: it is a branch whose two selected children are already
  leaves. The recursive branch certificate still needs both child
  certificates. `weightedRunCertificate_leaf_of_inheritedBoundaries`
  provides the right leaf interface, but the missing construction is to
  propagate the two parent-split boundary alternatives to these child leaves.
- This analysis does not establish those inherited boundaries and does not
  change build status for pending source commit `00fee04`.


### WP1 zero-length-only wide-child interface build-confirmed (user, 2026-12-03)

- The user confirms source commit `00fee04` builds green. The
  `weightedRunSpinePaths_branchEndpointLeftHKA_of_wideChild` interface now
  asks for its endpoint wide-child alternative only under
  `P.leftLength = 0`; positive-length left spines use the endpoint geometry
  already available to derive the needed cube bound.
- The separate narrow-child analysis remains as recorded below: if both
  `L.w ≤ 10` and `R.h ≤ 10`, both recursive children are terminal/empty
  leaves, so the missing local task is inherited-boundary propagation to
  those leaf certificates. The universal provider remains open.


### WP1 direct leaf certificates from parent branch geometry (pending rebuild, 2026-12-03)

- Source commit `6c21768` adds
  `weightedRunInvariant_children_of_branch_contexts`. The extended left
  context proves the missing BoxAt' for the left child, while the extended
  right context proves the missing BoxAt for the right child. The other
  halves are the existing free-child box lemmas. This works even when the
  child endpoint itself is narrow.
- It also adds
  `weightedRunBranch_postStripMixedChildBoundaries_of_nodeData`, using the
  parent node's two spine certificates to obtain both parent corner
  exclusions and the existing branch/child geometry lemmas to transport all
  required edges through the children's own strips.
- The `weightedRunCertificate_of_spineDataWideBoxG` induction now uses
  `weightedRunCertificate_leaf_of_inheritedBoundaries` directly for either
  child whenever that child's step is a leaf; only branch children recurse
  through the universal `hData` provider. The root wrapper supplies the
  large-n premise needed for the context-lineage box lemmas.
- Build status is pending. No claim is made that the universal provider or
  final evaluator correctness theorem is complete.


### WP1 leaf-boundary induction compile-risk reduction (pending rebuild, 2026-12-03)

- Follow-up source commit `fd275dd` keeps the
  branch-width proof in the wide certificate induction on the already-used
  `step_branch_dims`, `postStrip_w_le`, and `postStrip_h_le` lemmas rather
  than introducing a dependency on a separate dimension lemma. This does not
  change the mathematical argument or theorem assumptions.
- The leaf-child invariant and mixed post-strip boundary construction from
  `6c21768` remain unchanged. Build status for the combined source revision
  is pending.


### WP1 conditional inherited-box route for branch children (pending rebuild, 2026-12-03)

- Source commit `f157ac3` corrects the leaf-child
  invariant adapter to require the endpoint direction that the wide-lineage
  lemmas actually consume. It now proves the left child invariant under
  `11 ≤ L.w` and the right child invariant under `11 ≤ R.h`; it does not
  infer either bound for a narrow terminal child.
- In the recursive certificate induction, a leaf with the corresponding
  wide direction uses the inherited mixed-boundary constructor. A narrow
  leaf falls back to the existing node-data provider. Branch children
  continue recursively as before.
- This is a genuine partial reduction, but the both-narrow-child leaf case
  remains with the universal provider. Build status for this revision is
  pending.


### WP1 wide-head conversion compiler repair (pending rebuild, 2026-12-03)

- The user's build of source commit `f157ac3` reported two argument-type
  mismatches in `weightedRunInvariant_children_of_branch_contexts`:
  the left helper was passed a `LeftHeadWideBoxG` where it expects
  `LeftHeadWideG`, and the right helper was passed a
  `RightHeadWideG` where it expects `RightHeadWide`.
- Source commit `c546a1c` applies the established conversions already used
  elsewhere in `WeightedTopRunBridgeWide.lean`: the left stored head is
  converted by `leftHeadWideBoxG_to` and then `leftHeadWideG_to`; the
  right stored head is converted by `rightHeadWideG_to`.
- This is an interface repair only. It does not change the conditional
  child-width hypotheses or the narrow terminal-child fallback. Build
  status for `c546a1c` is pending user rebuild.


### WP1 wide-head conversion repair build-confirmed (user, 2026-12-03)

- The user confirms `lake build` is green after source commit `c546a1c`.
  Both head adapters in `weightedRunInvariant_children_of_branch_contexts`
  now typecheck: the left `LeftHeadWideBoxG` is converted through
  `leftHeadWideG_to`, and the right `RightHeadWideG` is converted through
  `rightHeadWideG_to`.
- This confirms the conditional inherited-box adapter compiles. The
  remaining narrow terminal/empty-child fallback and the universal
  `WeightedRunNodeData` provider are still open.


### WP1 boundary-driven floor characterizations added (pending rebuild, 2026-12-03)

- Source commits `3e5e57b`, `b08e681`, and `97b80ae` add a
  boundary-based alternative to the two span-box floor lemmas in
  `WeightedFloorProofs.lean`.
- `weightedVfloor_iff_of_OffInv_topOutside` derives the exact Vfloor
  characterization from OffInv plus an excluded full top edge, without
  requiring `BoxAt'`. Its symmetric
  `weightedUfloor_iff_of_OffInv_rightOutside` uses OffInv plus an excluded
  full right edge, without requiring `BoxAt`.
- The corresponding
  `weightedTerminalColumns_eq_regionSpec_of_topOutside` and
  `weightedTerminalRows_eq_regionSpec_of_rightOutside` lemmas also derive
  the cutoff bounds from those outside edges, so the selected terminal
  formula can be identified without the missing span box.
- The key arithmetic is root selection for the concave Farey quadratic:
  OffInv puts the discriminant past zero, while the point on the excluded
  boundary lies strictly between the roots. Every point on the interior side
  is therefore on the lower-root branch that defines the existing floor.
- This is currently a reusable floor/terminal lemma layer only. It has not
  yet been connected to the leaf certificate's strip-decomposition proof,
  so the narrow-child calls to the universal node-data provider have not
  been removed. Build status for `97b80ae` is pending user rebuild.


### WP1 boundary-driven floor layer build-confirmed (user, 2026-12-03)

- The user confirms `lake build` is green after source commit `97b80ae`.
  This validates the new top/right outside-edge quadratic-root arguments and
  the terminal column/row exactness wrappers.
- The result is still a standalone floor/terminal layer: no claim is made
  that the narrow leaf case is already eliminated. The current proof uses
  the missing span boxes earlier, in strip conservation.


### WP1 narrow-child boundary-only leaf route implemented (pending rebuild, 2026-12-03)

- Source commits `6b9024d`, `405776c`, `413d40c`, and `0a10aa8`
  add a strip-conservation theorem and two new certificate constructors in
  `WeightedRunCorrectness.lean`. The theorem uses OffInv, a full top edge,
  and either a right-corner exclusion or a full right edge; it no longer
  requires either `BoxAt` span inequality.
- The new left-narrow constructor uses the full top edge and excluded
  bottom-right corner. Since the width is at most C, its terminal formula is
  necessarily the column formula. The right-narrow constructor uses both
  full outside edges and can certify either terminal axis.
- Source commit `ce8d9ba` exposes the pre-strip child boundaries from the
  branch-cover geometry. Source commits `f7f71c2` and `79a8508` wire those
  boundaries into the wide recursive induction. A narrow child leaf now
  receives the boundary-only certificate instead of falling back to
  `hData`; a fallback leaf is ruled out because fallback requires both
  post-strip dimensions to exceed C.
- The wide-child inherited-invariant route is unchanged. This removes the
  narrow-child leaf fallback at branch splits, but it does not yet eliminate
  every use of the universal `WeightedRunNodeData` provider (in particular
  the top-level/base leaf entry path).
- The latest combined source revision is `79a8508`. Build status is pending
  user rebuild; no build result is claimed for these edits.


### WP1 combined narrow-leaf source cleanup (pending rebuild, 2026-12-03)

- Source commit `9e1f662` removes an unused dimension-only
  post-strip-positivity helper from the narrow-leaf correctness proof; the
  proof cases now use only the strip identity, boundary floor exactness, and
  the terminal/fallback split.
- This is a cleanup after `79a8508`; the recursive branch still sends narrow
  leaves through the new boundary-only constructors rather than `hData`.
- The exact combined source revision to rebuild is `9e1f662`. Build status
  remains pending user confirmation.


### WP1 narrow-child leaf helper compiler repair (pending rebuild, 2026-12-03)

- The user's build of source commit `9e1f662` exposed an ambiguous
  dotted-constructor type in `weightedRun_stepCore_eq_of_nonempty_leaf`:
  the result type of `.leaf` was not determined at the helper's binder.
  The helper now spells the constructors as
  `Outcome.leaf` and `LeafKind.empty`, including its result and
  empty-leaf exclusion hypothesis. This also fixes the downstream
  `hnotEmpty` argument mismatches and allows the helper declaration to
  elaborate, resolving the dependent unknown-identifier reports at its
  fallback call sites.
- The separate missing
  `weightedRun_postStrip_pos_of_nonempty_step_of_dimensions` identifier
  came from a stale local `hPpos` assignment. That fact was not used by
  the right-terminal proof, so the assignment was removed rather than
  restoring an unnecessary helper.
- Source commits `918ab0b`, `efc53d7`, and `1312e5c` contain the
  repair; the exact source head to rebuild is `1312e5c`. Build status is
  pending user confirmation.


### WP1 certificate fuel-monotonicity match repaired (pending rebuild, 2026-12-03)

- The user's rebuild after source commit `1312e5c` found that
  `weightedRunCertificate_mono` in `WeightedTopRunBridge.lean` still
  pattern-matched only the original certificate constructors. The two new
  boundary-only constructors were therefore missing from this exhaustive
  match.
- Source commit `5bbf0b2` adds the `narrowLeftLeaf` and
  `narrowRightLeaf` cases. Since increasing fuel leaves their boundary
  data unchanged, each case reconstructs the same constructor at the larger
  fuel. No geometric or arithmetic hypotheses are strengthened.
- The exact source head to rebuild is `5bbf0b2`; build status is pending
  user confirmation.


### WP1 pre-strip child-boundary dimension-call fix (pending rebuild, 2026-12-03)

- The user's rebuild after source commit `5bbf0b2` found an argument
  misalignment in `weightedRunBranch_preStripMixedChildBoundaries_of_nodeData`
  in `WeightedTopRunBridgeWide.lean`. The call to
  `step_branch_split_strict_dimensions` supplied the branch index `w`
  and then immediately supplied `hstep`, omitting the extracted split
  coordinates `u4 v4 v5`. Lean consequently tried to use the proposition
  `hstep` as the next natural-number coordinate.
- Source commit `e5ee7ba` corrects the call to pass
  `w u4 v4 v5 hstep hu4raw hV4 hV5`, matching the theorem signature and
  the analogous existing calls below it. No proof assumptions or geometry
  have changed.
- Exact source head to rebuild: `e5ee7ba`. Build status is pending user
  confirmation.


### WP1 branch Vfloor antitonicity domain bound build-confirmed (user, 2026-12-03)

- The user confirms `lake build` is green after source commit `51f63eb`.
  The pre-strip child-boundary theorem now compiles with the explicit
  `u4 + 1 ≤ P.w` consequence of
  `u4 + 1 + v5 < P.w`.
- This validates the chain from paired source-spine corner data through
  post-strip parent geometry, the Vfloor monotonicity comparison, and the
  child boundary cover. It is a local geometry/leaf-boundary result, not a
  solution to the universal descendant `WeightedRunNodeData` provider.
- Exact build-confirmed source head: `51f63eb`.


### WP1 no-strip branch can bypass quantitative spine data (pending rebuild, 2026-12-03)

- Source commit `47f3a5f` factors the pre-strip mixed-child-boundary proof
  into `weightedRunBranch_preStripMixedChildBoundaries_of_invariant_and_corners`.
  Its actual inputs are the parent `WeightedRunInvariant` and the two
  post-strip outside corners. It no longer prescribes that the corners come
  from `WeightedRunNodeData` or the paired spine HKA estimates.
- Source commits `f240c94` and `ae0be9d` wire a no-row/no-column-strip
  branch case into `weightedRunCertificate_of_spineDataWideBoxG`. At such a
  node, both post-strip corners are immediate from the failed strip tests:
  no column strip gives the top-left outside corner; no row strip gives the
  bottom-right outside corner. The full node invariant is reconstructed from
  the two wide contexts via
  `weightedRunInvariant_of_ctxWideG_of_wideEndpoint`.
- Those two corners now suffice to build both child boundary packages and
  the shifted-tangent branch partition, so the current node does not call
  the universal `hData` provider in this case. If either strip fires, the
  old two-spine `WeightedRunNodeData` route remains in use. Recursive branch
  descendants still need the provider when they themselves require it, and
  the base/current-leaf entry cases still call it. This is a conditional
  reduction of the provider's domain, not its elimination.
- Exact source head: `ae0be9d`. Build status is pending user confirmation.


### WP1 no-strip boundary case-split type annotation repair (pending rebuild, 2026-12-03)

- The user's build of `ae0be9d` reported that Lean could not synthesize
  the implicit result type for the `dite` generated by the nested
  `by_cases` block beginning `have hChildBounds := by`. This was an
  elaboration ambiguity: the proof branches were intended to return the
  same four-part post-strip boundary tuple, but the local declaration gave
  Lean no expected proposition.
- Source commit `8d44203` adds explicit result types to both
  `hChildBounds` (the post-strip four-edge tuple) and
  `hChildPreBounds` (the corresponding pre-strip child-boundary tuple).
  The proof branches and theorem assumptions are otherwise unchanged.
- Exact source head: `8d44203`. Build status is pending user confirmation.

### WP1 no-strip branch and elaboration repair build-confirmed (user, 2026-12-03)

- The user confirms `lake build` is green after source commit `8d44203`.
  This validates the explicit result types for both child-boundary tuples
  and the no-row/no-column-strip branch route in
  `weightedRunCertificate_of_spineDataWideBoxG`.
- The no-strip branch obtains its two post-strip outside corners from the
  failed strip tests, reconstructs the parent invariant from the paired
  wide contexts, and builds the child boundary packages and shifted-tangent
  partition without `WeightedRunNodeData`.
- Correction to older intermediate status notes: WP2 is already closed by
  the build-confirmed emitted-tail construction recorded above (the
  `WeightedTailNodeCorners` module is imported by the aggregate
  `DirichletDivisor.lean`). The terminal-only corner dispatch, empty/terminal
  control-flow split, and all-tail-root exactness wrapper are implemented.
  WP3 root-index recovery is also complete.

### WP1 node-data provider narrowed to strip-firing branches (pending rebuild, 2026-12-03)

- Source commits `fd3af76`, `10fec79`, and `b218a4e` change the wide
  certificate induction from a general node-data provider to a
  branch-indexed, strip-conditional provider.
- The induction now receives an explicit proof that its current node is a
  branch. Its zero-fuel case is therefore contradictory, rather than
  requesting node data for a leaf. Recursive induction calls are made only
  in child cases already known to be branches; leaf children continue to use
  the inherited-boundary narrow/wide leaf constructors.
- The root wrapper handles a root leaf directly with
  `weightedRunNodeData_of_rootDataWide`. For a branch, its provider is
  requested only when either the row strip or column strip fires. A branch
  with neither strip firing uses the boundary-only route established above.
- This is a real narrowing of WP1's missing theorem: the remaining provider
  need only construct `WeightedRunNodeData` for branch endpoints with at
  least one active strip. It still has to supply the two source-spine HKA
  estimates, including the small-axis, entry-product, and zero-length
  opposite-axis cube conditions at the two spine heads. Those entry-scale
  conditions remain the mathematical bottleneck; this change does not prove
  them or discharge `hstep`.
- Exact latest source head: `b218a4e`. Build status is pending user
  confirmation; the user's green build applies through `8d44203`.

### WP1 root-wrapper indentation repair (pending rebuild, 2026-12-03)

- The user's build of source commit `b218a4e` reported an unsolved root
  certificate goal followed by `unexpected token 'have'` at the beginning
  of `weightedRunCertificate_of_rootDataWide_boxSpineData`.
- The issue was purely layout: the tactic body following `:= by` had been
  dedented to column zero during the induction-interface refactor. Lean
  therefore ended the term before parsing the first `have`.
- Source commit `7d179fd` indents the complete root-wrapper tactic body
  consistently beneath the theorem declaration. The root-leaf / root-branch
  split and its mathematical proof are unchanged.
- Exact source head to rebuild: `7d179fd`. Build status pending user
  confirmation.

### Build confirmation and file-layout clarification (user, 2026-12-03)

- The user confirms `lake build` is green at source commit `7d179fd`.
  This closes the pending indentation repair for
  `weightedRunCertificate_of_rootDataWide_boxSpineData`; the branch-indexed
  induction and its root wrapper now compile at this revision.
- File layout: `cuberoot/` contains the mathematical notes, experiments,
  Python implementation, and this roadmap. The formal Lean weighted proofs
  live under
  `DirichletDivisor/DirichletDivisor/Sladkey/`, notably
  `WeightedRunCorrectness.lean`, `WeightedTopRunBridgeWide.lean`,
  `WeightedTailNodeCorners.lean`, and `WeightedTarget.lean`.
- The local weighted-recursion correctness theorem
  `weightedRun_eq_regionSpec_of_certificate` is proved: any valid
  `WeightedRunCertificate` implies exact equality of the recursive
  weighted value and the node's region sum. The target-reduction theorem
  `weightedEvaluateDefault_eq_weightedDivisorTarget_of_stateStepExact`
  is also proved, conditional on the reachable-state local identity
  `weightedTopStepExact`.
- Thus the arithmetic identities, local certificate-to-exactness bridge,
  tail-root certificates (WP2), root-index recovery (WP3), and complexity
  theorem are completed. The unconditional global correctness theorem is
  not yet closed: WP1 must construct certificates for every head-root tree
  from `RootDataWide`, and WP4 must use those certificates together with
  WP2/WP3 to discharge the reachable-state `hstep`. WP5 then packages the
  unconditional theorem. The current WP1 induction has narrowed its missing
  input to `WeightedRunNodeData` only at branching nodes where a row or
  column strip fires; this provider is the next mathematical target.
- Exact source head: `7d179fd293d4435e8501ba2f893b12484d07f181`
  (user build-confirmed). Roadmap update follows this confirmation.

### WP1 head-entry obstruction: one-strip survival (2026-12-03)

The green branch-indexed certificate induction is correctly localized: at a
branch node, a strip-free node is handled by the two local outside-corner
lemmas, while a node with a row or column strip needs the corresponding
post-strip corner exclusion. The latter is a *no-second-strip* statement.
The existing tools are
`weightedPostStrip_topOutside_of_noSecondColumnStrip` and
`weightedPostStrip_rightOutside_of_noSecondRowStrip` in
`WeightedTangentGeometry.lean`. They invoke
`no_second_strip_survival_wide`, and their inputs include the relevant
spine's `K)- and depth-`A) bounds, as well as its entry offset and
post-strip geometry. Thus the strip trigger alone does not prove the missing
corner.

The two contexts already provide the head offsets, and
`weightedRunSpinePaths_branchEndpointGeometry` supplies 5/12 curvature
along strict source-spine parents. What is still missing is the HKA
(`K)/depth) propagation at the head and through the spine. The generic
entry-crossing lemmas in `SurvSpineHKA.lean` require a small head coordinate
(`p_0 ≤ t/10000` or `q_0 ≤ t/10000`) and entry product at least 50.
The wide-root theorem `mkRoot_weightedHKA_wide` supplies the required 2/5
`K) and 4/5 depth estimates at a root under only `s+1 ≤ t/10`, but this
is a one-node estimate, not a propagation theorem for its descendants.

There is a concrete reason not to simply induct from the root estimate.
For `rootS s`, `p=s+1`, `q=s`, and `K=2s+1`. The first left child
has `K=4s+3` while retaining `p=s+1`; the first right child has
`K=4s+1` while retaining `q=s`. The root-wide cutoff alone gives only
`(p/t) ≤ 1/10` (and `q/t ≤ 1/10`). At that limiting scale the target
`K ≤ (2/5)(p n)^{1/4}` for the first left child would require roughly
`p/t ≤ 10^{-4/3} ≈ 0.0464`; the analogous right-child estimate has the
same threshold. So the first-child estimate needs a genuine extra gain from
the branch geometry, or a different HKA propagation inequality. It is not a
routine consequence of `mkRoot_weightedHKA_wide`.

For non-root heads, the two-generation product lemmas in `DLSpine.lean`
can establish the `≥50` product after the appropriate extra child step.
They do not by themselves give the tiny head-coordinate bound. The next
lemma to prove is therefore an endpoint/branch-triggered HKA entry theorem
that obtains the needed small-scale margin from the actual branch geometry,
separately handling root heads and parent-child heads. This is still WP1;
no new Lean theorem has been claimed or added in this investigation.

### WP1 selected-spine interface reduction (pending build, 2026-12-03)

- Source revisions `c8d14d7` and `39fc8ed` refactor
  `weightedRunCertificate_of_spineDataWideBoxG` to use the new
  `WeightedRunSelectedSpineData` instead of requiring the entire
  `WeightedRunNodeData` at every strip-firing branch.
- The package is outcome-sensitive: left-spine HKA is required only under
  the column-strip predicate
  `(strip1 n N).H 1 (strip1 n N).h ≤ n`; right-spine HKA is required only
  under the row-strip predicate `N.H N.w 1 ≤ n`. The no-strip branch
  requires neither HKA package.
- The induction now computes `WeightedRunInvariant` from the contexts,
  reconstructs the post-strip box families, obtains the top and right
  outside-corner inequalities from the corresponding one-sided spine
  theorem (or the no-strip corner lemma), and feeds both corners directly
  to the child-boundary constructors. The old repeated full-node-data
  boundary builders are no longer used in this induction.
- The parent branch certificate is now assembled through
  `weightedRunCertificate_branch_of_selectedSpines`, whose API has exactly
  these side-conditional HKA hypotheses. The root wrapper was updated to
  the same package; root leaves still use `RootDataWide` directly.
- This is an interface/proof-structure reduction, not yet a closure of WP1:
  the selected package still needs to be constructed from a branch endpoint's
  two wide contexts and the relevant strip trigger. In particular, the
  small head-coordinate and entry-product hypotheses of
  `weightedRunSpinePaths_branchEndpointLeftHKA` /
  `weightedRunSpinePaths_branchEndpointRightHKA` remain to be derived from
  the active head-root geometry.
- Exact latest source: `39fc8ed7e50ec668ce637028f2cbd5f155270c82`
  (after comment-only follow-up commit below). Build status pending; no
  compilation claim is made for this revision.

- The selected-spine refactor's final source commit is `719a91f750906c43d29925ab570a217dff3e5357`
  (blob SHA `14e4f6fa63b92065d3109f4bf49261fc24f8d27a`). This is a
  comment-only follow-up to the functional refactor in `39fc8ed`; it does
  not change the proof term. Rebuild at `719a91f`.

### Green build confirmation and next WP1 reduction (2026-12-03)

- The user confirms `lake build` is green at source commit
  `719a91f750906c43d29925ab570a217dff3e5357`. This confirms the
  outcome-sensitive `WeightedRunSelectedSpineData` interface and its
  branch-indexed certificate induction compile.
- The next proof reduction targets
  `left_spine_one_strip_survival_wide` and its right-spine mirror. Inspection
  shows the current proof consumes the per-index K/depth assumptions only in
  the branch where that index's `FireCol` / `FireRow` predicate is true.
  A new conditional-bounds version can therefore weaken the assumptions to
  require them only at firing indices, retaining the existing theorem as a
  compatibility wrapper. This does not yet construct the selected HKA
  provider, but it isolates the actual local quantitative obligations.

### Conditional one-strip survival API (pending build, 2026-12-03)

- Source commit `e18a90cbe5c0de03016ca40bf6eaef4ca55ce84f` adds
  `left_spine_one_strip_survival_wide_of_fireBounds` and its right-spine
  mirror. Their K and depth hypotheses are now required only at indices
  where `FireCol` / `FireRow` holds.
- The induction proof uses those conditional bounds exactly in the branch
  where a second strip is being ruled out. If no strip fires at the index,
  the quantitative assumptions are not consulted.
- The original `left_spine_one_strip_survival_wide` and
  `right_spine_one_strip_survival_wide` theorem names and stronger
  all-indices interfaces remain as compatibility wrappers, preserving
  existing callers. The next step is to thread the conditional variants
  through the post-strip corner and selected-spine branch-certificate
  interfaces.
- The conditional survival API is not yet build-confirmed.

### Parent-or-endpoint fire-conditional HKA propagation (pending build, 2026-12-03)

- The user confirmed a green build at `719a91f`; subsequent work in this
  section is not yet build-confirmed.
- New conditional survival theorems
  `left_spine_one_strip_survival_wide_of_fireBounds` and
  `right_spine_one_strip_survival_wide_of_fireBounds` have been corrected
  to express the true index dependency. A bound at spine node `j` is needed
  when either its own strip fires or the next child strip fires:
  `(j < m ∧ FireCol/FireRow (N (j+1))) ∨ FireCol/FireRow (N j)`.
  The child-fire case uses the parent's K/depth bound in the one-strip
  survival contradiction; the endpoint-fire case supplies the final
  post-strip corner. The previous all-index theorem APIs remain as wrappers.
- Matching fire-conditional top/right corner lemmas were added in
  `WeightedRunCorrectness.lean`. Their old full-HKA variants remain intact.
- `weightedRegionSpec_branch_eq_children_of_spines_of_fireBounds` was added
  in `WeightedTangentGeometry.lean`. It invokes one-strip survival only
  when the corresponding strip fires at the endpoint; when it does not,
  it uses the direct no-strip corner. Thus no HKA estimate is demanded for
  an inactive side.
- `WeightedRunSelectedSpineData` and
  `weightedRunCertificate_branch_of_selectedSpines` now carry the
  parent-or-endpoint fire-conditioned HKA packages, and the selected
  certificate path uses the new conditional geometry theorem.
- Source commits implementing the change, in order:
  `a5bfb07`, `bb873d5`, `f06fb88`, `9ced752`, `b0f4959`,
  `2620d92`, and final documentation follow-up `0cae264`.
  Rebuild at the current main head `0cae26475cf0d0eae7e7dc4665b05dd1323743a2`.
- The new selected package still needs a mathematical construction from the
  root/branch contexts. This refactor narrows its required bounds to exactly
  the parent/endpoint positions used by one-strip survival; it does not yet
  discharge WP1 or the global `hstep`.


### Spine-survival child-index correction (pending build, 2026-12-03)

- The first build after the parent-or-endpoint HKA refactor reported an
  off-by-one error in both one-strip survival proofs. In the second-strip
  contradiction, the quantitative bounds are for the child node
  `N (j + 1)`, but the proof was querying the conditional HKA package at
  the parent index `j`. This incorrectly selected the package's
  `Fire (N (j + 2))` branch.
- Fixed both the column and row proofs to query the bounds at index
  `j + 1` and use the direct-fire alternative `Or.inr hfire`. The spine
  bound `j + 1 ≤ m` is already the induction hypothesis, so no additional
  arithmetic argument is needed.
- Exact source commit: `ed276265aa586282c8a84761b72dfbbaa08936d0`
  (`ed27626`). Rebuild at this revision; no compilation claim is made yet.
- This is a local indexing correction only. The conditional HKA provider
  construction for WP1 remains the next mathematical task after this
  revision is build-confirmed.


### Geometry name-resolution and adapter repair (pending build, 2026-12-03)

- The next build exposed three name-resolution failures in
  `WeightedTangentGeometry.lean`. Two boundary lemmas
  (`weightedPostStrip_topOutside_of_noColumnStrip` and
  `weightedPostStrip_rightOutside_of_noRowStrip`) were declared below their
  first use. Their definitions have been moved above the conditional
  two-spine branch theorem; the later duplicate declarations were removed.
- The legacy parent-based adapter still called the removed theorem name
  `weightedRegionSpec_branch_eq_children_of_spines`. It now delegates to
  `weightedRegionSpec_branch_eq_children_of_spines_of_fireBounds`, adapting
  its stronger unconditional HKA inputs by ignoring the new fire-condition
  argument. This retains the stronger legacy contract while using the
  current conditional core.
- Exact geometry source commit: `97552c22d056c106446842c06e90cd59eaaceeac`
  (`97552c2`). Rebuild at the resulting repository head; compilation is
  not yet confirmed.
- These are declaration-order and API-adapter repairs only. WP1 still
  requires constructing the selected branch's conditional HKA bounds.


### Run-certificate caller migrated to conditional geometry (pending build, 2026-12-03)

- The build then found one remaining stale call in
  `WeightedRunCorrectness.lean`: `weightedRunCertificate_branch_of_spines`
  still requested the removed unconditional theorem
  `weightedRegionSpec_branch_eq_children_of_spines`.
- Updated it to call
  `weightedRegionSpec_branch_eq_children_of_spines_of_fireBounds`.
  Its existing all-index K/depth hypotheses are stronger than the new
  fire-conditioned requirements, so each is passed through a function that
  ignores the condition argument. No new mathematical assumption was added.
- Exact source commit: `e4c4e26d2a1b6087eebc80e3bd966617c10b46d3`
  (`e4c4e26`). Rebuild at the current main head; compilation remains
  unconfirmed.


### Selected node-data adapter for fire-conditional HKA (pending build, 2026-12-03)

- The next build exposed a mismatch in
  `weightedRunCertificate_branch_of_nodeData`: the stored
  `WeightedRunSpineData.leftK/leftDepth/rightK/rightDepth` fields are
  unconditional per-index bounds, while the selected-spine branch constructor
  now expects bounds activated by the endpoint's `FireCol`/`FireRow`
  predicate and conditioned on the parent-or-endpoint fire disjunction.
- Adapted each stored unconditional pair into the conditional package by
  ignoring both the outer endpoint-fire hypothesis and the per-index
  condition. This is sound because the stored estimates hold for every
  index, so they imply all required conditional instances. No structure
  fields or mathematical assumptions changed.
- Exact source commit: `3ac40ea5787e2c1dd86b9a7e7dcd064edf1e8df0`
  (`3ac40ea`). Rebuild at the current main head; compilation is not yet
  confirmed.


### Green build confirmation: fire-conditional node-data adapter (user, 2026-12-03)

- The user confirms `lake build` is green after source commit
  `3ac40ea5787e2c1dd86b9a7e7dcd064edf1e8df0` and roadmap follow-up
  `9f96aaf673b96383048f0dcf7acfe2ecac904017`.
- This closes the outstanding compilation check for the survival child-index
  fix, the geometry declaration-order/API migration, the run-certificate
  caller migration, and the unconditional-to-conditional selected node-data
  adapter.
- The two later commits `5ed55f7` and `4ab674e` touch only
  `cuberoot/cheby_kmax.py`; they do not change Lean source. The current
  main head at this review is `4ab674e4aa3a4d350ab64369150a64a4f4a67fff`.
- The next mathematical task remains WP1: derive the actual small-axis /
  entry-product / cube conditions needed for HKA on active branch spines,
  then assemble the branch-endpoint provider. The adapter refactors do not
  themselves prove those inequalities or discharge global `hstep`.

### Positive-length spine HKA from branch-child survival (pending build, 2026-12-03)

- The user confirmed a green build at the selected-spine conditional adapter
  (`9f96aaf`). The following work is new and has not yet been compiled.
- Added a direct arithmetic lemma converting
  `1560 * p * D^2 ≤ n` plus `p ≤ D` and the Farey discriminant bound into
  `K ≤ (2/5) * (p*n)^(1/4)`. The same survival inequality yields
  `sqrt(sqrt(p*n))/p ≥ 6`, which supplies the additive depth margin.
- On a positive-length left spine, every parent before its endpoint has a
  wide next left child, so `left_child_B` supplies the 1560-bound. On a
  positive-length right spine, the next right child is wide and the
  post-strip box is available, so `right_child_B` supplies the symmetric
  bound.
- Corrected the endpoint argument: the endpoint's own child need not be
  wide. Its K estimate is inherited from the previous spine parent using
  `leftChild_q = D` (left spine) or `rightChild_p = D` (right spine),
  while the corresponding short Farey coordinate remains constant.
- From the spine tangent-index inequalities (`2*p*j ≤ K` or
  `2*q*j ≤ K`), these estimates give the required `4/5` depth margin
  throughout every positive-length spine.
- Added a hybrid branch-endpoint HKA theorem: positive-length spines use
  child survival; only zero-length spines retain the earlier head-entry
  requirements. Added a constructor that turns this result into
  `WeightedRunSelectedSpineData` with its parent-or-endpoint
  fire-conditioned fields.
- Source commits:
  `00457b6` (initial derivation),
  `46363d3` / `83bda80` / `810adb1` (arithmetic proof repairs),
  `15411c5` (endpoint inheritance correction),
  `7e9e1ea` (hybrid and selected-data assembly),
  and `d4165bc` (final positivity/documentation cleanup).
  Exact latest source revision: `d4165bcab589b0f7489c105381ceea973a60d4ce`.
  Rebuild at this revision; no compilation claim is made.
- Remaining WP1 work: derive the head epsilon/offset facts and the
  zero-length head coordinate/product/wide-child hypotheses from
  `LCtxWideBoxG` / `RCtxWideG` and the active branch context, then wire
  `weightedRunSelectedSpineData_of_branchEndpointChildSurvival` into
  `weightedRunCertificate_of_spineDataWideBoxG`. Global `hstep` is not
  yet discharged.

### Head-context reduction after child-survival HKA (pending build, 2026-12-03)

- The current `WeightedRunSpinePaths` head data has a simple dichotomy.
  `P.leftHead` is either a `RootDataWide` root or a right child of a recorded
  parent with `OffInv`, positive Farey coordinates, `D ≥ 6`, and a parent
  post-strip box. `P.rightHead` is either a root or a left child of a recorded
  parent with the corresponding invariant, positivity, and `D ≥ 6` data.
- For a non-root left-spine head (a right child), the existing
  `right_parent_curvature_of_wide_child` gives the needed `5/12` parent
  curvature when the head's own branch has a wide-child alternative;
  `rightStart_weightedEntryBounds` then gives its epsilon and offset.
- For a non-root right-spine head (a left child),
  `left_child_curvature_of_branch` supplies the `2/5` (hence `5/12`)
  parent curvature, and `leftStart_weightedEntryBounds` supplies epsilon
  and offset.
- Thus epsilon/offset at non-root heads have existing proof routes. The
  residual zero-length quantitative inputs are the small coordinate
  (`p_head ≤ t/10000` on the left, `q_head ≤ t/10000` on the right),
  the entry product `≥ 50`, and the left-side wide-child alternative.
  Root heads have their own root-start equations and should be treated
  separately rather than forcing the generic child-entry bounds.
- No additional source change is made in this section. The new child-survival
  HKA source revision remains `d4165bc`; the latest repository head is
  `7f55f9b` (roadmap only). Build is still pending.
### Zero-length HKA via the endpoint's two wide children (pending build, 2026-12-03)

- The user confirmed a green build after `9f96aaf`; the positive-length
  spine-HKA and endpoint work described above is subsequent and remains
  unbuilt.
- A further simplification removes the small-coordinate, product-50, and
  left wide-child assumptions from the zero-length case as well. At a branch
  endpoint, `step_branch_dims` supplies both `11 ≤ L.w` and `11 ≤ R.h`.
  Applying `left_child_B` and `right_child_B` at the endpoint itself gives
  `1560 * p * D^2 ≤ n` and `1560 * q * D^2 ≤ n`.
- The existing arithmetic conversion lemma turns these into both coordinate
  K-bounds and both `4/5` depth margins. This handles a zero-length left or
  right source spine directly at the endpoint. The positive-length cases
  continue to use next-child survival, with the terminal K estimate inherited
  from the preceding parent.
- Replaced the old root-vs-nonroot HKA split with the direct two-child
  endpoint theorem. `weightedRunSpinePaths_branchEndpointHKA_of_childSurvival`
  now has no head-coordinate or entry-product hypotheses. Its selected-data
  constructor likewise no longer asks for those HKA inputs.
- Exact source commits: `d1d9827e18b57143625f475b54b38fe7a5fb20ee`
  (direct two-child survival and removal of entry hypotheses) and
  `09d9d637f356bbcff15c1b8b7d78599d0be01732`
  (distinct theorem name for the direct endpoint lemma).
  Current source blob: `496d329e2a844a358d1d2c9378fd83207f44d2e0`.
  Rebuild at the current main head; no compilation claim is made.
- This closes the HKA entry-bound portion of the selected-spine data.
  Remaining provider inputs are the head epsilon/offset bounds and their
  derivation from the stored root/non-root head ancestry. Then the new
  constructor must be wired into the branch-indexed certificate induction.
  Global `hstep` and the final unconditional theorem remain open.

### Correction: zero-length endpoints are not automatically two-child wide (2026-12-03)

- The previous section's claim that `step_branch_dims` makes both children
  wide was incorrect. That lemma bounds the dimensions of the branching
  parent after stripping; it does not imply `11 ≤ L.w` or `11 ≤ R.h` for
  the two children. Consequently the direct endpoint calls to
  `left_child_B` / `right_child_B` were not justified in the zero-length
  case. This was caught in source review before requesting a build.
- Removed that invalid endpoint shortcut. The corrected hybrid theorem
  uses `weightedRunSpinePaths_leftHKA_of_childSurvival` and its right mirror
  only for positive-length spines, where the next spine node is known to be
  a branch (including the endpoint). For zero-length left spines it reuses
  `weightedRunSpinePaths_branchEndpointLeftHKA_of_wideChild`, preserving
  its small-head, product, and genuine wide-child inputs. For zero-length
  right spines it reuses
  `weightedRunSpinePaths_branchEndpointRightHKA_of_branch`, which retains
  its small-head and product inputs and derives its opposite cube bound via
  the existing parent-curvature argument.
- The selected-data adapter has been updated to accept these inputs
  explicitly. This is a correction to the earlier entry-bound closure
  claim; those zero-length inputs remain open and must be derived from the
  actual root/parent contexts before WP1 closes.
- Corrective source commits: `c591200be0bd73c94bf66afe253d901e9e10b4e0`
  (hybrid HKA interface) and
  `8cad2f53b25d9c0a2f4d030b0503a40a60d25bca` (selected-data adapter).
  Rebuild at the current head; no compilation claim is made.
### Build diagnostics: branch-survival HKA proof repairs (pending rebuild, 2026-12-03)

- The user's build at `19d1951` reported local Farey coercion mismatches,
  un-applied `Farey.leftChild_*` / `rightChild_*` identities, endpoint
  `K_sq` rewrite mismatches, strict-positivity goals in the depth argument,
  and a missing `leftLength = 0` lambda in the zero-length left endpoint call.
- Fixed the local positivity arguments by explicitly simplifying the spine
  positivity facts against the local `hF` Farey value, and by deriving the
  real head-coordinate positivity facts with `exact_mod_cast` from the
  corresponding spine invariants.
- Applied the child Farey identities to the actual parent Farey argument.
  In the left endpoint square identity only `q` is rewritten (the endpoint
  `p` is intentionally retained); in the right endpoint identity only `p`
  is rewritten, followed by commutativity normalization.
- Passed `hLeftWideChild0` itself to the zero-length left HKA helper,
  preserving its required `P.leftLength = 0 → ...` type instead of applying
  it prematurely to `hZero`.
- Source commit: `4785a7fe831132483bd4ffbe47029020d9575b88`.
  Source blob: `ad2c463d02928cffe9dbf5d12af858c56015f00f`.
  No push-triggered GitHub Actions run or status check is configured for this
  commit. Rebuild locally at the current main head; compilation is not yet
  confirmed.

### Follow-up build diagnostics: spine let coercions and constructor delimiter (pending rebuild, 2026-12-03)

- The user's rebuild at the subsequent head reported that each positive-length
  spine proof still passed its branch-survival estimate in the raw
  `(P.leftNodes j).F` / `(P.rightNodes j).F` coordinates, while the
  K-bound lemma expected the local `hF` coordinates. The corresponding
  positivity proof also could not unfold a value introduced by `have`.
- Changed the local Farey values to `let hF := ...`, allowing `simp [hF]`
  to normalize both the spine positivity fact and the `hB j hjlt` estimate
  to the exact local coordinates passed to
  `weightedRun_K_of_branchSurvival1560`.
- Fixed the separate parser error in
  `weightedRunSelectedSpineData_of_branchEndpointChildSurvival`: the final
  right-HKA conjunction now closes with `⟩` before closing the structure
  literal.
- Source commit: `9e4b4382d0e2852343a852a4efb535285ba459a1`.
  Source blob: `e933c7c330beef1af315827b39630a1719b3d7a3`.
  Rebuild at this head; compilation remains unconfirmed.

### Build confirmation and branch-parent curvature adapter (2026-12-03)

- The user confirmed that `lake build` is green at the current main head
  `54d4e5f053ee1720de1e4fc9748b44ce6a1266b2`. This confirms the spine
  let-coercion and constructor-delimiter repairs in source commit
  `9e4b4382d0e2852343a852a4efb535285ba459a1`.
- New source lemma
  `weightedRunSpinePaths_branchCurvature_of_childBranch` packages the
  endpoint-curvature case needed when a recursive branch child receives a
  fresh spine head. It splits by source-spine lengths: positive left length
  uses `left_child_curvature_of_branch`; otherwise positive right length
  uses `right_parent_curvature_of_wide_child`, with the endpoint post-strip
  box and the wide direction supplied by the recursive branch child; if both
  lengths are zero, the right-head ancestry gives either a wide root or a
  branching left child. The result is the 5/12 curvature bound at the parent
  endpoint.
- Source commit with the adapter:
  `eeb2d6cdfebb4b707f48e87a57591bd3b5b54f8e`.
  Its compilation is pending the next local build. No CI run/status check is
  available for the push.
- This lemma isolates the curvature propagation step, but it does not yet
  produce the selected-spine provider. The next integration task is to use
  this parent curvature when constructing the fresh child-head entry bounds,
  while preserving the zero-length/root distinctions in the HKA arguments.

### Paired-spine head entries and fire-conditional zero-length HKA (pending rebuild, 2026-12-03)

- Source commits after the last user-confirmed green head `54d4e5f`:
  - `eeb2d6cdfebb4b707f48e87a57591bd3b5b54f8e`: branch-endpoint parent-curvature adapter.
  - `43e6b8a081bdf6f5a9d7f371a32e0e4f185fa15d` and
    `3b9c40478ef06b7bc6ebfb55a8088391c6339c26`: derive both source-head
    epsilon/offset pairs from the stored root/non-root parent ancestry, including
    the zero-left-length case where the left head's parent is identified with
    the last strict right-spine node via injectivity of `Farey.rightChild`.
  - `13f1239ece514d18978ee910da69868ae6654620`: adapter packaging the
    ancestry-derived entry bounds into selected-spine data.
  - `ff26a39c3552fa7c061ad2ec42aa01223da438a4` and
    `c3377cbdaf8f82e5ac315624884c17255d90de6c`: conditional zero-length
    HKA adapter and cast-syntax repair.
- New theorem
  `weightedRunSpinePaths_headEntryBounds_of_branch` supplies all four
  selected-head epsilon/offset bounds from either `RootDataWide` or the
  actual parent branch, using the weak 5/12 entry-curvature interface.
- New theorem
  `weightedRunSelectedSpineData_of_branchEndpointChildSurvival_conditional`
  removes the unnecessary unconditional zero-length inputs. If both spine
  lengths are zero, the two head orientations force the current node to be a
  wide root (otherwise its Farey coordinates would satisfy both `p < q`
  and `q < p`), and the root's full HKA data handles the endpoint. If one
  spine has length zero and the other is positive, the remaining small-head,
  product, and (on the left) wide-child inputs are requested only under the
  corresponding `FireCol` or `FireRow` condition.
- These are still **adapter results, not the universal descendant provider**.
  In particular, the outstanding conditional inputs are:
  1. when `P.leftLength = 0 < P.rightLength` and `FireCol n N`, prove
     `p_head ≤ t/10000`, `50 ≤ p_head*q_head`, and the genuine
     `11 ≤ L.w ∨ 11 ≤ R.h` alternative for the current branch children;
  2. when `P.rightLength = 0 < P.leftLength` and `FireRow n N`, prove
     `q_head ≤ t/10000` and `50 ≤ q_head*p_head`.
- Source file: `WeightedTopRunBridgeWide.lean`, current blob
  `fe0c61b59e15a229924dbe093a9dad8d57bd3b10`; current main head at this
  roadmap edit: `c3377cbdaf8f82e5ac315624884c17255d90de6c`.
  All these source additions are pending a local `lake build`; no compile
  result is claimed. The preceding user-confirmed green build remains
  `54d4e5f053ee1720de1e4fc9748b44ce6a1266b2`.

### Repair of paired-spine build diagnostics (pending rebuild, 2026-12-03)

- The user's build at the previous revision reported errors in
  `WeightedTopRunBridgeWide.lean` concerning a nonexistent
  `IsRightSpine.hp` projection, missing `Farey` extensionality,
  root-data spine projections, and the fire-conditioned selected-data record.
- Source commit `6fcfc69029e08e4de0cbd8dd5a3a62e69d661294` addresses those
  diagnostics:
  - derives parent-`p) positivity on a right spine from positivity at its head
    and the existing `right_p_ge) monotonicity lemma;
  - proves injectivity of `Farey.rightChild` by recovering all four natural
    coordinates and then using constructor cases, without a registered
    extensionality theorem;
  - adds `weightedRun_rootDataWide_headEntries`, deriving root epsilon and
    offset estimates directly from `RootDataWide) and the root-size lemmas,
    rather than projecting them from the opaque root-data constructor;
  - unfolds the root-data constructor explicitly when proving its zero
    spine-length/index fields; and
  - adapts the full HKA estimates to the structure's actual fire-conditioned
    index predicates.
- Updated source blob:
  `b005d30144b56397a1588e48a19f60dc179f9b1a`.
  These changes have not yet been locally compiled; this commit is pending
  the user's next `lake build). No CI run/status check is available.

- A follow-up warning cleanup, source commit
  `bc7649cf1763dc54cb393bd0edfc85adfcb88741`, replaces the two remaining
  `push_neg` invocations in this file with the recommended `push Not`
  syntax. The current source has not yet been compiled after these repairs.
### Zero-length root HKA: remove simplifier split timeouts (pending rebuild, 2026-12-03)

- The user's next `lake build` reported four deterministic
  `findMatchToSplit` timeouts in the two zero/zero-spine root cases. The
  expensive terms were `simp [d, weightedRunNodeData_of_rootDataWide]`,
  used only to recover the constructor's zero spine lengths and indices.
  Unfolding that noncomputable, dependent node-data constructor was an
  unnecessarily expensive way to prove a proposition.
- Replaced both zero/zero cases by direct elimination of `RootDataWide`
  inside the proposition-valued HKA proofs. Each case now extracts only
  the root parameters, applies the existing
  `mkRoot_weightedHKA_wide` theorem, and identifies the corresponding
  endpoint node with the root using the original spine endpoint equality and
  the zero-length hypothesis. This supplies the root K/depth bounds without
  unfolding `WeightedRunNodeData`, its `Classical.choose` witnesses, or
  increasing the heartbeat limit.
- Unused existential witnesses are matched with wildcards; the depth bounds
  are simplified only at index zero.
- Source commits:
  - `f9b6d9627f57a1283508ec35fab99405e63159a1`: direct root-HKA proof,
    replacing both timeout-prone unfold/split blocks.
  - `c943acbc35db5e50974663763e6c73a993b6314a`: remove unused witness
    bindings.
  - `2788b5a4e60b6d2773d8941f07e2a998eda295c3`: normalize the zero-index
    depth bounds.
- Current source blob:
  `135a6439f0f8138e48c08e9f3adea9a9d8f6ddfb`; current main head:
  `2788b5a4e60b6d2773d8941f07e2a998eda295c3`.
  GitHub reports no push-triggered workflow runs or commit status checks.
  The source change is therefore pending a local `lake build`; compilation
  is not yet confirmed.
### User-confirmed green build and zero-spine HKA reduction (2026-12-03)

- The user confirmed `lake build` is green at main head
  `63d6881763e6b549ecb69c01388fb725a10972dd`. This confirms the direct
  `RootDataWide` HKA proof that removed the four root-case
  `findMatchToSplit` timeouts. The heartbeat limit was not increased.
- Further source work after that confirmed head specializes the
  zero-length endpoint HKA estimate to the actual head orientation.
  A right-child head has `q < p`; a left-child head has `p < q`. The new
  `weightedRun_zeroSpineHKA_of_smallLargeAxis` proves the endpoint K and
  depth bounds from only the small larger-axis coordinate
  (`x ≤ t/10000`), the Farey identity `K^2 = 4pq+1`, and `n=t^3`.
  The proof uses fourth powers explicitly, with no heartbeat increase.
- In
  `weightedRunSelectedSpineData_of_branchEndpointChildSurvival_conditional`,
  root heads continue to use `mkRoot_weightedHKA_wide`. Non-root
  zero-length left heads use their `q < p` orientation and ask only for
  `p_head ≤ t/10000`; non-root zero-length right heads use `p < q` and ask
  only for `q_head ≤ t/10000`. Thus the conditional adapter no longer
  requires either `50 ≤ p_head*q_head` or the left-side wide-child
  disjunction. Those stronger inputs remain in the older general
  nonconditional adapter, which is not used by this conditional proof.
- This does **not** close WP1: the universal provider still needs the two
  small-axis bounds:
  1. `P.leftLength = 0 < P.rightLength` and `FireCol n N` imply
     `p_head ≤ t/10000`;
  2. `P.rightLength = 0 < P.leftLength` and `FireRow n N` imply
     `q_head ≤ t/10000`.
  The product and wide-child side conditions have been eliminated from
  this particular HKA adapter, not proved as separate global facts.
- Source commits after the confirmed-green head:
  - `3c9c13d15ae7dff86fa49b43b7d4bc930330ebe1`: direct zero-spine HKA
    proof and reduced conditional input interface.
  - `1ff099d84e94146003b014aa84530dd09f505931`: final arithmetic
    normalization in the new endpoint estimate.
- Current source blob:
  `a0c3ff657768edf89d1dd181728b87792be92a26`.
  The source extension is pending a new local `lake build`; the last
  user-confirmed green build is still
  `63d6881763e6b549ecb69c01388fb725a10972dd`.
### Weaken the zero-spine HKA scale to one tenth (pending rebuild, 2026-12-03)

- Source commit `3dc61ef8faac4f43d69eb3809af0a0e7a8404caf` weakens the
  private endpoint lemma `weightedRun_zeroSpineHKA_of_smallLargeAxis`
  from `x ≤ t/10000` to `x ≤ t/10`, where `x` is the larger Farey
  coordinate at a zero-length head.
- The K estimate uses `K^2 = 4xy+1` and `y≤x` to get `K^4≤25x^4`.
  The weaker scale gives `x^3≤n/1000`; since `1/1000≤16/15625`,
  this still implies the needed fourth-power bound for the coefficient
  `2/5`. For depth, `1000 x^3≤n` yields
  `(4x)^4≤xn`, hence the nested square root is at least `4x` and the
  depth ratio exceeds 3. This is a proved weakening of the helper's
  hypothesis, not a proof of the remaining scalar bounds from strip fire.
- Accordingly, the conditional selected-spine adapter now asks only for
  `p_head≤t/10` in the one-sided zero-left case, and `q_head≤t/10`
  in the one-sided zero-right case. The root and both-zero cases are
  unchanged; the product and wide-child inputs remain eliminated from
  this adapter.
- Current source blob: `da17c7ad44dfde34373bae23c96af4524d1ed4d9`;
  current main head: `3dc61ef8faac4f43d69eb3809af0a0e7a8404caf`.
  The change is pending a new local `lake build`. The most recent
  user-confirmed green head remains `63d6881763e6b549ecb69c01388fb725a10972dd`.
### Split zero-spine HKA using opposite-spine mixed survival (pending rebuild, 2026-12-03)

- Further source work replaces the monolithic zero-spine endpoint HKA lemma
  with two independent estimates in `WeightedTopRunBridgeWide.lean`.
- In the one-sided zero-left case, the endpoint is the final right child on
  the positive right spine. Its final parent edge and
  `weightedRunSpinePaths_rightBranchChildBounds` give
  `1560 * q_head * p_head^2 ≤ n`. In the mirror zero-right case, the final
  left-spine edge gives `1560 * p_head * q_head^2 ≤ n`.
- The new private theorem `weightedRun_zeroSpineK_of_mixedSurvival` uses
  that mixed bound, the orientation `y≤x`, and `K^2=4xy+1` to prove the
  K half of HKA directly by fourth powers. The endpoint K estimate no
  longer depends on the small-axis hypothesis or on the old product-50
  side condition.
- The separate `weightedRun_zeroSpineDepth_of_smallAxis` proves only the
  depth half from `x≤t/10`. The conditional adapter now obtains K from the
  last edge of the opposite spine and uses the remaining scalar input
  solely for depth. The root cases continue to use
  `mkRoot_weightedHKA_wide`; the both-zero case is unchanged.
- This is a proof decomposition, not a closure of the residual. WP1 still
  requires deriving, under the corresponding fire condition,
  `p_head≤t/10` for a zero-left spine and `q_head≤t/10` for a zero-right
  spine. The opposite-spine mixed estimate alone does not imply either
  scalar depth bound.
- Source commits:
  - `a29d03a076c6a40e6136d84ac0aa924b1b651936`: introduce separate K and
    depth lemmas.
  - `8d273b865821eb551029b049620c5ea86eb09875`: apply opposite-spine
    final-edge survival bounds in both asymmetric endpoint cases.
  - `91b146242854e992d005862a0d055850b17fb8f1` and
    `8d824af34303e4c302f229423362bc7376f52c1f`: positivity and doc fixes.
  - `fe7220a74b1d9f6d6444a1aff8726cc55afb1424`: remove an unused
    depth-lemma parameter.
- Current source blob: `aef7167b0674d0a34746b23d37b40824c79643a4`;
  current main head before this roadmap entry:
  `fe7220a74b1d9f6d6444a1aff8726cc55afb1424`.
  The source changes are pending a new local `lake build`; no CI run or
  status check is available. The last user-confirmed green head remains
  `63d6881763e6b549ecb69c01388fb725a10972dd`.
### Repair mixed-survival Lean elaboration diagnostics (pending rebuild, 2026-12-03)

- The user's build log for the mixed-survival HKA extension identified five
  localized source problems in `WeightedTopRunBridgeWide.lean`: two
  consecutive docstrings before one theorem; an untyped nonnegativity
  argument and a coefficient comparison in the fourth-power K estimate;
  multiplication-order normalization in the depth cube bound; dependent
  rewrites through `P : WeightedRunSpinePaths n C N`; and untyped pair
  notation for the assembled endpoint HKA conjunctions.
- Source commit `903ae9d66ca7f4c953a2d958380321c3c41f99a7` addresses those
  diagnostics by removing the duplicate docstring, typing the scalar
  nonnegativity and comparison explicitly, proving the cube-bound
  normalization by `nlinarith`, projecting `Node.F` first and then applying
  `congrArg Farey.p/q` to avoid rewriting the dependent path structure,
  and supplying explicit conjunction types for both endpoint cases.
- These edits are targeted to the exact reported goals. They have not yet
  been confirmed by a new local `lake build`; no claim of green compilation
  is made for this revision.
- Current source blob: `2ca7a76534c00278a9600ad46e184cd1b8d4a84d`;
  current main head before this roadmap entry:
  `903ae9d66ca7f4c953a2d958380321c3c41f99a7`. The last user-confirmed
  green build remains at `63d6881763e6b549ecb69c01388fb725a10972dd`.

### Repair the mixed-survival follow-up elaboration errors (2026-12-03)

- The next local build exposed three further Lean elaboration mismatches in
  `WeightedTopRunBridgeWide.lean`. They are normalization issues, not new
  mathematical obligations:
  - the K fourth-power estimate had a left-associated product in the goal
    but the helper inequality had the product grouped as
    `25 * (x^2 * y^2)`; an explicit ring-normalized equality now bridges
    those forms before applying monotonicity;
  - the two zero-index depth projections retained the index contribution
    `3 + (0 : ℝ)`; `simpa` now normalizes that to the endpoint lemma's
    `3`.
- Source edit committed separately after the previous source revision.
  These repairs are awaiting the user's next local `lake build`; no
  compilation claim is made here.
- **WP1 status remains incomplete.** The endpoint HKA construction and
  the opposite-spine mixed-survival K estimate are now isolated, but the
  universal descendant-data provider still depends on proving the two
  fire-conditional one-sided depth inputs:
  `P.leftLength = 0 < P.rightLength → FireCol n N → p_head ≤ t/10`,
  and its mirror
  `P.rightLength = 0 < P.leftLength → FireRow n N → q_head ≤ t/10`.
  None of the recent elaboration repairs proves either inequality. The
  last user-confirmed green build remains
  `63d6881763e6b549ecb69c01388fb725a10972dd`.

### WP1 proof-design checkpoint: do not chase the small-axis bound in isolation (2026-12-03)

- Rechecked the actual strip criterion and entry data. `FireCol` is the
  column-strip test after `strip1`; under the upper-root exclusion,
  `strip2_g_le` turns it into the lower-root slack inequality
  `gOf ≤ -Phi(n,p,K,eps1)`. The right-child entry lemma records
  `gOf = eps1 - 1 - theta` with `0 ≤ theta ≤ 1` and `eps1 > 0`.
- In the asymmetric case `P.leftLength = 0 < P.rightLength`, the head is
  a right child: its `p)-coordinate is the parent's `D), while the
  opposite right-spine last edge gives only
  `1560 * q_head * p_head^2 ≤ n`. This is enough for the separate
  `K)-bound, but by itself it does not give `p_head ≤ t/10`; since
  `q_head` can be small, the bound scales only as
  `p_head ≤ sqrt(n/(1560*q_head))`.
- The mirror asymmetric case has the same issue. The new fire/slack
  information must be used together with endpoint geometry or the needed
  top/right-corner conclusion must be reproved directly. The current
  conditional constructor's `t/10) premise is therefore a proof-design
  target to reconsider, not an inequality to keep trying to discharge from
  mixed survival alone.
- No claim is made that the premise is false under all branch/ancestry
  hypotheses; only that the existing mixed-survival lemma does not establish
  it. The next WP1 step is to replace the zero-length-head HKA dependency
  with a direct asymmetric endpoint-corner argument, or prove a genuinely
  stronger fire-plus-ancestry estimate.

### WP1: the zero-length-head depth premise is FALSE; interface replaced (build-confirmed green by user, 2026-12-03)

- Exact-integer runs of `weighted_sladkey.py` (n = 1e12 … 1e17) at branch nodes that are
  `child2` of a branch parent with `FireCol` show `p^3/n` up to ≈ 0.04 (`p ≈ 0.34 t`), so the
  `p_head ≤ t/10` premise is unattainable, and the Lean depth field `3 < (4/5)·√√(pn)/p`
  fails at index 0 for ≈ 40 % of those nodes (5069 / 12344 at n = 1e17). The K field
  (`2/5`) and `UpperOK` hold at every one. `FireRow` never fires at left-child branch heads.
- Index 0 of the depth/K fields is used only by the final no-second-strip step
  (`hAp`/`hRhoP` in `weightedRegionSpec_branch_eq_children_of_spines_of_fireBounds`);
  `left_spine_one_strip` never uses j = 0 and `UpperOK` comes from `OffInv` + `BoxAt'`.
- Change (`WeightedTopRunBridgeWide.lean` only): `WeightedRunSelectedSpineData.leftHKA/rightHKA`
  are now `(old HKA) ∨ (leftLength = 0 ∧ n < (postStrip n N).H 1 (postStrip n N).h)`
  (mirror for the right). The wide induction consumes the corner conclusion directly and
  always uses `weightedRegionSpec_branch_eq_children_of_shifted_tangent` (the `hAny` split
  is gone). `…_conditional` now takes `hLeftZeroTop` / `hRightZeroRight` instead of the
  `t/10` premises; the dead private K/depth lemmas were deleted.
- **WP1's remaining obligation is now a TRUE statement:** for a non-root zero-length head that
  is a child of its parent, `FireCol n N → n < (postStrip n N).H 1 (postStrip n N).h`
  (empirically 0 failures at branch nodes). Proof idea: use the right-child entry
  `g = eps1 − 1 − θ > eps1 − 2` plus `p^3 ≤ c·n` (c ≈ 0.05 empirically; threshold ≈ 1/16–1/25,
  tight) instead of `3 + j` depth. Not yet proved; not yet built.

### WP1 shifted-spine interface rewrite: user-confirmed green build (2026-12-03)

- The user has confirmed that the Claude rewrite at source commit
  `0457cc9feb58b2b9af94f6e90b47958c961cf040` builds successfully.
- The rewrite removes the false zero-length index-0 HKA/depth requirement and
  routes the wide induction through shifted-tangent branch decomposition.
  This is a valid structural simplification, but it does **not** finish WP1:
  the two endpoint-corner facts are now explicit inputs
  (`hLeftZeroTop`, `hRightZeroRight`) to
  `weightedRunSelectedSpineData_of_branchEndpointChildSurvival_conditional`.
  The top-level selected-spine provider still needs actual proofs of those
  facts; the empirical probe does not supply them.
- Current mathematical focus: prove the zero-length right-child corner
  directly from its entry geometry and the fired-strip condition, or identify
  any further genuinely necessary branch invariant. Do not reintroduce the
  disproved `t/10` / index-zero depth hypothesis.
- Source commit is user-build-confirmed; no new WP1 corner theorem has been
  proved by this interface change.

### WP1: prove the fired zero-left endpoint corner from the branch split (pending rebuild, 2026-12-03)

- The user confirmed a green build for Claude's endpoint-interface rewrite
  at source commit `0457cc9feb58b2b9af94f6e90b47958c961cf040`.
- New source commit `ed48b7753ca65961a771801c37c340e6b3d273b8` removes the
  explicit `hLeftZeroTop` premise from
  `weightedRunSelectedSpineData_of_branchEndpointChildSurvival_conditional`.
  Its non-root case (left spine length zero, right spine positive) now proves
  the top-corner exclusion internally.
- The proof uses the actual branch split coordinate (u_4). Its identity
  (u_4+arepsilon_1-1=u_{4,mathrm{raw}}-2sqrt{pn}), with (u_4ge1),
  together with `u4Raw_box`, gives
  [
    arepsilon_1 le
    rac{(sqrt{sqrt{pn}}/p)^2}{4(D/p)}.
  ]
  The Farey identity (D=p+q+K), (K^2=4pq+1) then gives
  (2sqrt{D/p}-K/(2p)>2). Feeding this scale inequality into
  `phi_ge_scaled` yields (Phi_p(arepsilon_1)>2arepsilon_1).
  The right-child entry formula (g=arepsilon_1-1-	heta),
  (0le	hetale1), gives (g_{mathrm{post}}gearepsilon_{1,mathrm{post}}-3);
  a hypothetical second column strip gives the opposite inequality via
  `strip2_g_le), a contradiction.
- This avoids the false (t/10) premise, the failed index-zero depth bound,
  and the proposed empirical (p^3le c n) hypothesis. It also does not need
  the mixed-survival (K)-estimate.
- The mirror right-zero case (`hRightZeroRight`, left-child head with a
  fired row strip) is **not proved by this change** and remains the outstanding
  WP1 endpoint obligation. This source patch is awaiting the user's local
  `lake build`; no compile claim is made for it.


### WP1: repair zero-left endpoint proof elaboration failures (pending rebuild, 2026-12-03)

- Source commit `7208e8792f9e1a9a11c0243db84218725d2ab731` repairs the current
  local diagnostics in `WeightedTopRunBridgeWide.lean`; the preceding proof
  repair is `5d51f405ce56bdf33fd3081493e24ebb34862d3a`.
- The gap identity `u4 + eps1 - 1 = u4Raw - 2*sqrt(p*n)` is now
  normalized through an explicit cast-aware calculation. The square-root
  factor identity rewrites `p*n` in the reverse direction, and the raw-box
  product is reassociated before applying that identity. The product
  monotonicity step now supplies the required nonnegativity of `4*x`.
- In the strip-function estimate, the quotient inequality is converted to
  the correctly ordered product inequality; the Farey coordinates' integral
  lower bounds `p,q ≥ 1` are supplied where strict positivity alone was too
  weak; square-root squares are handled by separate left/right identities.
- In the zero-left endpoint, the `step_branch_R_le` raw-coordinate identity
  is introduced before identifying the split coordinate with `u4of`.
  `rightStart_offsetBounds` now receives its required raw-coordinate
  equality, not the separate positivity fact.
- These are local elaboration/proof repairs to the internally proved
  zero-left corner; they do not close the mirrored zero-right endpoint
  obligation (`hRightZeroRight`). The user has not yet rerun `lake build`;
  this patch is **pending local build confirmation**. WP1 remains incomplete.


### WP1: follow-up factorization and inequality-order repairs (pending rebuild, 2026-12-03)

- Source commit `9af5751a1590e538b6f49a269208c01418ce412c` addresses the
  next user's build report:
  - avoids rewriting the product `p*n` inside a differently associated
    expression; an explicit `(2*x)^2 = 4*p*n` lemma now bridges the
    square-root identity to the difference-of-squares factorization;
  - supplies `0 ≤ raw - 2*x` as the upper-right nonnegativity premise
    required by `mul_le_mul` (it follows from `eps1 > 0` and the gap bound);
  - makes the `field_simp` / `ring` sequence tolerate `field_simp`
    closing the goal by itself; and
  - renames the unused theorem parameters `ht` and `ht3` to `_ht`
    and `_ht3`, respectively.
- The reported `No goals to be solved` was at the trailing `ring` after
  `field_simp`; the guarded tactic sequence addresses that linter/build
  failure. The unused-parameter warnings are cleaned up as well.
- No local Lean build has been run after this commit. The zero-left endpoint
  remains pending local build confirmation, the mirrored zero-right endpoint
  remains an explicit input, and WP1 is not complete.

## Lemma R: `escape_of_cube` now proved on paper and in Lean (unbuilt)
- With rho = sqrt(n/D), A = K+2p, B = p+K, t5 = A*rho + x (0 < x <= 1): t^2 - 4pn = rho^2 + 2xA*rho + x^2
  exactly (uses A^2 = 4pD + 1, n = D*rho^2).  d2 >= 1 iff S(t5+2) - S(t5) >= 2B.
- b^2 - a^2 = 4A*rho + 4x + 4, and a <= sqrt(rho^2 + 2A*rho + 1) since x <= 1, so it suffices that
  B*sqrt(rho^2 + 2A*rho + 1) <= A*rho + 1 - B^2.  Squaring gives the quadratic
  (A^2-B^2) rho^2 - 2A(2B^2-1) rho + (B^4 - 3B^2 + 1) >= 0, implied by rho >= 2A(2B^2-1)/(A^2-B^2).
- That threshold is <= 3.44 D for all D >= 50q (asymptotically 8(1+s)^2/(3+s) * D with s = sqrt(q/D),
  i.e. 3.318 D at D/q = 50; the +1 terms only help).  rho >= 3.44 D  <=>  16 (0.86)^2 D^3 <= n.
- No monotonicity-in-t5 lemma and no Taylor estimate needed.  Remaining open: `RightHeadDeltaFloor`.

## Lemma R: the 0.86 floor is false; the right open hypothesis is `RightHeadThreshold`
- Real wide-right-child parents (v5 >= 11, wR > 10) reach D^3/n = 0.0892 at D/q ~ 171 (v5 = 11, u5 = 2),
  above the 0.0845 that RightHeadDeltaFloor (kappa = 0.86) allows.  Lemma R itself is not affected:
  escape_of_thresh needs only 2A(2B^2-1) <= (A^2-B^2) sqrt(n/D), i.e. D^3/n <= ((3+s)/(8(1+s)^2))^2,
  s = sqrt(q/D) (0.0908 at D/q = 50, 0.110 at 171, 0.1406 as D/q -> inf).
- Margin (A^2-B^2) sqrt(n/D) / (2A(2B^2-1)) on 11.2M real nodes, n in [1e11,1e14]: min 1.1115 (at D/q ~ 178).
- Exact chain bookkeeping (T_k = branch point, t_min = 2 sqrt(p n), e = T - t_min, c1 = left offset):
  y_k := T_k - c1_k = e_k + phi_{k-1} - delta_{k-1}, phi = frac(g(t5)), delta = V''x5^2/2;
  u4_k >= 1  <=>  y_k >= 1.  Delta/e = (T + t_min)/(Q + 2 sqrt(q n)) ~ sqrt(p/q).
  Observed floor of e: 0.911 at s ~ 13 (forced by v5 >= 11), 0.93 (s in 14..20), 1.02 (20..40), 1.09 (> 40).
  Open: a proof that this floor persists (the cap on c at large s is not yet explained by an invariant).

## Lemma R: what actually caps c (chain follower, n up to 1e30, s up to 140; `lemmaR_chain.py`)
- 4.4M chain nodes (chain follower from a chosen root, n in [1e14,1e30], s = sqrt(D/q) up to 140):
  0 RightHeadThreshold violations; margin min 1.125 (s~13), >= 1.34 for s >= 20.  min e(s) is smooth and increasing.
- Chain termination reasons (1500 chains): v6 >= h 92%, u4 <= 0 7%, small w/h 0.5%.  The lowest-e node at every s
  has u4 = 1 AND h - v6 = 1 (100% of the 200 lowest, s~10..80).  So the binding constraint is the integer
  condition v6 = u4 + v4 < h, h = previous v5 (the left edge of P's cell is the lattice point Z5' = (0, h)).
- Exact reformulation: v6 < h  <=>  V(u4) < h - u4  <=>  L3(X_{t4}) < c1 + c2 + h, L3 = L1 + L2, whose minimum
  along the curve is at the branch point T (value T + Q).  With y = T - c1, Q - c2 = Delta + 1 - eps2 and
  h = v5' = Delta' - phi' - x5' - eps2 + 1 + delta', second order terms delta = V'' x^2 / 2:
      (Delta' - Delta) - e  >  2 phi' + x5' + delta4 - 2 delta'  =  2y - 2e + x5' + delta4 .
  Using Delta' - Delta = e (2 + 1/(s-1)) and y >= 1 (u4 >= 1):  e (3 + 1/(s-1)) > 2 + x5' + delta4.
  Asymptotically e > 2/3, i.e. c < 9/64 = 0.1406, which equals the s -> infinity limit of the escape threshold.
  Not yet sufficient at finite s (needs a lower bound on x5' + delta4, which comes from the previous step's own
  survival condition); the extremal data (e = 0.919 at s = 13) needs x5' + delta4 ~ 0.77.
- Next: bound x5' (equivalently frac(y_{k-1})) using the survival condition one step earlier, i.e. a 2-step
  recursion in (y_k, phi_k); a finite-state / interval argument over (y, phi) may close it.

## Lemma R: the chain model closes (Dec 4; `lemmaR_dp.py`)
- Four node-level facts, all checked on real chain nodes (3.85M consecutive pairs, n in [1e14,1e26], s up to 90):
  (S) survival v6 < h:  Delta_{i-1} - Delta_i + e_i > 2 y_i + x5_{i-1}   (min slack +0.0003, no error term needed)
  (U) u4 >= 1:          y_i >= 1
  (X) by definition:    x5_i = ceil(y_i) - y_i, y_i = T_i - c1_i, x5 = c1 + u5 - T
  (W) width v5 >= 11:   Delta_i >= v5_i - 1 + x5_i - eta,  eta <= 0.123 observed (0.082 at v5 = 11)
  Delta = sqrt(4qn + n/D) - 2 sqrt(qn).  The chain data (p, K, D, e, Delta) are deterministic in (q, p0, n).
- Model: propagate x5_lo along the chain (start: free), ymax = (Lambda - x5_lo)/2, chain dies if ymax <= 1,
  x5_lo <- max(0, 2 - ymax); a node can be wide only if Delta >= 10 + x5_lo - eta.
- Result: min margin (A^2-B^2) rho / (2A(2B^2-1)) = 1.0118 (eta = 0.125, q = 1), 1.0097 (q = 1000),
  still >= 1.003 at eta = 0.3.  Extremal: s ~ 14.4, e ~ 0.81, Delta ~ 10.9, x5_lo ~ 1 (node barely survives,
  y ~ 1, so x5 ~ 1, so (W) forces Delta ~ 11 rather than 10).
- The earlier dip below 1 (0.971 at s ~ 13) came from using Delta >= 10 in place of (W): the +x5 term matters.
- Chain starts must be realistic: roots have p0/q = a1/(a1-1) <= 2, left children have p0/q < 1.  With
  p0/q up to 80^2 and x5 free at the start the model fails (0.86), so the proof must use p0/q <= 2.
- Real-node minimum is 1.11; the model gives up about 0.1 (drops phi, eps2, delta terms and integrality of D).
- Route to Lean: replace `RightHeadThreshold` by the four facts (S),(U),(W) plus the chain recursion, and prove
  the margin bound from them.  (S) and (W) are exact lattice statements; the bound itself is a two-parameter
  real inequality (s, n/q^3), thin margin (~1%), so it likely needs an explicit induction invariant on x5_lo
  rather than interval arithmetic.

## Lemma R: two-step window (Dec 4; `lemmaR_window.py`, Lean `WeightedRightHeadWindow.lean`, unbuilt)
- Worst chains in the DP model: the extremal node is the LAST node of its chain; x5_lo is 0 until the last
  2-3 nodes.  Restarting the DP k nodes before the final node with x5 free gives min margin 0.844 (k = 1),
  1.0043 (k = 2), 1.0071 (k >= 3).  So two previous nodes suffice.
- With x5_{i-2} >= 0 only, (S),(X) at i-1, (S),(U),(X) at i and (W) at i give, by pure linear arithmetic,
    (d) Lam_i + Lam_{i-1}/2 > 4        (f) Delta_i + Lam_i/2 + Lam_{i-1}/4 > 13 - eta
  (no case split on ceil: x5 >= 2 - y always holds).  Lean: `window_linear`.
- Exact finite-q chain formulas, nodes passing (d),(f), eta = 1/8: min margin 1.0099 (q=1), 1.0092 (q=2),
  1.0046 (q=5), 1.0063 (q=100, 1e5); extremal s ~ 14.5, Delta ~ 10.9.
- q -> infinity model (s steps by 1, Delta = I/s^2, e = I/(s^2(s-1)), Lam = I (3s-2)/(s^2(s-1)^2)),
  margin >= 1  <=>  I >= Istar = 2(s+1)^2 s^2/(3s+1).  All of (d),(f) are linear in I, so:
    regime S (s >= 29/2):  Istar*(a(s)+a(s-1)/2) <= 4   <=>  3s^4 - 50s^3 + 99s^2 - 24s - 32 >= 0  (root 14.4202)
    regime W (s <= 29/2):  Istar*(1/s^2+a(s)/2+a(s-1)/4) < 103/8  <=>
                           16s^5 - 321s^4 + 1402s^3 - 1937s^2 + 444s + 412 < 0 on (3.0327, 14.6289)
  Overlap [14.42, 14.63]; switch at 29/2.  Asymptotically (d) gives e >= 8/9, margin -> 4/3.
  Lean: `polyS_pos` (shift, positive coefficients), `polyW_neg` (6 interval pieces), `identS`, `identW`,
  `model_threshold`.
- Still open: (1) exact finite-q version (replace model formulas; budget about 0.5% in margin, the q = 5
  case is tightest); (2) proofs of (S) and (W) from the lattice definitions.

## Lemma R: node facts (S), (W) and eps2 >= 0 proved on paper (Dec 4)
Setup.  Cell coordinates t = L1 = u + c1, s = L2 = v + c2; with X = b2 t - b1 s, Y = a1 s - a2 t (det 1)
one has t = a1 X + b1 Y, s = a2 X + b2 Y, L3 = t + s, and the curve XY = n is s = g(t) =
(K t - sqrt(t^2 - 4pn))/(2p), convex (g'' = 2n/(t^2-4pn)^{3/2} > 0) and decreasing.  min L_j on the curve is
2 sqrt(p_j n) (AM-GM).  Branch point T (g'(T) = -1, L3 minimal): T = A rho, Q = g(T) = (K+2q) rho,
T + Q = 2 sqrt(p3 n), T^2 - 4pn = rho^2, g''(T) = 2 sqrt(D^3/n).  u4 = floor(T) - c1 = floor(y),
t5 = floor(T) + 1, x5 = t5 - T = floor(y) + 1 - y in (0,1].  Write S5 = floor(g(t5)) = g(t5) - phi,
g(T + x) = Q - x + delta5(x), G(T' - d) = Q' + d + delta4 (child curve), delta4, delta5 >= 0 by convexity.

(eps2 >= 0)  c2 + 1 > 2 sqrt(q n) for every node.
- Root: c2 = a2 x2 + y2, y2 = floor(n/x2), so c2 + 1 > a2 x2 + n/x2 >= 2 sqrt(a2 n).
- Left child: c2' = c1 + c2 + v6 = t4 + floor(g(t4)) > t4 + g(t4) - 1 >= (T + Q) - 1 = 2 sqrt(p3 n) - 1.
- Right child keeps c2; the row strip only increases c2.

(S)  If node i (right child of i-1) passes v6 < h then Lam_i > 2 y_i + x5_{i-1} + delta4_i + sigma_c.
- Row strip keeps c2 + h = S5_{i-1}.  So v6 < h  <=>  floor(y) + floor(G(t4')) < S5, and
  floor(y) + floor(Q' + frac(y) + delta4) = floor(y + Q' + delta4), so exactly  y_i + Q_i + delta4_i < S5_{i-1}.
- c1_i = c1 + c2 + u7 (+ sigma_c column strip) = t5 + S5 + sigma_c, and 2 sqrt(p_i n) = T_{i-1} + Q_{i-1},
  so y_i = e_i + phi_{i-1} - delta5_{i-1} - sigma_c  (exact).
- S5 = Q_{i-1} - x5_{i-1} + delta5_{i-1} - phi_{i-1}, and Q_{i-1} - Q_i = Delta_{i-1} - Delta_i.  Substituting gives (S).
  Real nodes: Lam - 2y - x5_prev - delta4 >= 0 on 2.2M nodes.

(W)  v5_i >= 11  ==>  Delta_i > 10 + x5_i - delta5_i(x5_i).
- v5 = floor(g(t5)) - c2 <= g(t5) - c2 < Q - x5 + delta5 - 2 sqrt(qn) + 1 = Delta + 1 - x5 + delta5 by eps2 >= 0.
- x - delta5(x) = Q - g(T + x) is increasing (g' > -1 past T), so x5 >= x5_lo gives Delta > 10 + x5_lo - delta5(x5_lo).
- Size of delta5: delta5(x) <= delta5(1) ~ sqrt(c) - O(c), not g''(T)/2 = sqrt(c), because g'' falls fast on
  [T, T+1] (rho^2 vs 2 A rho are comparable).  Observed max 0.2007; model extremal 0.213.  The bound
  sqrt(c) x5^2 is too weak: window min margin 0.9991.  With the exact delta5 the window min margin on exact
  finite-q chains is 1.0026 (q = 100) to 1.0066 (q = 2).
- A priori bound for regime W: x - delta5(x) >= 0 gives Delta > 10, so (model) sqrt(c) = s/(4 Delta) < s/40,
  and for s <= 14.425 that gives delta5(1) <= 0.225 < 1/4.

(U), (X) are by definition.

Lean `WeightedRightHeadWindow.lean`, revised (unbuilt): `model_threshold` now takes any eta <= 1/4 and switches
at s = 577/40.  The regime S root is 14.4202 and the regime W root at eta = 1/4 is 14.4288, so the overlap is
narrow.  `polyW_neg` uses 11 interval pieces; the last piece's termwise bound is 6.19.

Remaining for Lemma R:
1. Exact finite-q replacement of the model formulas (s_i - s_{i-1} not exactly 1, Delta and e not exactly I/s^2
   and I/(s^2(s-1))), with an error budget of about 0.5%.
2. Formal versions of (S), (W) and eps2 >= 0 against the Lean tree definitions.
3. The delta5 <= 1/4 bound (paper argument above, stated in the model).
