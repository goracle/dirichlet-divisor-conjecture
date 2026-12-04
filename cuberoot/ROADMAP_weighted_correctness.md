# Roadmap: Lean correctness proof for the weighted Sladkey evaluator (A078567)

Audience: anyone pushing to this repo (ChatGPT, Claude, the owner). Lean paths are relative to
`DirichletDivisor/DirichletDivisor/Sladkey/`. Math notes, experiments and Python live in `cuberoot/`.

**This file is the current state only.** The chronological working log (build repairs, dead ends,
per-commit notes) is archived in `ROADMAP_weighted_correctness_LOG.md`. When you finish or block a
piece of work, update section 2 and section 3 of THIS file in the same commit; put blow-by-blow detail
in the log, not here.

Last consolidated: 2026-12-04, repo head `00b349d`. Last owner-reported build: green on 2026-12-04
(owner reported it at the start of the review; the exact commit was not pinned).

## 0. Goal and scope

Prove in Lean that the default weighted evaluator computes A078567:

    (weightedEvaluateDefault n : ℝ) = weightedDivisorTarget n      -- Σ_{m≤n} d(m)(n+1−m)

for all n ≥ N₀ := 1562500000000^3 (≈ 3.8·10³⁶), with no `hstep` hypothesis. Together with the
already-proved Θ(n^(1/3) log n) operation count this is the full statement.

N₀ is forced by `rootLoop_head_rootDataWide` (needs t ≥ 1.5625·10¹²). Small n is out of scope of the
Lean theorem and must be stated as such in the final docstring. Do not silently change N₀; it must be
identical in the correctness and complexity statements.

## 1. Ground rules

- No `sorry` / `admit` / `axiom` (checked 2026-12-04: none in the repo). If something cannot be proved yet,
  make it an explicit hypothesis of a theorem and list it in section 3.
- Keep new hypotheses minimal. Never add one just to make a goal go through unless it is also listed in section 3.
- Each commit should leave `lake build` green; the owner runs all builds. Do not run her pipeline.
- Prefer Lean statements over any PDF dated before 2026-11-29 10:43. Stale PDFs: `upper_bound_status`,
  `upper_bound_theorem`, `lean_roadmap`, `weighted_sladkey_notes`, and §2 of `a078567_lean_summary`
  (they list (DL)/(SL)/TreeHq as open or complexity as open; the Lean supersedes them).
- Do not pivot to `C1 = 3` (`SurvHexLoopC3.lean`); `rootLoopFullSum` and the Θ theorems are hardwired to
  `rootLoopXMin` (C1 = 1). Emergency fallback only.

## 2. Status by work package

| WP | Content | Status |
|----|---------|--------|
| (complexity) | `weightedEvaluateDefaultOperationCount_theta_rpow` (`WeightedRootLoopComplexity.lean`), n ≥ N₀ | DONE, unconditional |
| (target) | target identities, reflection formula, `weightedS1+S2+S3 = sqrtHalfRegion` (`WeightedTarget.lean`, `WeightedTop.lean`); reduction `weightedEvaluateDefault_eq_weightedDivisorTarget_of_stateStepExact` (`WeightedTarget.lean:468`), conditional on `hstep` | DONE (conditional on `hstep`) |
| local exactness | `weightedRun_eq_regionSpec_of_certificate`; `weightedTopStepExact_of_sqrtState_certificate` (`WeightedTopRunBridge.lean:446`) | DONE |
| WP2 | tail-root certificates: `rootLoop_tail_weightedRunCertificate` and exactness, every emitted tail root (`WeightedTailNodeCorners` etc.) | DONE |
| WP3 | reachable state ⇒ root index: `weightedTopSquareRootState_rootLoopIndex`, `..._activeNode_eq_rootLoop` (`WeightedTopRunBridgeWide.lean`) | DONE |
| WP1 | certificates for head roots s ≤ ⌈t/11⌉ | wiring theorem `weightedRunCertificate_of_rootDataWide` written in `WeightedHstep.lean` (UNBUILT); Lemma R (2.2) wiring open |
| WP4 | discharge `hstep` from WP1 + WP2 + WP3 | `rootLoop_weightedRun_eq_regionSpec`, `weightedTop_hstep` written in `WeightedHstep.lean` (UNBUILT) |
| WP5 | final theorem `weightedEvaluateDefault_correct`, combined correctness + Θ statement, docstring, `a078567_lean_summary` update | theorems + docstring written in `WeightedHstep.lean` (UNBUILT); add the import to `DirichletDivisor.lean`; summary PDF/tex not updated |

### 2.1 WP1 in detail

Framework (all build-confirmed unless noted):

- Wide certificate induction `weightedRunCertificate_of_spineDataWideBoxG` over the paired source-spine
  contexts `LCtxWideBoxG` / `RCtxWideG`; root wrapper `weightedRunCertificate_of_rootDataWide_boxSpineData`
  (`WeightedTopRunBridgeWide.lean:1653`). It is branch-indexed and takes the node-data provider as a hypothesis:

      hData : ∀ M, LCtxWideBoxG n 10 0 M → RCtxWideG n 10 0 M →
        (∃ w L R, step n 10 M = .branch w L R) →
        (M.H M.w 1 ≤ n ∨ (strip1 n M).H 1 (strip1 n M).h ≤ n) →
        WeightedRunSelectedSpineData n 10 M (weightedRunSpinePaths_of_ctxWideG n 10 M hL hR)

- Cases that need no spine data: strip-free branches (both post-strip corners follow from the failed strip
  tests); leaf children via inherited-boundary constructors; narrow leaf children via the boundary-only
  constructors (`narrowLeftLeaf` / `narrowRightLeaf`); wide roots via `weightedRunNodeData_of_rootDataWide`.
- Spine data is fire-conditional: `WeightedRunSelectedSpineData` asks for left-spine HKA only when the column
  strip fires and right-spine HKA only when the row strip fires. At a zero-length head the HKA field may be
  replaced by the corner conclusion `n < (postStrip n N).H 1 (postStrip n N).h` (left) / its right mirror.
- Positive-length spines: K (`2/5`) and depth (`4/5`) bounds come from branch-child survival
  (`1560·p·D² ≤ n` via `left_child_B` / `right_child_B`), with the endpoint K inherited from the previous parent.
- Zero-length cases: wide root uses `mkRoot_weightedHKA_wide`; both lengths zero forces a wide root
  (a non-root head would need p<q and q<p); zero-left non-root head proves its fired top corner internally from
  the right-child entry/split geometry; zero-right: a fired row is impossible, via
  `weightedLeftChild_firstRowOutside` at the last left-spine parent (commit `744d472`, removes `hRightZeroRight`).
- Head epsilon/offset bounds from ancestry: `weightedRunSpinePaths_headEntryBounds_of_branch`.

**2026-12-04 update: wiring written (unbuilt).** `WeightedHstep.lean` instantiates `hData` with the provider below
(t taken from `RootDataWide`) to get `weightedRunCertificate_of_rootDataWide`, then WP4/WP5 on top of it. If it builds,
WP1's non-Lemma-R content is closed. Whether Lemma R is on the critical path is now THE open question (2.2, item 5).

**Key observation from the 2026-12-04 review:**
`weightedRunSelectedSpineData_of_branchEndpointChildSurvival_conditional` (`WeightedTopRunBridgeWide.lean:3859`)
now takes only `n C N P t hC hn _ht _ht3 hn6 hBig hBranch` and returns `WeightedRunSelectedSpineData n C N P`.
No analytic premise remains in its signature, and nothing in the repo calls it yet. If it compiles as stated,
the `hData` hypothesis of the root wrapper is discharged by instantiating it with t := n^(1/3) (needs
`n = t^3`, `20000^3 ≤ n`, `10^6 ≤ n`, all implied by n ≥ N₀). Concretely the next WP1 step is a wiring theorem,
e.g. `rootLoop_head_weightedRunCertificate`, giving the certificate at each head root with only `RootDataWide n N`
and `0 < n`. The older roadmap text saying "the universal provider is still missing" predates the zero-right
elimination and was not updated; treat it as stale until someone confirms the signature above.

Superseded / disproved (do not retry):
- Zero-length head premise `p_head ≤ t/10` and the index-0 depth bound: FALSE (p³/n reaches ≈ 0.04; depth field fails at ~40% of such nodes at n = 1e17).
- "A branch endpoint's two children are both wide (`step_branch_dims`)": incorrect; that lemma bounds the parent's post-strip dimensions only.
- `RightHeadDeltaFloor` with κ = 0.86 (`D³/n ≤ 0.0845`): violated by real nodes (reaches 0.0892 at D/q ≈ 171). Kept only because `lemmaR_band` composes it; the correct hypothesis is `RightHeadThreshold`.
- Pivoting to `C1 = 3`, and inducting naively from `mkRoot_weightedHKA_wide` (first-child K bound is not a routine consequence).

### 2.2 Lemma R (right-child head: escape after the column strip)

Statement used in Lean: `RightHeadThreshold`  ⟹  `g(t5) − g(t5+2) ≥ 1` (`escape_of_thresh`,
`WeightedRightHeadEscape.lean`), where `RightHeadThreshold` is
`2A(2B²−1) ≤ (A²−B²)·sqrt(n/D)`, A = K+2p, B = p+K, D ≥ 50q. Equivalent form: `D³/n ≤ ((3+s)/(8(1+s)²))²`,
s = sqrt(q/D) (0.0908 at D/q = 50, 0.140 as D/q → ∞).

Evidence: on 11.2M real nodes (n ∈ [1e11,1e14]) the margin `(A²−B²)·sqrt(n/D) / (2A(2B²−1))` has minimum 1.1115;
on 4.4M chain nodes (n up to 1e30, s up to 140) there are 0 violations, minimum margin 1.125.

Proof route (paper): on a right chain the binding constraint is the integer condition `v6 < h` with `u4 = 1`.
Four node facts, all checked on real chains:
(S) survival: `Λᵢ > 2yᵢ + x5ᵢ₋₁ + δ4ᵢ + σ`, where `Λᵢ = Δᵢ₋₁ − Δᵢ + eᵢ`;
(U) `u4 ≥ 1` ⇔ `yᵢ ≥ 1`;
(X) `x5ᵢ = ⌈yᵢ⌉ − yᵢ ≥ 2 − yᵢ`;
(W) width `v5 ≥ 11` ⇒ `Δᵢ > 10 + x5ᵢ − δ5ᵢ(x5ᵢ)`.
Also `eps2 ≥ 0` (`c2 + 1 > 2·sqrt(qn)`). Paper proofs of (S), (W), `eps2 ≥ 0` are in the log (section "node facts").
Two-step window with `x5ᵢ₋₂ ≥ 0` gives the linear conditions (d) `Λᵢ + Λᵢ₋₁/2 > 4` and
(f) `Δᵢ + Λᵢ/2 + Λᵢ₋₁/4 > 13 − η`. In the q → ∞ chain model these force margin ≥ 1 with a switch at s = 577/40.

Lean inventory:

| File | Contents | Build state |
|------|----------|-------------|
| `WeightedRightHeadEscape.lean` | `branchQ/branchDelta`, `escape_core_poly`, `thresh_of_rho_ge`, `escape_key`, `escape_of_thresh`, `escape_of_cube`, `lemmaR_band` (conditional) | early part green; `escape_of_cube` proof and helpers: header says NOT YET BUILT (confirm) |
| `WeightedRightHeadWindow.lean` | `window_linear`, `polyS_pos`, `polyW_neg`, `model_lam`, `identS/identW`, `model_threshold` (η ≤ 1/4) | first version (η = 1/8) green; η ≤ 1/4 revision: header says NOT YET BUILT (confirm) |
| `WeightedRightHeadWindow3.lean` | three-node window: `window_linear3`, `polyS3_pos`, `polyW3_pos`, `identS3/W3`, `model_threshold3(_width)` | header: NOT YET BUILT |
| `WeightedRightHeadDelta.lean` | `delta5Model`, `delta5Model_le` (≤ 23/100), `model_threshold_S`, `model_threshold_width` | header: NOT YET BUILT |

All four are imported by `DirichletDivisor.lean` (lines 246–249), so a green aggregate build implies they compile.
If the 2026-12-04 build was of this head, the "NOT YET BUILT" headers are stale and should be edited.

Remaining for Lemma R:
1. Exact finite-q replacement of the model formulas (`sᵢ − sᵢ₋₁ ≠ 1` exactly; `Δ`, `e` not exactly `I/s²`, `I/(s²(s−1))`).
   Slack: two-node window 1.0043 (k = 2), 1.0071 (k ≥ 3) at worst; exact finite-q margins 1.0046 (q = 5, tightest) to ~1.01; budget ≈ 0.5%.
2. Formal (S), (W), `eps2 ≥ 0` against the Lean tree definitions (`u4`, `v6`, `c1`, `c2`, strips).
3. `δ5 ≤ 1/4` for the exact chain quantities (a priori model bound is ≤ 0.225 for s ≤ 14.425; observed max 0.2007, model extremal 0.213).
4. Chain starts: the argument must use `p0/q ≤ 2` (roots: `a1/(a1−1)`; left children: `< 1`). With free starts the model margin drops to 0.86. Chains shorter than the window need separate treatment.
5. **Wiring (undocumented until now):** no declaration outside `WeightedRightHeadEscape.lean` uses `escape_of_thresh` / `lemmaR_band`,
   and the existing docs do not say which WP1 inequality Lemma R feeds (presumably the no-second-column-strip step for right-child heads).
   Identify the consumer and state the interface explicitly before more numerics.

## 3. Open obligations (complete list)

1. Build `WeightedHstep.lean` (add `import DirichletDivisor.Sladkey.WeightedHstep` to `DirichletDivisor.lean`) and repair any tactic errors.
2. Lemma R items 1–5 above, if WP1 still depends on them after step 1.
3. (WP4) written in `WeightedHstep.lean`: `weightedTop_hstep` uses `weightedTopStepExact_of_defaultCutoff_runEq` (which already handles zero
   height/width), the WP3 identification, and the head/tail/empty split in `rootLoop_weightedRun_eq_regionSpec`. Pending build.
4. (WP5) `weightedEvaluateDefault_correct` and `_correct_and_theta` written in `WeightedHstep.lean`, with scope/index docstring. Remaining:
   add the import (`WeightedFloorProofs` is imported twice in `DirichletDivisor.lean`; harmless), refresh `a078567_lean_summary`.
5. Lean/Python fidelity: `step`/`weightedRun`/`weightedEvaluate` are matched to `weighted_sladkey.py` by inspection and testing;
   `weightedEvaluate` is `noncomputable`. A computable mirror compared on small n would close the transcription gap
   (not required for the theorem). Note `floorLinSqrt` clamps a negative discriminant to 0 where Python raises.

## 4. Repo hygiene notes (found during the 2026-12-04 consolidation)

- Auto commit `6b17af9` silently reverted two earlier roadmap edits from `acad34e`. The old file is now archived with those edits restored.
  If Auto commits copy a stale local file over the repo, this will recur; consider excluding `cuberoot/*.md` from auto-commit.
- Stale `NOT YET BUILT` headers in the four Lemma R files (if the build is green).
- `ROADMAP_sladkey_vs_polymath.md`, `STAGE01_FINDINGS.md`, and `farey_fallback_research_note_2026-11-29.*` were not reviewed here.

## 5. Definition of done

`lake build` green with no `sorry`/`axiom`, and an unconditional theorem

    ∀ n ≥ 1562500000000^3, (weightedEvaluateDefault n : ℝ) = weightedDivisorTarget n

alongside `weightedEvaluateDefaultOperationCount_theta_rpow`.
