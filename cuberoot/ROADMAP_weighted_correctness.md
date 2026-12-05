# Roadmap: Lean correctness proof for the weighted Sladkey evaluator (A078567)

Audience: anyone pushing to this repo (ChatGPT, Claude, the owner). Lean paths are relative to
`DirichletDivisor/DirichletDivisor/Sladkey/`. Math notes, experiments and Python live in `cuberoot/`.

**This file is the current state only.** Keep sections 2 and 3 synchronized with the repository in
the same commit as substantive changes. The former `ROADMAP_weighted_correctness_LOG.md` is not
present in the current repository tree; use commit history for chronology rather than linking to a
missing file.

Last consolidated: 2026-12-05. Owner-reported verification: the complete Lean build is green at
`9869d31` (2026-12-05). The subsequent benchmark-CLI change is Python-only.

## 0. Goal and scope

Prove in Lean that the default weighted evaluator computes A078567:

    (weightedEvaluateDefault n : ℝ) = weightedDivisorTarget n      -- Σ_{m≤n} d(m)(n+1−m)

for all n ≥ N₀ := 13704804^3 = 2,574,058,936,913,766,310,464 (≈ 2.574·10²¹), with no
`hstep` hypothesis. Together with the proved Θ(n^(1/3) log n) operation count this is the combined
correctness-and-complexity statement.

The standalone correctness theorem `weightedEvaluateDefault_correct` already applies for n ≥ 220^3.
The larger cutoff in the combined theorem comes from the operation-count proof (`t ≥ 13,704,804`),
not from `rootLoop_head_rootDataWide` (which only needs t ≥ 220). Small n is outside the combined
statement; do not silently change the threshold without updating both theorem interfaces.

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
| WP1 | certificates for head roots s ≤ ⌈t/11⌉ | DONE; `weightedRunCertificate_of_rootDataWide` (`WeightedHstep.lean`) |
| WP4 | discharge `hstep` from WP1 + WP2 + WP3 | DONE; `rootLoop_weightedRun_eq_regionSpec`, `weightedTop_hstep` (`WeightedHstep.lean`) |
| WP5 | final theorem `weightedEvaluateDefault_correct`, combined correctness + Θ statement and scope/index docstring | DONE; `WeightedHstep.lean` is imported by `DirichletDivisor.lean`; summary PDF remains stale |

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

**Closed by the green h-step integration (2026-12-04).** `WeightedHstep.lean` now wires
`weightedRunSelectedSpineData_of_branchEndpointChildSurvival_conditional` into
`weightedRunCertificate_of_rootDataWide_boxSpineData`, obtaining
`weightedRunCertificate_of_rootDataWide` from `RootDataWide n N` and `0 < n`. It then combines
head roots, tail roots, and empty roots in `rootLoop_weightedRun_eq_regionSpec`, identifies the active
root in `weightedTop_hstep`, and discharges the target reduction's `hstep` premise. The owner reports
the aggregate `lake build` green at repo head `9869d31`; WP1, WP4, and WP5 are therefore closed.

The provider does not use Lemma R. For positive-length spines,
`weightedRunSpinePaths_leftHKA_of_childSurvival` and
`weightedRunSpinePaths_rightHKA_of_childSurvival` derive the required K/depth estimates from
branch-child survival (the `1560 · p · D² ≤ n` bounds), with the endpoint estimate inherited from
the previous parent. The zero-length cases are handled separately: roots use
`mkRoot_weightedHKA_wide`; the fired top-corner case is proved from right-child entry/split geometry;
and a fired row is ruled out using `weightedLeftChild_firstRowOutside` at the preceding left-spine parent.

**Critical-path check:** `WeightedHstep.lean` imports the wide bridge and the tail/target modules, but
does not import or invoke `WeightedRightHeadEscape`, `escape_of_thresh`, or `lemmaR_band`.
The right-head HKA data needed by the certificate induction comes from child-survival estimates,
not the old analytic escape argument. Lemma R is consequently an independent optional result, not
an open WP1/WP4 obligation.

Superseded / disproved (do not retry):
- Zero-length head premise `p_head ≤ t/10` and the index-0 depth bound: FALSE (p³/n reaches ≈ 0.04; depth field fails at ~40% of such nodes at n = 1e17).
- "A branch endpoint's two children are both wide (`step_branch_dims`)": incorrect; that lemma bounds the parent's post-strip dimensions only.
- `RightHeadDeltaFloor` with κ = 0.86 (`D³/n ≤ 0.0845`): violated by real nodes (reaches 0.0892 at D/q ≈ 171). Kept only because `lemmaR_band` composes it; the correct hypothesis is `RightHeadThreshold`.
- Pivoting to `C1 = 3`, and inducting naively from `mkRoot_weightedHKA_wide` (first-child K bound is not a routine consequence).

### 2.2 Independent Lemma R analysis (not on the evaluator-correctness critical path)

**Status:** the conditional analytic skeleton compiles, but the standalone tree-wide Lemma R is not
proved from the actual node hypotheses. This is no longer a correctness blocker: the green
`WeightedHstep` route bypasses this lemma entirely (see §2.1). The material below records the
separate analytic route in case the stronger standalone escape statement is still useful.

Conditional interface: `RightHeadThreshold` ⟹ `g(t5) − g(t5+2) ≥ 1` (`escape_of_thresh`,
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
Also `eps2 ≥ 0` (`c2 + 1 > 2·sqrt(qn)`). Paper derivations of (S), (W), and
`eps2 ≥ 0` are historical work notes; the formerly referenced external log is not in the current tree.
Two-step window with `x5ᵢ₋₂ ≥ 0` gives the linear conditions (d) `Λᵢ + Λᵢ₋₁/2 > 4` and
(f) `Δᵢ + Λᵢ/2 + Λᵢ₋₁/4 > 13 − η`. In the q → ∞ chain model these force margin ≥ 1 with a switch at s = 577/40.

Lean inventory:

| File | Contents | Build state |
|------|----------|-------------|
| `WeightedRightHeadEscape.lean` | exact branch-point identities; polynomial core; conditional threshold-to-escape theorem; cube wrapper; `lemmaR_band` | COMPILES; actual-node `RightHeadThreshold` remains undischarged, and `lemmaR_band` retains the superseded `RightHeadDeltaFloor` condition |
| `WeightedRightHeadWindow.lean` | two-node linear window and q→∞ model threshold (`η ≤ 1/4`) | COMPILES; model theorem only, no exact finite-q tree-level closure |
| `WeightedRightHeadWindow3.lean` | three-node linear window and q→∞ model threshold | COMPILES; model theorem only, no exact finite-q tree-level closure |
| `WeightedRightHeadDelta.lean` | `delta5Model`, `delta5Model_le` (≤ 23/100), model threshold combinations | COMPILES; model width bound only |

All four modules are imported by the umbrella `DirichletDivisor.lean` and included in the
owner-reported green aggregate build. Their successful compilation does not turn the conditional
Lemma R interface into a theorem for actual tree nodes.

Remaining only if pursuing a standalone Lemma R theorem (not needed by WP1–WP5):
1. Replace the q→∞ model formulas by exact finite-q chain quantities (successive s-values do not differ by exactly 1, and
   Δ/e are not exactly their model expressions); control the remaining numerical slack rigorously.
2. Prove the node facts (S), (W), and `eps2 ≥ 0` from the Lean tree definitions.
3. Prove an exact-tree bound for `δ5` strong enough to close the window estimate.
4. Handle the actual allowed chain starts (including `p0/q ≤ 2`) and chains shorter than the window.
5. Only if a concrete downstream consumer is identified, wire the conditional escape theorem into it.
These are an independent research agenda; none is required for the top-level evaluator correctness theorem.

## 3. Open obligations

1. Refresh `a078567_lean_summary.pdf` so it records the current combined cutoff
   `N₀ = 13,704,804^3`, the standalone correctness cutoff `220^3`, and the matching operation-count
   constants. The PDF has no editable TeX/source in the repository, so this is documentation work.
2. Optional implementation-fidelity work: add a computable Lean mirror and compare it with
   `weighted_sladkey.py` on small n. The Lean correctness theorem proves the Lean evaluator's result;
   it does not by itself prove that the separate Python translation is extensionally identical.
   The Python script's exhaustive self-test compares against the exact square-root formula through
   30,000 (and brute force through 1,000). The benchmark CLI supports repeatable timing and JSON
   statistics; see §3.1. Preserve the known discrepancy that Lean `floorLinSqrt` clamps a negative
   discriminant to 0 whereas Python raises.
3. Optional independent research: close the standalone Lemma R obligations in §2.2. They do not block
   the correctness or complexity theorem.
## 3.1 Practical benchmark handoff

The two relevant thresholds are intentionally different:

- Correctness only: `N_correct = 220^3 = 10,648,000`, from
  `weightedEvaluateDefault_correct`.
- Operation-count asymptotics: `N_speed = 13,704,804^3 =
  2,574,058,936,913,766,310,464`, from
  `weightedEvaluateDefaultOperationCount_theta_rpow`.

Run the finite self-test:

```bash
python3 cuberoot/weighted_sladkey.py --selftest --max-n 30000
```

At the correctness cutoff, compare the Python Sladkey translation with the independent exact
square-root/Hoying formula. The reference loop has only about 3,263 iterations:

```bash
python3 cuberoot/weighted_sladkey.py --n 10648000 --repeat 1 --reference
```

`--repeat k` runs the complete Sladkey evaluator from scratch k times and reports
min/median/max timing. It also checks that repeated outputs agree, but that is only a
determinism check—not independent correctness verification. The optional `--reference`
runs the separate exact square-root formula once after the Sladkey run(s). Repetition is
useful only when measuring timing variation; it is unnecessary for a correctness check.

At the much larger operation-count threshold, benchmark Sladkey alone; do not pass `--reference`.
The exact square-root reference would require about 50.7 billion iterations there:

```bash
python3 cuberoot/weighted_sladkey.py --n 2574058936913766310464 --repeat 1 --json > n-speed-benchmark.json
```

The CLI automatically reports a compact, single-line progress update to stderr for large runs.
Its ETA uses the empirical runtime model

```
T(n) ≈ 300.2 seconds * (n / N_speed)^(1/3) * log(n) / log(N_speed)
```

where the 300.2-second anchor is one completed run on the owner's machine at `N_speed`.
Thus the ETA is available immediately; it is not a certified bound, and it will need a new
`--eta-reference-n` / `--eta-reference-seconds` calibration on a machine with substantially
different performance. The scaling assumption is the same `n^(1/3) log n` growth used in the
operation-count analysis. The JSON stores the exact result as a decimal string and includes
min/median/max elapsed time and structural statistics. For the large benchmark, keep
`--repeat 1` unless timing variability itself is the subject of the experiment.

Interpretation: the Lean correctness theorem proves the Lean evaluator's result. The small/medium
Python reference comparison tests the separate Python translation empirically; it is not a formal
proof that Python and Lean definitions are extensionally identical. Likewise, the operation-count
upper bound at `N_speed` is about 5.314·10¹² units, while √`N_speed` ≈ 5.074·10¹⁰. These are model
counts, not elapsed seconds, and `N_speed` is not the proven crossover where the upper bound beats
the square-root method.

## 4. Repo hygiene

- Removed the duplicate `WeightedFloorProofs` import from `DirichletDivisor.lean`.
- Replaced stale `NOT YET BUILT` headers in `WeightedHstep.lean` and the Lemma R modules with build/status
  descriptions. Compilation status and mathematical completeness are intentionally distinguished.
- `a078567_lean_summary.pdf` still needs updating; there is no editable source for it in the current tree.
- `ROADMAP_sladkey_vs_polymath.md`, `STAGE01_FINDINGS.md`, and
  `farey_fallback_research_note_2026-11-29.*` were not reviewed in this pass.

## 5. Definition of done

**DONE**

Owner-reported `lake build` is green for the complete Lean project at `9869d31`, and the repo
contains the unconditional combined theorem

    ∀ n ≥ 13704804^3, (weightedEvaluateDefault n : ℝ) = weightedDivisorTarget n

alongside `weightedEvaluateDefaultOperationCount_theta_rpow`. The standalone correctness theorem
has the smaller threshold `220^3`; the combined theorem uses the maximum threshold required by the
correctness and complexity statements. Small n are not covered by the combined formal result.
