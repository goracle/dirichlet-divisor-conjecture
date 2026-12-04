import DirichletDivisor.Sladkey.WeightedRootLoopComplexity
import DirichletDivisor.Sladkey.WeightedTailNodeCorners
import DirichletDivisor.Sladkey.WeightedTarget
import DirichletDivisor.Sladkey.WeightedTopRunBridge
import DirichletDivisor.Sladkey.WeightedTopRunBridgeWide

set_option linter.style.whitespace false

/-!
# WP1 wiring, WP4 (`hstep`) and WP5 (final theorem)

Build-confirmed in the owner-reported green aggregate build at repo head d6408fc (2026-12-04).

Contents
* `weightedRunCertificate_of_rootDataWide` : the root certificate at any `RootDataWide` root, with no
  analytic hypothesis.  It instantiates the `hData` argument of
  `weightedRunCertificate_of_rootDataWide_boxSpineData` with
  `weightedRunSelectedSpineData_of_branchEndpointChildSurvival_conditional`.
* `rootLoop_weightedRun_eq_regionSpec` : every emitted root `1 ≤ s ≤ rootLoopLastRoot` is exact
  (empty dimension / head via WP1 / tail via WP2).
* `weightedTop_hstep` : the reachable-state step identity `hstep` of
  `weightedEvaluateDefault_eq_weightedDivisorTarget_of_stateStepExact`.
* `weightedEvaluateDefault_correct` and `weightedEvaluateDefault_correct_and_theta`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- WP1 wiring: the certificate at a wide root, with no extra analytic hypothesis. -/
theorem weightedRunCertificate_of_rootDataWide
    (n : ℕ) (N : Node) (hn : 0 < n) (hRoot : RootDataWide n N) :
    WeightedRunCertificate n 10 (Nat.sqrt n) N := by
  obtain ⟨t, ht20000, ht3⟩ : ∃ t : ℝ, (20000 : ℝ) ≤ t ∧ (n : ℝ) = t ^ 3 := by
    obtain ⟨s, w0, h, c1, c2, Y5, X2, Y2, t, _hs, ht20000, ht3, _⟩ := hRoot
    exact ⟨t, ht20000, ht3⟩
  have ht : 0 < t := by linarith
  have hCube : (20000 : ℝ) ^ 3 ≤ (n : ℝ) := by
    rw [ht3]
    exact pow_le_pow_left₀ (by norm_num) ht20000 3
  have hn6 : 1000000 ≤ n := by
    have h8 : (1000000 : ℝ) ≤ (20000 : ℝ) ^ 3 := by norm_num
    have hnR : (1000000 : ℝ) ≤ (n : ℝ) := le_trans h8 hCube
    exact_mod_cast hnR
  exact weightedRunCertificate_of_rootDataWide_boxSpineData n N hn hRoot
    (fun M hL hR hBranch _hFire =>
      weightedRunSelectedSpineData_of_branchEndpointChildSurvival_conditional
        n 10 M (weightedRunSpinePaths_of_ctxWideG n 10 M hL hR)
        t rfl hn ht ht3 hn6 hCube hBranch)

/-- Every emitted root of the default loop is exact.  Empty roots are exact trivially; non-empty
head roots use WP1; non-empty tail roots use WP2. -/
theorem rootLoop_weightedRun_eq_regionSpec
    (n s : ℕ) (t : ℝ) (hn : (n : ℝ) = t ^ 3)
    (htLarge : (1562500000000 : ℝ) ≤ t)
    (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    weightedRun n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s) (rootLoopC1 n s) (rootLoopC2 n s)) =
      Node.weightedRegionSpec n
        (mkRoot s (rootLoopW n s) (rootLoopH n s) (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have ht : 0 < t := by linarith
  have hn0 : 0 < n := by
    have hR : (0 : ℝ) < (n : ℝ) := by
      rw [hn]
      positivity
    exact_mod_cast hR
  by_cases hW : 0 < rootLoopW n s
  · by_cases hH : 0 < rootLoopH n s
    · by_cases hHead : s ≤ rootLoopHeadLimit t
      · have hRoot := rootLoop_head_rootDataWide n s t hn htLarge hs hHead hW hH
        exact weightedRun_eq_regionSpec_of_certificate n 10 (Nat.sqrt n) _
          (weightedRunCertificate_of_rootDataWide n _ hn0 hRoot)
      · have hlt : rootLoopHeadLimit t < s := lt_of_not_ge hHead
        have h2 : (rootLoopHeadLimit t : ℝ) + 1 ≤ (s : ℝ) := by exact_mod_cast hlt
        have h3 : t / 11 ≤ (rootLoopHeadLimit t : ℝ) := by
          unfold rootLoopHeadLimit
          exact Nat.le_ceil _
        have hTail : t / 11 < (s : ℝ) + 1 := by linarith
        exact rootLoop_tail_weightedRun_eq_regionSpec n s t hn ht (by linarith) hs hsR hTail
    · apply weightedRun_eq_regionSpec_of_emptyDimension
      have hH0 : rootLoopH n s = 0 := by omega
      exact Or.inr hH0
  · apply weightedRun_eq_regionSpec_of_emptyDimension
    have hW0 : rootLoopW n s = 0 := by omega
    exact Or.inl hW0

/-- WP4: the reachable-state top-step identity for `n = t^3`, `t ≥ 1562500000000`. -/
theorem weightedTop_hstep
    (n : ℕ) (t : ℝ) (hn : (n : ℝ) = t ^ 3)
    (htLarge : (1562500000000 : ℝ) ≤ t) :
    ∀ a2 x2 y2 c2, WeightedTopSquareRootState n a2 x2 y2 c2 →
      weightedTopStepExact n
        (min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) 10 a2 x2 y2 c2 := by
  intro a2 x2 y2 c2 hstate
  have ht : 0 < t := by linarith
  have hn0 : 0 < n := by
    have hR : (0 : ℝ) < (n : ℝ) := by
      rw [hn]
      positivity
    exact_mod_cast hR
  obtain ⟨xMin, hxMinDef⟩ :
      ∃ xMin : ℕ, xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n) := ⟨_, rfl⟩
  rw [← hxMinDef]
  by_cases hactive :
      xMin < Nat.sqrt (n / (a2 + 1)) ∧ Nat.sqrt (n / (a2 + 1)) < Nat.sqrt n
  · obtain ⟨hxMin4, hx4lt⟩ := hactive
    have hxMinPos : 0 < xMin := by
      rw [hxMinDef]
      apply lt_min
      · have hspec := ceilCubeRoot_spec (2 * n)
        by_contra h
        have h0 : ceilCubeRoot (2 * n) = 0 := by omega
        have h03 : (0 : ℕ) ^ 3 = 0 := by norm_num
        rw [h0, h03] at hspec
        omega
      · exact Nat.sqrt_pos.mpr hn0
    have hNode :=
      weightedTopSquareRootState_activeNode_eq_rootLoop n xMin a2 x2 y2 c2
        hstate ⟨hxMin4, hx4lt⟩
    obtain ⟨ha1, hlast, -, -, -, -⟩ :=
      weightedTopSquareRootState_rootLoopIndex n xMin a2 x2 y2 c2
        hstate ⟨hxMin4, hx4lt⟩
    have hxMinRL : xMin = rootLoopXMin n := hxMinDef.trans rfl
    rw [hxMinRL] at hlast
    have hExact :=
      rootLoop_weightedRun_eq_regionSpec n a2 t hn htLarge ha1 hlast
    exact weightedTopStepExact_of_defaultCutoff_runEq n xMin 10 a2 x2 y2 c2
      (Nat.sqrt (n / (a2 + 1)))
      (n / Nat.sqrt (n / (a2 + 1)))
      (Nat.sqrt (n / (a2 + 1)) + 1)
      (n / (Nat.sqrt (n / (a2 + 1)) + 1))
      ((a2 + 1) * Nat.sqrt (n / (a2 + 1)) + n / Nat.sqrt (n / (a2 + 1)))
      ((a2 + 1) * (Nat.sqrt (n / (a2 + 1)) + 1) +
        n / (Nat.sqrt (n / (a2 + 1)) + 1))
      hstate hxMinDef hxMinPos hxMin4 hx4lt rfl rfl rfl rfl rfl rfl
      (by rw [hNode]; exact hExact)
  · have hstop :
        Nat.sqrt (n / (a2 + 1)) ≤ xMin ∨ Nat.sqrt (n / (a2 + 1)) ≥ Nat.sqrt n := by
      by_contra h
      push_neg at h
      exact hactive ⟨h.1, h.2⟩
    unfold weightedTopStepExact
    simp only [if_pos hstop]

/-- The cube root `t = n^(1/3)` of `n ≥ N₀` satisfies `n = t^3` and `t ≥ 1562500000000`. -/
theorem exists_cubeRoot_large
    (n : ℕ) (hn : (1562500000000 : ℕ) ^ 3 ≤ n) :
    ∃ t : ℝ, (n : ℝ) = t ^ 3 ∧ (1562500000000 : ℝ) ≤ t := by
  have hn0 : 0 < n := by
    have h : 0 < (1562500000000 : ℕ) ^ 3 := by positivity
    omega
  have hnR : 0 < (n : ℝ) := by exact_mod_cast hn0
  refine ⟨(n : ℝ) ^ ((3 : ℝ)⁻¹), ?_, ?_⟩
  · have htCube : ((n : ℝ) ^ ((3 : ℝ)⁻¹)) ^ 3 = (n : ℝ) :=
      Real.rpow_inv_natCast_pow (n := 3) (by positivity) (by norm_num)
    exact htCube.symm
  · have hCubeRN : (1562500000000 : ℝ) ^ (3 : ℕ) ≤ (n : ℝ) := by
      exact_mod_cast hn
    have h3cast : ((3 : ℕ) : ℝ) = (3 : ℝ) := by norm_num
    have hCubeR : (1562500000000 : ℝ) ^ (3 : ℝ) ≤ (n : ℝ) := by
      rw [← h3cast, Real.rpow_natCast]
      exact hCubeRN
    rw [Real.le_rpow_inv_iff_of_pos
      (by norm_num : (0 : ℝ) ≤ 1562500000000)
      hnR.le
      (by norm_num : (0 : ℝ) < (3 : ℝ))]
    exact hCubeR

/-- **WP5.** Correctness of the default weighted evaluator for `n ≥ N₀ = 1562500000000^3`.
Scope: `n ≥ N₀` only (N₀ is forced by `rootLoop_head_rootDataWide`).  Index convention:
`weightedDivisorTarget n = Σ_{m ≤ n} d(m) (n + 1 - m)` (OEIS A078567). -/
theorem weightedEvaluateDefault_correct
    (n : ℕ) (hn : (1562500000000 : ℕ) ^ 3 ≤ n) :
    (weightedEvaluateDefault n : ℝ) = weightedDivisorTarget n := by
  have hn0 : 0 < n := by
    have h : 0 < (1562500000000 : ℕ) ^ 3 := by positivity
    omega
  obtain ⟨t, hnCube, htLarge⟩ := exists_cubeRoot_large n hn
  exact weightedEvaluateDefault_eq_weightedDivisorTarget_of_stateStepExact n hn0
    (weightedTop_hstep n t hnCube htLarge)

/-- Correctness and the `Θ(n^(1/3) log n)` operation count, for the same `n ≥ N₀`. -/
theorem weightedEvaluateDefault_correct_and_theta
    (n : ℕ) (hn : (1562500000000 : ℕ) ^ 3 ≤ n) :
    (weightedEvaluateDefault n : ℝ) = weightedDivisorTarget n ∧
    (((3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96) *
        (n : ℝ) ^ (1 / 3 : ℝ) * Real.log n ≤
      weightedEvaluateDefaultOperationCount n ∧
    weightedEvaluateDefaultOperationCount n ≤
      ((77 / 3 : ℝ) +
        (7 / 6 * (9.6 / ((1 / 10000 : ℝ) * Real.sqrt 7))) + 8) *
        (n : ℝ) ^ (1 / 3 : ℝ) * Real.log n) :=
  ⟨weightedEvaluateDefault_correct n hn,
    weightedEvaluateDefaultOperationCount_theta_rpow n hn⟩

end Sladkey
end DirichletDivisor
