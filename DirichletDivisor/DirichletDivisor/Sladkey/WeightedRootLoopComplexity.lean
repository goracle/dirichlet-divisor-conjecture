import DirichletDivisor.Sladkey.WeightedRunCorrectness
import DirichletDivisor.Sladkey.SurvHexLoopFullThetaBounds
import DirichletDivisor.Sladkey.SurvHexLoopRootSize
import DirichletDivisor.Sladkey.SurvFinal
import DirichletDivisor.Sladkey.SurvHexLoopRootSpan
import DirichletDivisor.Sladkey.SurvHexLoopParameters
import DirichletDivisor.Sladkey.SurvHexLoopHeadTailUpper
import DirichletDivisor.Sladkey.WeightedTopRunBridgeWide
import DirichletDivisor.Sladkey.SurvFinalSurvivalWide

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
Total primitive-operation count for the weighted recursive evaluator over
the complete emitted root interval.  The local count is the exact number of
constant-time node/strip actions plus terminal and fallback axis iterations.
-/
noncomputable def rootLoopWeightedOperationSum (n : ℕ) : ℝ :=
  ∑ s ∈ Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)),
    (weightedRunOperationCount n 10 (Nat.sqrt n)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s) : Node) : ℝ)

/--
The weighted recursive operation count agrees exactly with the established
unweighted root-loop tally.  This is an equality of cost models, not merely
an upper bound.
-/
theorem rootLoopWeightedOperationSum_eq_rootLoopFullSum (n : ℕ) :
    rootLoopWeightedOperationSum n = rootLoopFullSum n := by
  unfold rootLoopWeightedOperationSum rootLoopFullSum
  apply Finset.sum_congr rfl
  intro s hs
  exact congrArg (fun k : ℕ => (k : ℝ))
    (weightedRunOperationCount_eq_runWork n 10 (Nat.sqrt n)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)))

/--
The weighted recursive evaluator inherits the unconditional
\u03a9(n^(1/3) log n) lower bound already proved for the complete root loop.
-/
theorem rootLoopWeightedOperationSum_lower :
    ∃ c : ℝ, 0 < c ∧ ∃ N0 : ℕ, ∀ n : ℕ, N0 ≤ n →
      c * (n : ℝ) ^ ((1 : ℝ) / 3) * Real.log n ≤
        rootLoopWeightedOperationSum n := by
  obtain ⟨c, hc, N0, hN0⟩ := rootLoopFullSum_lower
  refine ⟨c, hc, N0, ?_⟩
  intro n hn
  simpa only [rootLoopWeightedOperationSum_eq_rootLoopFullSum] using hN0 n hn

/--
Under the same determinant lower-bound hypothesis as the unweighted
root-loop upper theorem, the weighted recursive operation count is
\u0398(t log n), with exactly the same constants.
-/
theorem rootLoopWeightedOperationSum_theta_survival_wide
    (n : ℕ) (t c : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 13704804 ≤ t)
    (hc : 0 < c) (hc4000 : c ≤ (1 / 3700 : ℝ))
    (Nn : ℕ) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n) :
    ((6 / 25 : ℝ) * Real.sqrt (1 / 3702 : ℝ) / 96) *
        t * Real.log n ≤ rootLoopWeightedOperationSum n ∧
      rootLoopWeightedOperationSum n ≤
        ((77 / 3 : ℝ) +
          (7 / 6 * (4.8 / (c * Real.sqrt 7)))) * t * Real.log n := by
  rw [rootLoopWeightedOperationSum_eq_rootLoopFullSum]
  exact rootLoopFullSum_theta_survival_wide n t c hn htLarge hc hc4000
    Nn hN hNn hNn2

/-- Compatibility wrapper for older developments that still carry an
explicit determinant lower-bound certificate.  Wide survival now derives
the needed determinant bound internally, so this hypothesis is unused. -/
theorem rootLoopWeightedOperationSum_theta_of_DL
    (n : ℕ) (t c : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 13704804 ≤ t)
    (hc : 0 < c) (hc4000 : c ≤ (1 / 3700 : ℝ))
    (Nn : ℕ) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n)
    (_hDL : ∀ s ∈ posRoots (rootLoopW n) (rootLoopH n)
        (Finset.Icc 1 (rootLoopHeadLimit t)),
      ∀ l ∈ fbP n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)),
        c * t < ((nodeF (s, l)).D : ℝ)) :
    ((6 / 25 : ℝ) * Real.sqrt (1 / 3702 : ℝ) / 96) *
        t * Real.log n ≤ rootLoopWeightedOperationSum n ∧
      rootLoopWeightedOperationSum n ≤
        ((77 / 3 : ℝ) +
          (7 / 6 * (4.8 / (c * Real.sqrt 7)))) * t * Real.log n :=
  rootLoopWeightedOperationSum_theta_survival_wide
    n t c hn htLarge hc hc4000 Nn hN hNn hNn2



/--
Every positive emitted head root has the wide root-data package needed by
the survival proof.  The loop cutoff gives s+1 ≤ t/10, while the exact
floor-gap geometry gives the root-size inequality independently of that
scale estimate.
-/
theorem rootLoop_head_rootDataWide
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (ht220 : 220 ≤ t)
    (hs : 1 ≤ s)
    (hsHead : s ≤ rootLoopHeadLimit t)
    (hsPosW : 0 < rootLoopW n s)
    (hsPosH : 0 < rootLoopH n s) :
    RootDataWide n
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have ht : 0 < t := by linarith
  have hn16 : 16 ≤ n := by
    have hpow : (220 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) (by linarith [ht220]) 3
    have hpowN : (16 : ℝ) ≤ (n : ℝ) := by
      rw [hn]
      nlinarith [hpow]
    exact_mod_cast hpowN
  have hHeadSpec := rootLoopHeadLimit_spec t ht220
  let Rhead : ℕ := rootLoopHeadLimit t
  have hsHeadR : s ≤ Rhead := by
    simpa [Rhead] using hsHead
  have hHeadEmitted : Rhead ≤ rootLoopLastRoot n (rootLoopXMin n) :=
    rootLoop_head_range_emitted n Rhead t hn ht220
      (by simpa [Rhead] using hHeadSpec.2.1)
  have hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n) :=
    hsHeadR.trans hHeadEmitted
  have hsn := rootLoop_rootSize_of_emitted n s hn16 hs hsR
  have hDims := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  have hst : (s : ℝ) + 1 ≤ t / 10 := by
    have hsHeadR : (s : ℝ) ≤ (Rhead : ℝ) := by
      exact_mod_cast hsHead
    have hsplus : (s : ℝ) + 1 ≤ (Rhead : ℝ) + 1 := by linarith
    dsimp [Rhead] at hsplus
    exact hsplus.trans hHeadSpec.2.1
  have hX2pos : 0 < rootLoopX2 n s := by
    unfold rootLoopX2
    have hsize := (root_size n s hs hsn).2
    omega
  have htwenty : 220 ≤ t := by exact ht220
  refine ⟨s, rootLoopW n s, rootLoopH n s,
    rootLoopC1 n s, rootLoopC2 n s,
    rootLoopY5 n s, rootLoopX2 n s, rootLoopY2 n s, t,
    hs, htwenty, hn, hst, rfl, hX2pos, rfl, rfl, rfl, rfl,
    hDims.1, hDims.2, ?_, ?_, hsn, rfl⟩
  · exact Nat.succ_le_of_lt hsPosW
  · exact Nat.succ_le_of_lt hsPosH



/--
Every emitted head root now has the full local weighted-recursion data,
not merely the unweighted geometry needed for the determinant argument.
This supplies its invariant, source spines, entry bounds, boxes, and
weighted HKA hypotheses for the certificate constructors.
-/
noncomputable def rootLoop_head_weightedRunNodeData
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 220 ≤ t) :
    ∀ s ∈ posRoots (rootLoopW n) (rootLoopH n)
        (Finset.Icc 1 (rootLoopHeadLimit t)),
      WeightedRunNodeData n 10
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)) := by
  intro s hs
  obtain ⟨hs0, hw, hh⟩ := Finset.mem_filter.mp hs
  have hsI := Finset.mem_Icc.mp hs0
  exact weightedRunNodeData_of_rootDataWide n 10 _
    (rootLoop_head_rootDataWide n s t hn (by linarith [htLarge])
      hsI.1 hsI.2 hw hh)

/--
The determinant lower bound (DL) is now discharged for the entire head
interval, using RootDataWide and the existing survival-to-DL implication.
-/
theorem rootLoop_head_determinant_bound
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 4000 ≤ t) :
    ∀ s ∈ posRoots (rootLoopW n) (rootLoopH n)
        (Finset.Icc 1 (rootLoopHeadLimit t)),
      ∀ l ∈ fbP n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)),
        (1 / 10000 : ℝ) * t < ((nodeF (s, l)).D : ℝ) := by
  have ht : 0 < t := by linarith
  have ht1000 : (1000 : ℝ) ≤ t := by linarith
  have hn6R : (1000000 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    have hpow : (1000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht1000 3
    norm_num at hpow
    linarith
  have hn6 : 1000000 ≤ n := by exact_mod_cast hn6R
  let root : ℕ → Node := fun s =>
    mkRoot s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)
  let rs : Finset ℕ :=
    posRoots (rootLoopW n) (rootLoopH n)
      (Finset.Icc 1 (rootLoopHeadLimit t))
  have hRD : ∀ s ∈ rs, RootDataWide n (root s) := by
    intro s hs
    obtain ⟨hs0, hw, hh⟩ := Finset.mem_filter.mp hs
    have hsI := Finset.mem_Icc.mp hs0
    exact rootLoop_head_rootDataWide n s t hn (by linarith [htLarge]) hsI.1 hsI.2 hw hh
  have hDL :=
    hDL_of_roots_survival_wide n 10 rfl root
      (fun s => mkRoot_F s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))
      rs (Nat.sqrt n) (by intro s hs; exact hn6) hRD
      t (1 / 10000 : ℝ) ht (by linarith [htLarge]) hn
      (by norm_num) (by norm_num)
  intro s hs l hl
  exact hDL s hs l hl

/-- The weighted recursive root loop has an unconditional two-sided bound. -/
theorem rootLoopWeightedOperationSum_theta
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 13704804 ≤ t) :
    ((6 / 25 : ℝ) * Real.sqrt (1 / 3702 : ℝ) / 96) *
        t * Real.log n ≤ rootLoopWeightedOperationSum n ∧
      rootLoopWeightedOperationSum n ≤
        ((77 / 3 : ℝ) +
          (7 / 6 * (4.8 / ((1 / 3700 : ℝ) * Real.sqrt 7)))) *
            t * Real.log n := by
  have hn400R : (400 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    have hpow : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) (by linarith [htLarge]) 3
    norm_num at hpow
    linarith
  have hn400 : 400 ≤ n := by exact_mod_cast hn400R
  have hN := rootLoopNn_bounds n hn400
  exact rootLoopWeightedOperationSum_theta_survival_wide n t (1 / 3700 : ℝ)
    hn htLarge (by norm_num) (by norm_num)
    (rootLoopNn n) hN.1 hN.2.1 hN.2.2

/--
The final S3 scan is linear in the remaining square-root coordinate.  The
head interval already proved to be emitted gives R ≥ t/11, hence the final
coordinate sqrt(n/(R+1)) is at most 4t.  This is the O(t) outer overhead
needed for the complete weighted evaluator.
-/
theorem rootLoopFinalS3Width_le_four_t
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 13704804 ≤ t) :
    (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) ≤
      4 * t := by
  have ht : 0 < t := by linarith
  have ht220 : 220 ≤ t := by linarith
  have hHeadSpec := rootLoopHeadLimit_spec t (by linarith [htLarge])
  let Rhead : ℕ := rootLoopHeadLimit t
  let R : ℕ := rootLoopLastRoot n (rootLoopXMin n)
  have hRhead : Rhead ≤ R := by
    exact rootLoop_head_range_emitted n Rhead t hn ht220
      (by simpa [Rhead] using hHeadSpec.2.1)
  have hRheadR : (Rhead : ℝ) ≤ (R : ℝ) := by exact_mod_cast hRhead
  have hRplus : R ≤ R + 1 := by omega
  have hRplusR : (R : ℝ) ≤ ((R + 1 : ℕ) : ℝ) := by
    exact_mod_cast hRplus
  have hden : t / 11 ≤ ((R + 1 : ℕ) : ℝ) :=
    le_trans hHeadSpec.2.2.1 (hRheadR.trans hRplusR)
  have hdenPos : 0 < ((R + 1 : ℕ) : ℝ) := by
    exact_mod_cast (Nat.succ_pos R)
  have hmul := mul_le_mul_of_nonneg_left hden
    (by positivity : 0 ≤ (16 : ℝ) * t ^ 2)
  have hquotBound :
      (n : ℝ) / ((R + 1 : ℕ) : ℝ) ≤ 16 * t ^ 2 := by
    apply (div_le_iff₀ hdenPos).2
    rw [hn]
    nlinarith [hmul]
  let X : ℕ := rootLoopX2 n (R + 1)
  have hXsqNat : X * X ≤ n / (R + 1) := by
    dsimp [X, rootLoopX2]
    exact Nat.sqrt_le _
  have hXsqNatPow : X ^ 2 ≤ n / (R + 1) := by
    simpa [pow_two] using hXsqNat
  have hXsqCast :
      (X : ℝ) ^ 2 ≤ ((n / (R + 1) : ℕ) : ℝ) := by
    exact_mod_cast hXsqNatPow
  have hcastDiv :
      ((n / (R + 1) : ℕ) : ℝ) ≤
        (n : ℝ) / ((R + 1 : ℕ) : ℝ) := by
    exact Nat.cast_div_le
  have hXsq : (X : ℝ) ^ 2 ≤ 16 * t ^ 2 :=
    hXsqCast.trans (hcastDiv.trans hquotBound)
  have hXle : (X : ℝ) ≤ 4 * t := by
    by_contra hbad
    have hgt : 4 * t < (X : ℝ) := lt_of_not_ge hbad
    nlinarith [sq_nonneg ((X : ℝ) - 4 * t)]
  simpa [X, R] using hXle

/--
Complete default weighted-evaluator operation model.  The recursive SR
calls are counted by rootLoopWeightedOperationSum; the remaining terms
charge the initial S1 scan, one constant-formula top step per emitted root,
the final S3 scan (bounded above by its x-coordinate), and a fixed number
of closed-form initialization/finalization blocks.
-/
noncomputable def weightedEvaluateDefaultOperationCount (n : ℕ) : ℝ :=
  rootLoopWeightedOperationSum n +
    (rootLoopXMin n : ℝ) +
    (rootLoopLastRoot n (rootLoopXMin n) : ℝ) +
    (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) + 6

/-- The complete evaluator retains the unconditional weighted lower bound. -/
theorem weightedEvaluateDefaultOperationCount_lower :
    ∃ c : ℝ, 0 < c ∧ ∃ N0 : ℕ, ∀ n : ℕ, N0 ≤ n →
      c * (n : ℝ) ^ ((1 : ℝ) / 3) * Real.log n ≤
        weightedEvaluateDefaultOperationCount n := by
  obtain ⟨c, hc, N0, hN0⟩ := rootLoopWeightedOperationSum_lower
  refine ⟨c, hc, N0, ?_⟩
  intro n hn
  have hRun := hN0 n hn
  have hOuterNonneg :
      0 ≤ (rootLoopXMin n : ℝ) +
        (rootLoopLastRoot n (rootLoopXMin n) : ℝ) +
        (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) + 6 := by
    positivity
  unfold weightedEvaluateDefaultOperationCount
  linarith [hOuterNonneg]

/--
The complete weighted algorithm has the same cubic-root-logarithmic
complexity as its recursive core.  The only additional work is O(t): the
S1 scan, one closed-form top-M block per emitted root, the final S3 scan,
and a fixed number of closed-form blocks.
-/
theorem weightedEvaluateDefaultOperationCount_theta_of_DL
    (n : ℕ) (t c : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 13704804 ≤ t)
    (hc : 0 < c) (hc4000 : c ≤ (1 / 3700 : ℝ))
    (Nn : ℕ) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hDL : ∀ s ∈ posRoots (rootLoopW n) (rootLoopH n)
        (Finset.Icc 1 (rootLoopHeadLimit t)),
      ∀ l ∈ fbP n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)),
        c * t < ((nodeF (s, l)).D : ℝ)) :
    ((6 / 25 : ℝ) * Real.sqrt (1 / 3702 : ℝ) / 96) *
        t * Real.log n ≤ weightedEvaluateDefaultOperationCount n ∧
      weightedEvaluateDefaultOperationCount n ≤
        ((77 / 3 : ℝ) +
          (7 / 6 * (4.8 / (c * Real.sqrt 7))) + 8) *
            t * Real.log n := by
  have ht : 0 < t := by linarith
  have hRun :=
    rootLoopWeightedOperationSum_theta_of_DL
      n t c hn htLarge hc hc4000 Nn hN hNn hNn2 hDL
  have hXmin :
      (rootLoopXMin n : ℝ) ≤ 2 * t :=
    rootLoopXMin_le_two_t n t hn (by linarith [htLarge])
  have hn16 : 16 ≤ n := by
    have hpow : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) (by linarith [htLarge]) 3
    have hpowN : (16 : ℝ) ≤ (n : ℝ) := by
      rw [hn]
      nlinarith [hpow]
    exact_mod_cast hpowN
  have hR :
      (rootLoopLastRoot n (rootLoopXMin n) : ℝ) ≤ t :=
    rootLoopLastRoot_le_t n t hn ht hn16
  have hTail :
      (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) ≤
        4 * t :=
    rootLoopFinalS3Width_le_four_t n t hn htLarge
  have ht6 : 6 ≤ t := by linarith [htLarge]
  have hOuter :
      (rootLoopXMin n : ℝ) +
        (rootLoopLastRoot n (rootLoopXMin n) : ℝ) +
        (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) + 6
          ≤ 8 * t := by
    linarith
  have htSq : (1 : ℝ) ≤ t ^ 2 := by
    nlinarith [htLarge]
  have htCube : t ≤ t ^ 3 := by
    have hmul := mul_le_mul_of_nonneg_left htSq ht.le
    nlinarith [hmul]
  have hn3R : (3 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    linarith [htLarge, htCube]
  have hExp : Real.exp 1 ≤ 3 := by
    have hx := Real.exp_one_lt_d9
    linarith
  have hlogn : 1 ≤ Real.log n := by
    calc
      (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
      _ ≤ Real.log n :=
        Real.log_le_log (Real.exp_pos 1) (hExp.trans hn3R)
  have hOuterLog :
      (rootLoopXMin n : ℝ) +
        (rootLoopLastRoot n (rootLoopXMin n) : ℝ) +
        (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) + 6
          ≤ 8 * t * Real.log n := by
    calc
      _ ≤ 8 * t := hOuter
      _ ≤ 8 * t * Real.log n := by nlinarith [ht, hlogn]
  have hOuterNonneg :
      0 ≤ (rootLoopXMin n : ℝ) +
        (rootLoopLastRoot n (rootLoopXMin n) : ℝ) +
        (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) + 6 := by
    positivity
  constructor
  · unfold weightedEvaluateDefaultOperationCount
    linarith [hRun.1, hOuterNonneg]
  · unfold weightedEvaluateDefaultOperationCount
    linarith [hRun.2, hOuterLog]



/--
The complete default weighted evaluator has unconditional
Theta(n^(1/3) log n) operation count.  The determinant lower bound required
by the recursive fallback estimate is proved internally for the head roots;
the remaining top-level work is O(t).
-/
theorem weightedEvaluateDefaultOperationCount_theta
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 13704804 ≤ t) :
    ((6 / 25 : ℝ) * Real.sqrt (1 / 3702 : ℝ) / 96) *
        t * Real.log n ≤ weightedEvaluateDefaultOperationCount n ∧
      weightedEvaluateDefaultOperationCount n ≤
        ((77 / 3 : ℝ) +
          (7 / 6 * (4.8 / ((1 / 3700 : ℝ) * Real.sqrt 7))) + 8) *
            t * Real.log n := by
  have ht : 0 < t := by linarith
  have hRun := rootLoopWeightedOperationSum_theta n t hn htLarge
  have hXmin :
      (rootLoopXMin n : ℝ) ≤ 2 * t :=
    rootLoopXMin_le_two_t n t hn (by linarith [htLarge])
  have hn16 : 16 ≤ n := by
    have hpow : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) (by linarith [htLarge]) 3
    have hpowN : (16 : ℝ) ≤ (n : ℝ) := by
      rw [hn]
      nlinarith [hpow]
    exact_mod_cast hpowN
  have hR :
      (rootLoopLastRoot n (rootLoopXMin n) : ℝ) ≤ t :=
    rootLoopLastRoot_le_t n t hn ht hn16
  have hTail :
      (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) ≤
        4 * t :=
    rootLoopFinalS3Width_le_four_t n t hn htLarge
  have ht6 : 6 ≤ t := by linarith [htLarge]
  have hOuter :
      (rootLoopXMin n : ℝ) +
        (rootLoopLastRoot n (rootLoopXMin n) : ℝ) +
        (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) + 6
          ≤ 8 * t := by
    linarith
  have htSq : (1 : ℝ) ≤ t ^ 2 := by
    nlinarith [htLarge]
  have htCube : t ≤ t ^ 3 := by
    have hmul := mul_le_mul_of_nonneg_left htSq ht.le
    nlinarith [hmul]
  have hn3R : (3 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    linarith [htLarge, htCube]
  have hExp : Real.exp 1 ≤ 3 := by
    have hx := Real.exp_one_lt_d9
    linarith
  have hlogn : 1 ≤ Real.log n := by
    calc
      (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
      _ ≤ Real.log n :=
        Real.log_le_log (Real.exp_pos 1) (hExp.trans hn3R)
  have hOuterLog :
      (rootLoopXMin n : ℝ) +
        (rootLoopLastRoot n (rootLoopXMin n) : ℝ) +
        (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) + 6
          ≤ 8 * t * Real.log n := by
    calc
      _ ≤ 8 * t := hOuter
      _ ≤ 8 * t * Real.log n := by nlinarith [ht, hlogn]
  have hOuterNonneg :
      0 ≤ (rootLoopXMin n : ℝ) +
        (rootLoopLastRoot n (rootLoopXMin n) : ℝ) +
        (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) + 6 := by
    positivity
  constructor
  · unfold weightedEvaluateDefaultOperationCount
    linarith [hRun.1, hOuterNonneg]
  · unfold weightedEvaluateDefaultOperationCount
    linarith [hRun.2, hOuterLog]



/--
The default weighted evaluator has an explicit real-cube-root formulation:
its operation count is bounded above and below by positive constant
multiples of n^(1/3) * log n for every sufficiently large natural n.
-/
theorem weightedEvaluateDefaultOperationCount_theta_rpow
    (n : ℕ) (hn : (13704804 : ℕ) ^ 3 ≤ n) :
    ((6 / 25 : ℝ) * Real.sqrt (1 / 3702 : ℝ) / 96) *
        (n : ℝ) ^ (1 / 3 : ℝ) * Real.log n ≤
      weightedEvaluateDefaultOperationCount n ∧
    weightedEvaluateDefaultOperationCount n ≤
      ((77 / 3 : ℝ) +
        (7 / 6 * (4.8 / ((1 / 3700 : ℝ) * Real.sqrt 7))) + 8) *
        (n : ℝ) ^ (1 / 3 : ℝ) * Real.log n := by
  have hn0 : 0 < n := by omega
  have hnR : 0 < (n : ℝ) := by exact_mod_cast hn0
  let t : ℝ := (n : ℝ) ^ ((3 : ℝ)⁻¹)
  have ht : 0 < t := by
    dsimp [t]
    exact Real.rpow_pos_of_pos hnR _
  have htCube : t ^ 3 = (n : ℝ) := by
    dsimp [t]
    exact Real.rpow_inv_natCast_pow (n := 3) (by positivity) (by norm_num)
  have hnCube : (n : ℝ) = t ^ 3 := htCube.symm
  have hCubeRN : (13704804 : ℝ) ^ (3 : ℕ) ≤ (n : ℝ) := by
    exact_mod_cast hn
  have h3cast : ((3 : ℕ) : ℝ) = (3 : ℝ) := by
    norm_num
  have hCubeR : (13704804 : ℝ) ^ (3 : ℝ) ≤ (n : ℝ) := by
    rw [← h3cast, Real.rpow_natCast]
    exact hCubeRN
  have htLarge : (13704804 : ℝ) ≤ t := by
    dsimp [t]
    rw [Real.le_rpow_inv_iff_of_pos
      (by norm_num : (0 : ℝ) ≤ 13704804)
      hnR.le
      (by norm_num : (0 : ℝ) < (3 : ℝ))]
    exact hCubeR
  have h := weightedEvaluateDefaultOperationCount_theta n t hnCube htLarge
  have htEq : t = (n : ℝ) ^ (1 / 3 : ℝ) := by
    dsimp [t]
    congr 1
    norm_num
  simpa only [htEq] using h


end Sladkey
end DirichletDivisor
