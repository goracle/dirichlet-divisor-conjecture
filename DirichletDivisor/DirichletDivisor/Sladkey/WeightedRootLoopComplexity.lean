import DirichletDivisor.Sladkey.WeightedRunCorrectness
import DirichletDivisor.Sladkey.SurvHexLoopFullThetaBounds
import DirichletDivisor.Sladkey.SurvHexLoopRootSize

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
theorem rootLoopWeightedOperationSum_theta_of_DL
    (n : ℕ) (t c : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1562500000000 ≤ t)
    (hc : 0 < c)
    (Nn : ℕ) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hDL : ∀ s ∈ posRoots (rootLoopW n) (rootLoopH n)
        (Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n))),
      ∀ l ∈ fbP n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)),
        c * t < ((nodeF (s, l)).D : ℝ)) :
    ((3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96) *
        t * Real.log n ≤ rootLoopWeightedOperationSum n ∧
      rootLoopWeightedOperationSum n ≤
        ((77 / 3 : ℝ) +
          (7 / 6 * (9.6 / (c * Real.sqrt 7)))) * t * Real.log n := by
  rw [rootLoopWeightedOperationSum_eq_rootLoopFullSum]
  exact rootLoopFullSum_theta_of_DL n t c hn htLarge hc Nn hN hNn hNn2 hDL


/--
The final S3 scan is linear in the remaining square-root coordinate.  The
head interval already proved to be emitted gives R ≥ t/11, hence the final
coordinate sqrt(n/(R+1)) is at most 4t.  This is the O(t) outer overhead
needed for the complete weighted evaluator.
-/
theorem rootLoopFinalS3Width_le_four_t
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1562500000000 ≤ t) :
    (rootLoopX2 n (rootLoopLastRoot n (rootLoopXMin n) + 1) : ℝ) ≤
      4 * t := by
  have ht : 0 < t := by linarith
  have ht800 : 800 ≤ t := by linarith
  have hHeadSpec := rootLoopHeadLimit_spec t (by linarith [htLarge])
  let Rhead : ℕ := rootLoopHeadLimit t
  let R : ℕ := rootLoopLastRoot n (rootLoopXMin n)
  have hRhead : Rhead ≤ R := by
    exact rootLoop_head_range_emitted n Rhead t hn ht800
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
    (htLarge : 1562500000000 ≤ t)
    (hc : 0 < c)
    (Nn : ℕ) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hDL : ∀ s ∈ posRoots (rootLoopW n) (rootLoopH n)
        (Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n))),
      ∀ l ∈ fbP n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)),
        c * t < ((nodeF (s, l)).D : ℝ)) :
    ((3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96) *
        t * Real.log n ≤ weightedEvaluateDefaultOperationCount n ∧
      weightedEvaluateDefaultOperationCount n ≤
        ((77 / 3 : ℝ) +
          (7 / 6 * (9.6 / (c * Real.sqrt 7))) + 8) *
            t * Real.log n := by
  have ht : 0 < t := by linarith
  have hRun :=
    rootLoopWeightedOperationSum_theta_of_DL
      n t c hn htLarge hc Nn hN hNn hNn2 hDL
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


end Sladkey
end DirichletDivisor
