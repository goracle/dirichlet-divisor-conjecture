module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleTwoSided

@[expose] public section

set_option linter.style.whitespace false

/-!
# Closed-form tail bounds for the saddle evaluator (Hiary Lemma 5.5; WP C7)

The recursive tail sequences `saddleTailBound` and `endMomentTail` are bounded
by `(k+1)! · exp(-decay)`, in the regime where the Gaussian rate is at least
`1/2`, the cut is at most one, and the cut is not too small.  This is the first
step of choosing parameters so that `saddleTotalErr ≤ ε`: each exponential
term becomes a factorial times a single exponential.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem div_le_of_le_of_one_le (num M a : ℝ) (ha : 1 ≤ a) (hM : 0 ≤ M) (h : num ≤ M) :
    num / a ≤ M := by
  rw [div_le_iff₀ (by linarith)]
  nlinarith [mul_le_mul_of_nonneg_left ha hM]

theorem saddleTailBound_le (b T : ℝ) (hb : 1 ≤ 2 * b) (hT : 0 < T) (hT1 : T ≤ 1)
    (hbT : 1 ≤ 2 * b * T) (k : ℕ) :
    saddleTailBound b T k ≤ (((k + 1).factorial : ℕ) : ℝ) * Real.exp (-(b * T ^ 2)) := by
  have hE := Real.exp_pos (-(b * T ^ 2))
  have h0 : saddleTailBound b T 0 ≤ Real.exp (-(b * T ^ 2)) := by
    simp only [saddleTailBound]
    exact div_le_of_le_of_one_le _ _ _ hbT hE.le le_rfl
  have h1 : saddleTailBound b T 1 ≤ Real.exp (-(b * T ^ 2)) := by
    simp only [saddleTailBound]
    exact div_le_of_le_of_one_le _ _ _ hb hE.le le_rfl
  have key : ∀ k : ℕ,
      saddleTailBound b T k ≤ (((k + 1).factorial : ℕ) : ℝ) * Real.exp (-(b * T ^ 2)) ∧
      saddleTailBound b T (k + 1) ≤
        (((k + 1 + 1).factorial : ℕ) : ℝ) * Real.exp (-(b * T ^ 2)) := by
    intro k
    induction k with
    | zero =>
      refine ⟨?_, ?_⟩
      · have : (((0 + 1).factorial : ℕ) : ℝ) = 1 := by norm_num
        rw [this]; linarith
      · have : (((0 + 1 + 1).factorial : ℕ) : ℝ) = 2 := by norm_num [Nat.factorial]
        rw [this]; linarith
    | succ k ih =>
      refine ⟨ih.2, ?_⟩
      have hF : (1 : ℝ) ≤ (((k + 1).factorial : ℕ) : ℝ) := by
        exact_mod_cast Nat.factorial_pos _
      have hk : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
      have hfac : (((k + 1 + 1 + 1).factorial : ℕ) : ℝ) =
          ((k : ℝ) + 3) * ((k : ℝ) + 2) * (((k + 1).factorial : ℕ) : ℝ) := by
        simp only [Nat.factorial_succ]
        push_cast
        ring
      have hTp : T ^ (k + 1) ≤ 1 := pow_le_one₀ hT.le hT1
      have hnum :
          ((k : ℝ) + 1) * saddleTailBound b T k + T ^ (k + 1) * Real.exp (-(b * T ^ 2)) ≤
            (((k : ℝ) + 1) * (((k + 1).factorial : ℕ) : ℝ) + 1) *
              Real.exp (-(b * T ^ 2)) := by
        have h1' := mul_le_mul_of_nonneg_left ih.1 (by linarith : (0 : ℝ) ≤ (k : ℝ) + 1)
        have h2' := mul_le_mul_of_nonneg_right hTp hE.le
        nlinarith
      have hM : 0 ≤ (((k : ℝ) + 1) * (((k + 1).factorial : ℕ) : ℝ) + 1) *
          Real.exp (-(b * T ^ 2)) := by positivity
      have hstep : saddleTailBound b T (k + 2) ≤
          (((k : ℝ) + 1) * (((k + 1).factorial : ℕ) : ℝ) + 1) *
            Real.exp (-(b * T ^ 2)) := by
        simp only [saddleTailBound]
        exact div_le_of_le_of_one_le _ _ _ hb hM hnum
      have hcmp : ((k : ℝ) + 1) * (((k + 1).factorial : ℕ) : ℝ) + 1 ≤
          (((k + 1 + 1 + 1).factorial : ℕ) : ℝ) := by
        rw [hfac]; nlinarith
      have := mul_le_mul_of_nonneg_right hcmp hE.le
      exact le_trans hstep this
  exact (key k).1

theorem endMomentTail_le (a T : ℝ) (ha : 1 ≤ a) (hT0 : 0 ≤ T) (hT1 : T ≤ 1) (p : ℕ) :
    endMomentTail a T p ≤ (((p + 1).factorial : ℕ) : ℝ) * Real.exp (-(a * T)) := by
  have hE := Real.exp_pos (-(a * T))
  induction p with
  | zero =>
    have : (((0 + 1).factorial : ℕ) : ℝ) = 1 := by norm_num
    rw [this, one_mul]
    simp only [endMomentTail]
    exact div_le_of_le_of_one_le _ _ _ ha hE.le le_rfl
  | succ p ih =>
    have hF : (1 : ℝ) ≤ (((p + 1).factorial : ℕ) : ℝ) := by
      exact_mod_cast Nat.factorial_pos _
    have hp : (0 : ℝ) ≤ (p : ℝ) := Nat.cast_nonneg p
    have hfac : (((p + 1 + 1).factorial : ℕ) : ℝ) =
        ((p : ℝ) + 2) * (((p + 1).factorial : ℕ) : ℝ) := by
      simp only [Nat.factorial_succ]
      push_cast
      ring
    have hTp : T ^ (p + 1) ≤ 1 := pow_le_one₀ hT0 hT1
    have hnum :
        T ^ (p + 1) * Real.exp (-(a * T)) + ((p : ℝ) + 1) * endMomentTail a T p ≤
          (1 + ((p : ℝ) + 1) * (((p + 1).factorial : ℕ) : ℝ)) * Real.exp (-(a * T)) := by
      have h1' := mul_le_mul_of_nonneg_left ih (by linarith : (0 : ℝ) ≤ (p : ℝ) + 1)
      have h2' := mul_le_mul_of_nonneg_right hTp hE.le
      nlinarith
    have hM : 0 ≤ (1 + ((p : ℝ) + 1) * (((p + 1).factorial : ℕ) : ℝ)) *
        Real.exp (-(a * T)) := by positivity
    have hstep : endMomentTail a T (p + 1) ≤
        (1 + ((p : ℝ) + 1) * (((p + 1).factorial : ℕ) : ℝ)) * Real.exp (-(a * T)) := by
      simp only [endMomentTail]
      exact div_le_of_le_of_one_le _ _ _ ha hM hnum
    have hcmp : 1 + ((p : ℝ) + 1) * (((p + 1).factorial : ℕ) : ℝ) ≤
        (((p + 1 + 1).factorial : ℕ) : ℝ) := by
      rw [hfac]; nlinarith
    exact le_trans hstep (mul_le_mul_of_nonneg_right hcmp hE.le)

/-- The Gaussian-moment tail sum is at most a single explicit constant times
`exp(-b T²)`. -/
theorem saddle_tail_sum_le (i : ℕ) (c b T : ℝ) (n : ℕ) (hb : 1 ≤ 2 * b) (hT : 0 < T)
    (hT1 : T ≤ 1) (hbT : 1 ≤ 2 * b * T) :
    ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ * saddleTailBound b T (i + 3 * m) ≤
      (∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ)) *
        Real.exp (-(b * T ^ 2)) := by
  rw [Finset.sum_mul]
  refine Finset.sum_le_sum (fun m _ => ?_)
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (saddleTailBound_le b T hb hT hT1 hbT _) (norm_nonneg _)

/-- The endpoint-moment tail sum, likewise. -/
theorem end_tail_sum_le (a T : ℝ) (P : Polynomial ℂ) (ha : 1 ≤ a) (hT0 : 0 ≤ T) (hT1 : T ≤ 1) :
    ∑ p ∈ Finset.range (P.natDegree + 1), ‖P.coeff p‖ * endMomentTail a T p ≤
      (∑ p ∈ Finset.range (P.natDegree + 1),
        ‖P.coeff p‖ * (((p + 1).factorial : ℕ) : ℝ)) * Real.exp (-(a * T)) := by
  rw [Finset.sum_mul]
  refine Finset.sum_le_sum (fun p _ => ?_)
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (endMomentTail_le a T ha hT0 hT1 p) (norm_nonneg _)

end ThreeTen
end DirichletDivisor
