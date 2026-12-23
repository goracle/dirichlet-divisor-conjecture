module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleTailClosed

@[expose] public section

set_option linter.style.whitespace false

/-!
# Gaussian-moment tail bounds without the cutoff restriction `T ≤ 1`

`CubicSaddleTailClosed` bounds the truncation tails `saddleTailBound b T k` and
`endMomentTail a T p` by a factorial times a single exponential, but only for cutoffs `T ≤ 1`
(the Gaussian regime `β ≥ L/π`).  For small `β` the natural cutoff `T = √(L/(πβ))` exceeds `1`.
Here the same bounds hold with an extra factor `(max 1 T)^k`:
`saddleTailBound b T k ≤ (k+1)! · (max 1 T)^k · exp(-b T²)` (for `1 ≤ 2b`, `1 ≤ 2bT`) and
`endMomentTail a T p ≤ (p+1)! · (max 1 T)^p · exp(-a T)` (for `1 ≤ a`).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem saddleTailBound_le_gen (b T : ℝ) (hb : 1 ≤ 2 * b) (hT : 0 < T)
    (hbT : 1 ≤ 2 * b * T) (k : ℕ) :
    saddleTailBound b T k ≤
      (((k + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ k * Real.exp (-(b * T ^ 2)) := by
  have hE := Real.exp_pos (-(b * T ^ 2))
  have hTm1 : (1 : ℝ) ≤ max 1 T := le_max_left _ _
  have hTT : T ≤ max 1 T := le_max_right _ _
  have h0 : saddleTailBound b T 0 ≤ Real.exp (-(b * T ^ 2)) := by
    simp only [saddleTailBound]
    exact div_le_of_le_of_one_le _ _ _ hbT hE.le le_rfl
  have h1 : saddleTailBound b T 1 ≤ Real.exp (-(b * T ^ 2)) := by
    simp only [saddleTailBound]
    exact div_le_of_le_of_one_le _ _ _ hb hE.le le_rfl
  have key : ∀ k : ℕ,
      saddleTailBound b T k ≤
        (((k + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ k * Real.exp (-(b * T ^ 2)) ∧
      saddleTailBound b T (k + 1) ≤
        (((k + 1 + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (k + 1) *
          Real.exp (-(b * T ^ 2)) := by
    intro k
    induction k with
    | zero =>
      refine ⟨?_, ?_⟩
      · have : (((0 + 1).factorial : ℕ) : ℝ) = 1 := by norm_num
        rw [this]; simpa using h0
      · have : (((0 + 1 + 1).factorial : ℕ) : ℝ) = 2 := by norm_num [Nat.factorial]
        rw [this]
        simp only [zero_add, pow_one]
        nlinarith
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
      set F : ℝ := (((k + 1).factorial : ℕ) : ℝ) with hFdef
      set E : ℝ := Real.exp (-(b * T ^ 2)) with hEdef
      set P : ℝ := (max 1 T) ^ (k + 1) with hP
      have hP0 : 0 ≤ P := by positivity
      have hpow : (max 1 T) ^ k ≤ P := pow_le_pow_right₀ hTm1 (Nat.le_succ k)
      have hTp : T ^ (k + 1) ≤ P := pow_le_pow_left₀ hT.le hTT _
      have h2 : F * (max 1 T) ^ k * E ≤ F * P * E :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hpow (by linarith)) hE.le
      have h3 : T ^ (k + 1) * E ≤ P * E := mul_le_mul_of_nonneg_right hTp hE.le
      have hnum :
          ((k : ℝ) + 1) * saddleTailBound b T k + T ^ (k + 1) * E ≤
            (((k : ℝ) + 1) * F + 1) * P * E := by
        have h1' := mul_le_mul_of_nonneg_left ih.1 (by linarith : (0 : ℝ) ≤ (k : ℝ) + 1)
        have h4 := mul_le_mul_of_nonneg_left h2 (by linarith : (0 : ℝ) ≤ (k : ℝ) + 1)
        nlinarith
      have hM : 0 ≤ (((k : ℝ) + 1) * F + 1) * P * E := by positivity
      have hstep : saddleTailBound b T (k + 2) ≤ (((k : ℝ) + 1) * F + 1) * P * E := by
        simp only [saddleTailBound]
        exact div_le_of_le_of_one_le _ _ _ hb hM hnum
      have hA : ((k : ℝ) + 1) * F + 1 ≤ (((k + 1 + 1 + 1).factorial : ℕ) : ℝ) := by
        rw [hfac]; nlinarith
      have hQ : P ≤ (max 1 T) ^ (k + 1 + 1) := pow_le_pow_right₀ hTm1 (Nat.le_succ _)
      have hG0 : (0 : ℝ) ≤ (((k + 1 + 1 + 1).factorial : ℕ) : ℝ) := by positivity
      have hAQ := mul_le_mul hA hQ hP0 hG0
      have := mul_le_mul_of_nonneg_right hAQ hE.le
      exact le_trans hstep this
  exact (key k).1

theorem endMomentTail_le_gen (a T : ℝ) (ha : 1 ≤ a) (hT0 : 0 ≤ T) (p : ℕ) :
    endMomentTail a T p ≤
      (((p + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ p * Real.exp (-(a * T)) := by
  have hE := Real.exp_pos (-(a * T))
  have hTm1 : (1 : ℝ) ≤ max 1 T := le_max_left _ _
  have hTT : T ≤ max 1 T := le_max_right _ _
  induction p with
  | zero =>
    have : (((0 + 1).factorial : ℕ) : ℝ) = 1 := by norm_num
    rw [this]
    simp only [endMomentTail, pow_zero, one_mul, mul_one]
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
    set F : ℝ := (((p + 1).factorial : ℕ) : ℝ) with hFdef
    set E : ℝ := Real.exp (-(a * T)) with hEdef
    set P : ℝ := (max 1 T) ^ (p + 1) with hP
    have hP0 : 0 ≤ P := by positivity
    have hpow : (max 1 T) ^ p ≤ P := pow_le_pow_right₀ hTm1 (Nat.le_succ p)
    have hTp : T ^ (p + 1) ≤ P := pow_le_pow_left₀ hT0 hTT _
    have h2 : F * (max 1 T) ^ p * E ≤ F * P * E :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hpow (by linarith)) hE.le
    have h3 : T ^ (p + 1) * E ≤ P * E := mul_le_mul_of_nonneg_right hTp hE.le
    have hnum :
        T ^ (p + 1) * E + ((p : ℝ) + 1) * endMomentTail a T p ≤
          (1 + ((p : ℝ) + 1) * F) * P * E := by
      have h1' := mul_le_mul_of_nonneg_left ih (by linarith : (0 : ℝ) ≤ (p : ℝ) + 1)
      have h4 := mul_le_mul_of_nonneg_left h2 (by linarith : (0 : ℝ) ≤ (p : ℝ) + 1)
      nlinarith
    have hM : 0 ≤ (1 + ((p : ℝ) + 1) * F) * P * E := by positivity
    have hstep : endMomentTail a T (p + 1) ≤ (1 + ((p : ℝ) + 1) * F) * P * E := by
      simp only [endMomentTail]
      exact div_le_of_le_of_one_le _ _ _ ha hM hnum
    have hA : 1 + ((p : ℝ) + 1) * F ≤ (((p + 1 + 1).factorial : ℕ) : ℝ) := by
      rw [hfac]; nlinarith
    have hG0 : (0 : ℝ) ≤ (((p + 1 + 1).factorial : ℕ) : ℝ) := by positivity
    have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hA le_rfl) hE.le
    calc endMomentTail a T (p + 1) ≤ (1 + ((p : ℝ) + 1) * F) * P * E := hstep
      _ ≤ (((p + 1 + 1).factorial : ℕ) : ℝ) * P * E :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hA hP0) hE.le

/-- Gaussian-moment tail sum, general cutoff. -/
theorem saddle_tail_sum_le_gen (i : ℕ) (c b T : ℝ) (n : ℕ) (hb : 1 ≤ 2 * b) (hT : 0 < T)
    (hbT : 1 ≤ 2 * b * T) :
    ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ * saddleTailBound b T (i + 3 * m) ≤
      (∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * ((((i + 3 * m + 1).factorial : ℕ) : ℝ) *
          (max 1 T) ^ (i + 3 * m))) *
        Real.exp (-(b * T ^ 2)) := by
  rw [Finset.sum_mul]
  refine Finset.sum_le_sum (fun m _ => ?_)
  have h := saddleTailBound_le_gen b T hb hT hbT (i + 3 * m)
  calc ‖saddleMomentCoeff i c m‖ * saddleTailBound b T (i + 3 * m)
      ≤ ‖saddleMomentCoeff i c m‖ * ((((i + 3 * m + 1).factorial : ℕ) : ℝ) *
          (max 1 T) ^ (i + 3 * m) * Real.exp (-(b * T ^ 2))) :=
        mul_le_mul_of_nonneg_left h (norm_nonneg _)
    _ = _ := by ring

/-- Endpoint-moment tail sum, general cutoff. -/
theorem end_tail_sum_le_gen (a T : ℝ) (P : Polynomial ℂ) (ha : 1 ≤ a) (hT0 : 0 ≤ T) :
    ∑ p ∈ Finset.range (P.natDegree + 1), ‖P.coeff p‖ * endMomentTail a T p ≤
      (∑ p ∈ Finset.range (P.natDegree + 1),
        ‖P.coeff p‖ * ((((p + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ p)) *
        Real.exp (-(a * T)) := by
  rw [Finset.sum_mul]
  refine Finset.sum_le_sum (fun p _ => ?_)
  have h := endMomentTail_le_gen a T ha hT0 p
  calc ‖P.coeff p‖ * endMomentTail a T p
      ≤ ‖P.coeff p‖ * ((((p + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ p *
          Real.exp (-(a * T))) := mul_le_mul_of_nonneg_left h (norm_nonneg _)
    _ = _ := by ring

end ThreeTen
end DirichletDivisor
