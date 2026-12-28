import Mathlib

set_option linter.style.whitespace false

namespace DirichletDivisor

open Polynomial Finset

/-! # Dyadic rounding of polynomial coefficients (paper eq. (10)) -/

/-- Round to the grid `2^{-q}(ℤ + iℤ)`. -/
noncomputable def dyadicRound (q : ℕ) (z : ℂ) : ℂ :=
  ⟨(round (z.re * 2 ^ q) : ℝ) / 2 ^ q, (round (z.im * 2 ^ q) : ℝ) / 2 ^ q⟩

theorem norm_dyadicRound_sub (q : ℕ) (z : ℂ) : ‖dyadicRound q z - z‖ ≤ (1 / 2 : ℝ) ^ q := by
  have hp : (0 : ℝ) < 2 ^ q := by positivity
  have h1 : |(round (z.re * 2 ^ q) : ℝ) / 2 ^ q - z.re| ≤ (1 / 2) / 2 ^ q := by
    have := abs_sub_round (z.re * 2 ^ q)
    rw [show (round (z.re * 2 ^ q) : ℝ) / 2 ^ q - z.re
        = ((round (z.re * 2 ^ q) : ℝ) - z.re * 2 ^ q) / 2 ^ q by field_simp,
      abs_div, abs_of_pos hp, abs_sub_comm]
    exact div_le_div_of_nonneg_right this hp.le
  have h2 : |(round (z.im * 2 ^ q) : ℝ) / 2 ^ q - z.im| ≤ (1 / 2) / 2 ^ q := by
    have := abs_sub_round (z.im * 2 ^ q)
    rw [show (round (z.im * 2 ^ q) : ℝ) / 2 ^ q - z.im
        = ((round (z.im * 2 ^ q) : ℝ) - z.im * 2 ^ q) / 2 ^ q by field_simp,
      abs_div, abs_of_pos hp, abs_sub_comm]
    exact div_le_div_of_nonneg_right this hp.le
  have hn := Complex.norm_le_abs_re_add_abs_im (dyadicRound q z - z)
  have e1 : (dyadicRound q z - z).re = (round (z.re * 2 ^ q) : ℝ) / 2 ^ q - z.re := by
    simp [dyadicRound]
  have e2 : (dyadicRound q z - z).im = (round (z.im * 2 ^ q) : ℝ) / 2 ^ q - z.im := by
    simp [dyadicRound]
  rw [e1, e2] at hn
  calc _ ≤ _ := hn
    _ ≤ (1 / 2) / 2 ^ q + (1 / 2) / 2 ^ q := add_le_add h1 h2
    _ = (1 / 2 : ℝ) ^ q := by rw [one_div, inv_pow]; field_simp; norm_num

theorem dyadicRound_zero (q : ℕ) : dyadicRound q 0 = 0 := by
  simp [dyadicRound]; rfl

/-- **Dyadic coefficients (eq. (10)).**  A polynomial of degree `< n` is within `n 2^{-q}` on
`[0,1]` of a polynomial whose coefficients lie in `2^{-q}(ℤ + iℤ)` and whose `ℓ¹` norm grew by
at most `n 2^{-q}`. -/
theorem exists_dyadic_poly (P : ℂ[X]) (n q : ℕ) (hn : P.natDegree < n) :
    ∃ P' : ℂ[X], (∀ i, P'.coeff i = dyadicRound q (P.coeff i)) ∧
      (∀ x : ℝ, 0 ≤ x → x ≤ 1 → ‖P.eval (x : ℂ) - P'.eval (x : ℂ)‖ ≤ n * (1 / 2 : ℝ) ^ q) ∧
      ∑ i ∈ range n, ‖P'.coeff i‖ ≤ ∑ i ∈ range n, ‖P.coeff i‖ + n * (1 / 2 : ℝ) ^ q := by
  have hP : P = ∑ i ∈ range n, C (P.coeff i) * X ^ i := by
    conv_lhs => rw [P.as_sum_range' n hn]
    simp only [← C_mul_X_pow_eq_monomial]
  refine ⟨∑ i ∈ range n, C (dyadicRound q (P.coeff i)) * X ^ i, ?_, ?_, ?_⟩
  · intro i
    rw [Polynomial.finsetSum_coeff]
    simp only [coeff_C_mul, coeff_X_pow]
    by_cases hi : i < n
    · rw [Finset.sum_eq_single i]
      · simp
      · intro j _ hj; simp [Ne.symm hj]
      · intro h; exact absurd (Finset.mem_range.2 hi) h
    · rw [Finset.sum_eq_zero]
      · have : P.coeff i = 0 := coeff_eq_zero_of_natDegree_lt (by omega)
        rw [this, dyadicRound_zero]
      · intro j hj
        have : j ≠ i := by
          intro h; subst h; exact hi (Finset.mem_range.1 hj)
        simp [Ne.symm this]
  · intro x h0 h1
    have term : ∀ i : ℕ, ‖(C (P.coeff i) * X ^ i).eval (x : ℂ)
        - (C (dyadicRound q (P.coeff i)) * X ^ i).eval (x : ℂ)‖ ≤ (1 / 2 : ℝ) ^ q := by
      intro i
      rw [eval_mul, eval_mul, eval_C, eval_C, eval_pow, eval_X, ← sub_mul, norm_mul, norm_pow,
        Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg h0, norm_sub_rev]
      calc ‖dyadicRound q (P.coeff i) - P.coeff i‖ * x ^ i
          ≤ (1 / 2 : ℝ) ^ q * 1 :=
            mul_le_mul (norm_dyadicRound_sub q _) (pow_le_one₀ h0 h1) (by positivity)
              (by positivity)
        _ = _ := mul_one _
    have hd : P.eval (x : ℂ) - (∑ i ∈ range n, C (dyadicRound q (P.coeff i)) * X ^ i).eval (x : ℂ)
        = ∑ i ∈ range n, ((C (P.coeff i) * X ^ i).eval (x : ℂ)
          - (C (dyadicRound q (P.coeff i)) * X ^ i).eval (x : ℂ)) := by
      rw [Finset.sum_sub_distrib, ← Polynomial.eval_finsetSum, ← Polynomial.eval_finsetSum, ← hP]
    rw [hd]
    refine (norm_sum_le _ _).trans ?_
    calc _ ≤ ∑ i ∈ range n, (1 / 2 : ℝ) ^ q := Finset.sum_le_sum fun i _ => term i
      _ = n * (1 / 2 : ℝ) ^ q := by simp
  · have : ∀ i ∈ range n, ‖(∑ j ∈ range n, C (dyadicRound q (P.coeff j)) * X ^ j).coeff i‖
        ≤ ‖P.coeff i‖ + (1 / 2 : ℝ) ^ q := by
      intro i hi
      have hc : (∑ j ∈ range n, C (dyadicRound q (P.coeff j)) * X ^ j).coeff i
          = dyadicRound q (P.coeff i) := by
        rw [Polynomial.finsetSum_coeff]
        simp only [coeff_C_mul, coeff_X_pow]
        rw [Finset.sum_eq_single i]
        · simp
        · intro j _ hj; simp [Ne.symm hj]
        · intro h; exact absurd hi h
      rw [hc]
      have := norm_dyadicRound_sub q (P.coeff i)
      calc ‖dyadicRound q (P.coeff i)‖ = ‖(dyadicRound q (P.coeff i) - P.coeff i) + P.coeff i‖ := by
            ring_nf
        _ ≤ _ := (norm_add_le _ _).trans (by linarith)
    calc _ ≤ ∑ i ∈ range n, (‖P.coeff i‖ + (1 / 2 : ℝ) ^ q) := Finset.sum_le_sum this
      _ = _ := by rw [Finset.sum_add_distrib]; simp

end DirichletDivisor
