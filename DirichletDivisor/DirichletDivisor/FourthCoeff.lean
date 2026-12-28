import DirichletDivisor.SqrtSeries

set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset

theorem choose_half_four : Ring.choose (1 / 2 : ℂ) 4 = -5 / 128 := by
  have h1 := choose_succ_mul (1 / 2 : ℂ) 0
  have h2 := choose_succ_mul (1 / 2 : ℂ) 1
  have h3 := choose_succ_mul (1 / 2 : ℂ) 2
  have h4 := choose_succ_mul (1 / 2 : ℂ) 3
  have c0 : Ring.choose (1 / 2 : ℂ) 0 = 1 := by simp
  simp only [Nat.cast_zero, zero_add, mul_one, Nat.cast_one, sub_zero] at h1
  norm_num at h2 h3 h4
  have e1 : Ring.choose (1 / 2 : ℂ) 1 = 1 / 2 := by rw [c0] at h1; simpa using h1
  have e2 : Ring.choose (1 / 2 : ℂ) 2 = -1 / 8 := by
    linear_combination (1 / 2 : ℂ) * h2
  have e3 : Ring.choose (1 / 2 : ℂ) 3 = 1 / 16 := by
    rw [e2] at h3; linear_combination (1 / 3 : ℂ) * h3
  rw [e3] at h4
  linear_combination (1 / 4 : ℂ) * h4

/-- Paper eq. (15): `|α₄| ≤ (5/64) √N X^{-3/2} K⁴` for `α₄ = (5/64)√(N a B)(K/B)⁴` when
`a ≤ B` and `X ≤ a B`. -/
theorem alpha4_le (N a B K X : ℝ) (hN : 0 ≤ N) (ha : 0 < a) (haB : a ≤ B) (hX : 0 < X)
    (hXa : X ≤ a * B) (hK : 0 ≤ K) :
    (5 / 64) * Real.sqrt (N * a * B) * (K / B) ^ 4
      ≤ (5 / 64) * Real.sqrt N * X ^ (-(3 / 2 : ℝ)) * K ^ 4 := by
  have hB : 0 < B := lt_of_lt_of_le ha haB
  have hab : 0 < a * B := mul_pos ha hB
  -- √(N a B) B⁻⁴ = √N (aB)^{-3/2} (a/B)²
  have e : Real.sqrt (N * a * B) * (K / B) ^ 4
      = Real.sqrt N * (a * B) ^ (-(3 / 2 : ℝ)) * (a / B) ^ 2 * K ^ 4 := by
    have h1 : Real.sqrt (N * a * B) = Real.sqrt N * (a * B) ^ (1 / 2 : ℝ) := by
      rw [mul_assoc, Real.sqrt_mul hN, Real.sqrt_eq_rpow (a * B)]
    have h2 : (a * B) ^ (1 / 2 : ℝ) = (a * B) ^ (-(3 / 2 : ℝ)) * (a * B) ^ 2 := by
      rw [← Real.rpow_natCast, ← Real.rpow_add hab]; norm_num
    rw [h1, h2, div_pow]
    field_simp
  have hr : (a / B) ^ 2 ≤ 1 := pow_le_one₀ (by positivity) ((div_le_one hB).2 haB)
  have hp : (a * B) ^ (-(3 / 2 : ℝ)) ≤ X ^ (-(3 / 2 : ℝ)) :=
    Real.rpow_le_rpow_of_nonpos hX hXa (by norm_num)
  have hs := Real.sqrt_nonneg N
  have hK4 : 0 ≤ K ^ 4 := by positivity
  have hp0 : 0 ≤ (a * B) ^ (-(3 / 2 : ℝ)) := Real.rpow_nonneg hab.le _
  rw [mul_assoc (5 / 64), e, ← mul_assoc, ← mul_assoc]
  have : Real.sqrt N * (a * B) ^ (-(3 / 2 : ℝ)) * (a / B) ^ 2 * K ^ 4
      ≤ Real.sqrt N * X ^ (-(3 / 2 : ℝ)) * K ^ 4 := by
    refine mul_le_mul_of_nonneg_right ?_ hK4
    calc Real.sqrt N * (a * B) ^ (-(3 / 2 : ℝ)) * (a / B) ^ 2
        ≤ Real.sqrt N * (a * B) ^ (-(3 / 2 : ℝ)) * 1 := mul_le_mul_of_nonneg_left hr (by positivity)
      _ ≤ Real.sqrt N * X ^ (-(3 / 2 : ℝ)) := by
        rw [mul_one]; exact mul_le_mul_of_nonneg_left hp hs
  nlinarith [this]

end DirichletDivisor
