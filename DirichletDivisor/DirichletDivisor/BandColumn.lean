module
public import DirichletDivisor.BandPartAvg

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # Per-column band bound for arbitrary real `y`, and the far-column smallness

For a column `a` the relevant argument is `y = N/a`.  The band cosine sum is `1`-periodic and even
in `y`, so only the distance `z = |y − round y| ≤ 1/2` to the nearest integer matters.  Columns with
`z` large (`dilC √(T z) ≥ A ln N`) contribute at most `N^{-A}` times a constant. -/

theorem partWeight_cos_sum_le_any (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (y : ℝ) :
    |∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * y)|
      ≤ T⁻¹ * (partBandBound T |y - (round y : ℝ)| * (1 / 2)) := by
  have hr := abs_sub_round y
  have hcos : ∀ n : ℕ, Real.cos (2 * Real.pi * (n : ℝ) * y)
      = Real.cos (2 * Real.pi * (n : ℝ) * |y - (round y : ℝ)|) := by
    intro n
    have h1 : Real.cos (2 * Real.pi * (n : ℝ) * y)
        = Real.cos (2 * Real.pi * (n : ℝ) * (y - (round y : ℝ))) := by
      rw [show 2 * Real.pi * (n : ℝ) * y
          = 2 * Real.pi * (n : ℝ) * (y - (round y : ℝ)) + (((n : ℤ) * round y : ℤ) : ℝ) *
            (2 * Real.pi) by push_cast; ring, Real.cos_add_int_mul_two_pi]
    rw [h1]
    rcases le_total 0 (y - (round y : ℝ)) with h | h
    · rw [abs_of_nonneg h]
    · rw [abs_of_nonpos h, mul_neg, Real.cos_neg]
  have hsum : ∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * y)
      = ∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) *
          Real.cos (2 * Real.pi * (n : ℝ) * |y - (round y : ℝ)|) := by
    apply Finset.sum_congr rfl
    intro n _
    rw [hcos n]
  rw [hsum]
  exact partWeight_cos_sum_le T hT m M hm1 hmT hMT _ (abs_nonneg _) hr

/-- `partBandBound` is at most `3 K (1 + K₁) e^{-A ln N}` when both exponentials are that small. -/
theorem partBandBound_le (T x N A : ℝ) (hN : 0 < N)
    (ha : A * Real.log N ≤ dilC * Real.sqrt (T * x))
    (hb : A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2))
    (hT : 0 ≤ T) :
    partBandBound T x ≤ 3 * dilK * (1 + (1 + 768 / dilC ^ 4)) * Real.exp (-(A * Real.log N)) := by
  have hK1 : 0 ≤ 1 + 768 / dilC ^ 4 := by have := dilC_pos; positivity
  have hdk := dilK_nonneg
  set E := Real.exp (-(A * Real.log N)) with hE
  have hEpos : 0 ≤ E := (Real.exp_pos _).le
  have e1 : Real.exp (-(dilC * Real.sqrt (T * x))) ≤ E :=
    Real.exp_le_exp.2 (neg_le_neg ha)
  have e3 : Real.exp (-((dilC / 2) * Real.sqrt (T / 2))) ≤ E :=
    Real.exp_le_exp.2 (neg_le_neg hb)
  have e2 : Real.exp (-((dilC / 2) * Real.sqrt T)) ≤ E := by
    refine le_trans (Real.exp_le_exp.2 (neg_le_neg ?_)) e3
    exact mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (by linarith))
      (by have := dilC_pos; linarith)
  unfold partBandBound
  have t1 : dilK * Real.exp (-(dilC * Real.sqrt (T * x))) ≤ dilK * E :=
    mul_le_mul_of_nonneg_left e1 hdk
  have t2 : dilK * (Real.exp (-((dilC / 2) * Real.sqrt T)) * (1 + 768 / dilC ^ 4))
      ≤ dilK * (E * (1 + 768 / dilC ^ 4)) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right e2 hK1) hdk
  have t3 : 2 * dilK * (Real.exp (-(dilC * Real.sqrt (T * x)))
        + Real.exp (-((dilC / 2) * Real.sqrt (T / 2))) * (1 + 768 / dilC ^ 4))
      ≤ 2 * dilK * (E + E * (1 + 768 / dilC ^ 4)) :=
    mul_le_mul_of_nonneg_left (add_le_add e1 (mul_le_mul_of_nonneg_right e3 hK1))
      (by positivity)
  have hrewrite : dilK * E + dilK * (E * (1 + 768 / dilC ^ 4))
      + 2 * dilK * (E + E * (1 + 768 / dilC ^ 4))
      = 3 * dilK * (1 + (1 + 768 / dilC ^ 4)) * E := by ring
  linarith

/-- A far column: if `dilC √(T z) ≥ A ln N` (`z` the distance of `y` to the nearest integer) and
`(dilC/2) √(T/2) ≥ A ln N`, the band cosine sum is at most `T⁻¹ (3K(1+K₁)/2) N^{-A}`. -/
theorem far_column_band_small (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (y N A : ℝ) (hN : 0 < N)
    (ha : A * Real.log N ≤ dilC * Real.sqrt (T * |y - (round y : ℝ)|))
    (hb : A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2)) :
    |∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * y)|
      ≤ T⁻¹ * (3 * dilK * (1 + (1 + 768 / dilC ^ 4)) * Real.exp (-(A * Real.log N)) * (1 / 2)) := by
  have h1 := partWeight_cos_sum_le_any T hT m M hm1 hmT hMT y
  have h2 := partBandBound_le T |y - (round y : ℝ)| N A hN ha hb (by linarith)
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 (by linarith)
  refine h1.trans (mul_le_mul_of_nonneg_left ?_ hTinv)
  exact mul_le_mul_of_nonneg_right h2 (by norm_num)

end ThreeTen
end DirichletDivisor
