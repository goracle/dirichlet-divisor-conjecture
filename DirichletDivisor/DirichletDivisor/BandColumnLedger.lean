import DirichletDivisor.BandTruncChoice

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- Distance from `N/a` to the nearest integer. -/
noncomputable def colDist (N : ℝ) (a : ℕ) : ℝ :=
  |N / (a : ℝ) - (round (N / (a : ℝ)) : ℝ)|

/-- The band cosine sum of column `a`. -/
noncomputable def colSum (T N : ℝ) (m M a : ℕ) : ℝ :=
  ∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))

open Classical in
/-- The explicit evaluation of column `a`: the finite position-space average for near columns,
and `0` for far columns. -/
noncomputable def colEval (T N A : ℝ) (a : ℕ) : ℝ :=
  if colDist N a < nearThreshold T N A then
    T⁻¹ * ∫ s in (1 / 2 : ℝ)..1,
      (dilKernel (T / s * colDist N a)
        + ∑ k ∈ Finset.range (truncLen T N A dilC),
            (dilKernel (T / s * (colDist N a + ((k : ℝ) + 1)))
              + dilKernel (T / s * (colDist N a - ((k : ℝ) + 1)))))
  else 0

theorem cos_reduce_round (n : ℕ) (y : ℝ) :
    Real.cos (2 * Real.pi * (n : ℝ) * y)
      = Real.cos (2 * Real.pi * (n : ℝ) * |y - (round y : ℝ)|) := by
  have h1 : Real.cos (2 * Real.pi * (n : ℝ) * y)
      = Real.cos (2 * Real.pi * (n : ℝ) * (y - (round y : ℝ))) := by
    rw [show 2 * Real.pi * (n : ℝ) * y
        = 2 * Real.pi * (n : ℝ) * (y - (round y : ℝ)) + (((n : ℤ) * round y : ℤ) : ℝ) *
          (2 * Real.pi) by push_cast; ring, Real.cos_add_int_mul_two_pi]
  rw [h1]
  rcases le_total 0 (y - (round y : ℝ)) with h | h
  · rw [abs_of_nonneg h]
  · rw [abs_of_nonpos h, mul_neg, Real.cos_neg]

theorem colSum_eq_dist (T N : ℝ) (m M a : ℕ) :
    colSum T N m M a
      = ∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) *
          Real.cos (2 * Real.pi * (n : ℝ) * colDist N a) := by
  unfold colSum colDist
  apply Finset.sum_congr rfl
  intro n _
  rw [cos_reduce_round n (N / (a : ℝ))]

/-- Constant of the per-column error. -/
noncomputable def colConst : ℝ :=
  3 * dilK * (1 + (1 + 768 / dilC ^ 4)) * (1 / 2)
    + dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * (1 / 2)

theorem colConst_nonneg : 0 ≤ colConst := by
  have := dilK_nonneg; have := dilC_pos
  unfold colConst
  positivity

/-- **Per-column error.**  Every column's band sum is within `T⁻¹ · colConst · N^{-A}` of
its explicit evaluation (finite position-space sum if near, `0` if far). -/
theorem column_error_le (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hb : A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2)) (a : ℕ) :
    |colSum T N m M a - colEval T N A a| ≤ T⁻¹ * (colConst * N ^ (-A)) := by
  classical
  have hT0 : 0 < T := by linarith
  have hN0 : 0 < N := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN0.le _
  have hz := abs_sub_round (N / (a : ℝ))
  have hz0 : 0 ≤ colDist N a := abs_nonneg _
  have hz1 : colDist N a ≤ 1 / 2 := hz
  by_cases hnear : colDist N a < nearThreshold T N A
  · have hev : colEval T N A a = T⁻¹ * ∫ s in (1 / 2 : ℝ)..1,
        (dilKernel (T / s * colDist N a)
          + ∑ k ∈ Finset.range (truncLen T N A dilC),
              (dilKernel (T / s * (colDist N a + ((k : ℝ) + 1)))
                + dilKernel (T / s * (colDist N a - ((k : ℝ) + 1))))) := by
      unfold colEval
      rw [if_pos hnear]
    rw [hev, colSum_eq_dist]
    have h := partWeight_near_eval_small T hT m M hm1 hmT hMT (colDist N a) hz0 hz1 N A hN hA
    refine h.trans (mul_le_mul_of_nonneg_left ?_ hTinv)
    have hk : 0 ≤ 3 * dilK * (1 + (1 + 768 / dilC ^ 4)) * (1 / 2) := by
      have := dilK_nonneg; have := dilC_pos; positivity
    unfold colConst
    nlinarith [mul_nonneg hk hNA]
  · have hev : colEval T N A a = 0 := by
      unfold colEval
      rw [if_neg hnear]
    rw [hev, sub_zero]
    have hfar : nearThreshold T N A ≤ |N / (a : ℝ) - (round (N / (a : ℝ)) : ℝ)| := by
      unfold colDist at hnear
      exact not_lt.mp hnear
    have h := band_far_of_not_near T hT m M hm1 hmT hMT (N / (a : ℝ)) N A hN hA hb hfar
    rw [exp_neg_mul_log_eq N A hN0] at h
    unfold colSum
    refine h.trans (mul_le_mul_of_nonneg_left ?_ hTinv)
    have hk2 : 0 ≤ dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * (1 / 2) := by
      have := dilK_nonneg; have := dilC_pos; positivity
    unfold colConst
    nlinarith [mul_nonneg hk2 hNA]

/-- **Band ledger over all columns.**  With column coefficients `|c a| ≤ C`, replacing every
column's band sum by its explicit evaluation costs at most `Y · C · T⁻¹ · colConst · N^{-A}`. -/
theorem band_ledger_le (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hb : A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2))
    (Y : ℕ) (c : ℕ → ℝ) (C : ℝ) (hc : ∀ a, |c a| ≤ C) :
    |∑ a ∈ Icc 1 Y, c a * (colSum T N m M a - colEval T N A a)|
      ≤ (Y : ℝ) * (C * (T⁻¹ * (colConst * N ^ (-A)))) := by
  have hN0 : 0 < N := by linarith
  have hC : 0 ≤ C := le_trans (abs_nonneg _) (hc 0)
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 (by linarith)
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN0.le _
  have hpos : 0 ≤ C * (T⁻¹ * (colConst * N ^ (-A))) :=
    mul_nonneg hC (mul_nonneg hTinv (mul_nonneg colConst_nonneg hNA))
  have hterm : ∀ a ∈ Icc 1 Y, |c a * (colSum T N m M a - colEval T N A a)|
      ≤ C * (T⁻¹ * (colConst * N ^ (-A))) := by
    intro a _
    rw [abs_mul]
    exact mul_le_mul (hc a) (column_error_le T hT m M hm1 hmT hMT N A hN hA hb a)
      (abs_nonneg _) hC
  calc |∑ a ∈ Icc 1 Y, c a * (colSum T N m M a - colEval T N A a)|
      ≤ ∑ a ∈ Icc 1 Y, |c a * (colSum T N m M a - colEval T N A a)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ a ∈ Icc 1 Y, C * (T⁻¹ * (colConst * N ^ (-A))) := Finset.sum_le_sum hterm
    _ = (Y : ℝ) * (C * (T⁻¹ * (colConst * N ^ (-A)))) := by
        rw [Finset.sum_const, Nat.card_Icc, nsmul_eq_mul]
        simp

end ThreeTen
end DirichletDivisor
