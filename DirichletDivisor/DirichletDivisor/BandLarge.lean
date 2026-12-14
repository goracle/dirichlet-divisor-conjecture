import DirichletDivisor.BandColumnLedger

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- For `N ≥ (120 A)^60 (real power)` and `T ≥ N^{1/15}`: `A ln N ≤ (dilC/2) √(T/2)`. -/
theorem hb_of_large (N T A : ℝ) (hA : 0 ≤ A) (hN : (120 * A) ^ (60 : ℝ) ≤ N) (hN1 : 1 ≤ N)
    (hT : N ^ (1 / 15 : ℝ) ≤ T) :
    A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2) := by
  have hN0 : 0 < N := by linarith
  have hdc : dilC / 2 = Real.sqrt (1 / 2) := by
    unfold dilC
    ring
  -- lower bound for the right side
  have hhalf : N ^ (1 / 30 : ℝ) / 2 ≤ Real.sqrt (T / 4) := by
    apply Real.le_sqrt_of_sq_le
    have e : (N ^ (1 / 30 : ℝ) / 2) ^ 2 = N ^ (1 / 15 : ℝ) / 4 := by
      rw [div_pow, ← Real.rpow_natCast, ← Real.rpow_mul hN0.le]
      norm_num
    rw [e]
    linarith
  have hrhs : Real.sqrt (T / 4) ≤ (dilC / 2) * Real.sqrt (T / 2) := by
    rw [hdc, ← Real.sqrt_mul (by norm_num)]
    apply le_of_eq
    congr 1
    ring
  -- upper bound for the left side
  have hlog : Real.log N ≤ N ^ (1 / 60 : ℝ) / (1 / 60) :=
    Real.log_le_rpow_div hN0.le (by norm_num)
  have hp : 0 < N ^ (1 / 60 : ℝ) := Real.rpow_pos_of_pos hN0 _
  have h120 : 120 * A ≤ N ^ (1 / 60 : ℝ) := by
    have h := Real.rpow_le_rpow (Real.rpow_nonneg (by linarith) _) hN
      (show (0 : ℝ) ≤ 1 / 60 by norm_num)
    rw [← Real.rpow_mul (by linarith)] at h
    have e : (60 : ℝ) * (1 / 60) = 1 := by norm_num
    rw [e, Real.rpow_one] at h
    exact h
  have hsplit : N ^ (1 / 30 : ℝ) = N ^ (1 / 60 : ℝ) * N ^ (1 / 60 : ℝ) := by
    rw [← Real.rpow_add hN0]
    norm_num
  have hlhs : A * Real.log N ≤ N ^ (1 / 30 : ℝ) / 2 := by
    have h1 : A * Real.log N ≤ A * (N ^ (1 / 60 : ℝ) / (1 / 60)) :=
      mul_le_mul_of_nonneg_left hlog hA
    have h2 : A * (N ^ (1 / 60 : ℝ) / (1 / 60)) = 60 * A * N ^ (1 / 60 : ℝ) := by
      field_simp
    rw [h2] at h1
    have h3 : 60 * A * N ^ (1 / 60 : ℝ) ≤ N ^ (1 / 60 : ℝ) * N ^ (1 / 60 : ℝ) / 2 := by
      nlinarith [mul_le_mul_of_nonneg_right h120 hp.le]
    rw [hsplit]
    linarith
  linarith

/-- **Band ledger, large-`N` form.**  For `N ≥ (120A)^60`, `T ≥ N^{1/15}`, the total error from
replacing every column's band sum by its explicit evaluation is at most
`N^{11/30} · C · colConst · N^{-A}` when `Y ≤ N^{11/30}`. -/
theorem band_ledger_large (T : ℝ) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN1 : 1 ≤ N) (hA : 0 ≤ A)
    (hN : (120 * A) ^ (60 : ℝ) ≤ N) (hTH : N ^ (1 / 15 : ℝ) ≤ T)
    (Y : ℕ) (hY : (Y : ℝ) ≤ N ^ (11 / 30 : ℝ)) (c : ℕ → ℝ) (C : ℝ) (hc : ∀ a, |c a| ≤ C) :
    |∑ a ∈ Icc 1 Y, c a * (colSum T N m M a - colEval T N A a)|
      ≤ N ^ (11 / 30 : ℝ) * (C * (colConst * N ^ (-A))) := by
  have hN0 : 0 < N := by linarith
  have hT1 : 1 ≤ T := by
    have : 1 ≤ N ^ (1 / 15 : ℝ) := Real.one_le_rpow hN1 (by norm_num)
    linarith
  have hb := hb_of_large N T A hA hN hN1 hTH
  have h := band_ledger_le T hT1 m M hm1 hmT hMT N A hN1 hA hb Y c C hc
  have hC : 0 ≤ C := le_trans (abs_nonneg _) (hc 0)
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN0.le _
  have hTinv : T⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hT1
  have hinner : 0 ≤ C * (colConst * N ^ (-A)) :=
    mul_nonneg hC (mul_nonneg colConst_nonneg hNA)
  have h1 : C * (T⁻¹ * (colConst * N ^ (-A))) ≤ C * (colConst * N ^ (-A)) := by
    apply mul_le_mul_of_nonneg_left _ hC
    have : 0 ≤ colConst * N ^ (-A) := mul_nonneg colConst_nonneg hNA
    nlinarith
  have h2 : (Y : ℝ) * (C * (T⁻¹ * (colConst * N ^ (-A))))
      ≤ N ^ (11 / 30 : ℝ) * (C * (colConst * N ^ (-A))) := by
    have hYn : 0 ≤ (Y : ℝ) := Nat.cast_nonneg Y
    calc (Y : ℝ) * (C * (T⁻¹ * (colConst * N ^ (-A))))
        ≤ (Y : ℝ) * (C * (colConst * N ^ (-A))) := mul_le_mul_of_nonneg_left h1 hYn
      _ ≤ N ^ (11 / 30 : ℝ) * (C * (colConst * N ^ (-A))) :=
          mul_le_mul_of_nonneg_right hY hinner
  exact h.trans h2

end ThreeTen
end DirichletDivisor
