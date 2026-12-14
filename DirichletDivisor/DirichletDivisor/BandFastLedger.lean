import DirichletDivisor.BandLarge
import DirichletDivisor.BandTaylorPick

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- The threshold `T ≥ 2(2A ln N/dilC)²` follows from the `hb` form of the large-`T` hypothesis. -/
theorem hTl_of_hb (N T A : ℝ) (hT : 0 ≤ T)
    (hb : A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2))
    (hA0 : 0 ≤ A * Real.log N) :
    2 * (2 * A * Real.log N / dilC) ^ 2 ≤ T := by
  have hC := dilC_pos
  have hs : (A * Real.log N) ^ 2 ≤ (dilC / 2) ^ 2 * (T / 2) := by
    have h := pow_le_pow_left₀ hA0 hb 2
    rw [mul_pow (dilC / 2) (Real.sqrt (T / 2)) 2, Real.sq_sqrt (by linarith)] at h
    exact h
  have he : 2 * (2 * A * Real.log N / dilC) ^ 2 = 8 * (A * Real.log N) ^ 2 / dilC ^ 2 := by
    field_simp; ring
  rw [he, div_le_iff₀ (by positivity)]
  nlinarith [hs]

/-- **Fast band ledger.**  Replacing every column's band sum (`a ≤ Y`) by the polynomial
evaluation `colFast` with the chosen order costs at most `N^{11/30}·C·fastConst·N^{-A}`. -/
theorem band_fast_ledger_large (T : ℝ) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN1 : 1 ≤ N) (hA : 0 ≤ A)
    (hN : (120 * A) ^ (60 : ℝ) ≤ N) (hTH : N ^ (1 / 15 : ℝ) ≤ T)
    (Y : ℕ) (hY : (Y : ℝ) ≤ N ^ (11 / 30 : ℝ)) (c : ℕ → ℝ) (C : ℝ) (hc : ∀ a, |c a| ≤ C) :
    |∑ a ∈ Icc 1 Y, c a * (colSum T N m M a - colFast T N A (fastOrder N A) a)|
      ≤ N ^ (11 / 30 : ℝ) * (C * (fastConst * N ^ (-A))) := by
  have hN0 : 0 < N := by linarith
  have hT1 : 1 ≤ T := by
    have : 1 ≤ N ^ (1 / 15 : ℝ) := Real.one_le_rpow hN1 (by norm_num)
    linarith
  have hb := hb_of_large N T A hA hN hN1 hTH
  have hlog := Real.log_nonneg hN1
  have hTl := hTl_of_hb N T A (by linarith) hb (mul_nonneg hA hlog)
  have hC : 0 ≤ C := le_trans (abs_nonneg _) (hc 0)
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN0.le _
  have hTinv : T⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hT1
  have hX : 0 ≤ fastConst * N ^ (-A) := mul_nonneg fastConst_nonneg hNA
  have hK : 0 ≤ C * (fastConst * N ^ (-A)) := mul_nonneg hC hX
  have hterm : ∀ a ∈ Icc 1 Y,
      |c a * (colSum T N m M a - colFast T N A (fastOrder N A) a)|
        ≤ C * (fastConst * N ^ (-A)) := by
    intro a _
    rw [abs_mul]
    have h := column_fast_error_pick T hT1 m M hm1 hmT hMT N A hN1 hA hTl a
    calc |c a| * |colSum T N m M a - colFast T N A (fastOrder N A) a|
        ≤ C * (T⁻¹ * (fastConst * N ^ (-A))) :=
          mul_le_mul (hc a) h (abs_nonneg _) hC
      _ ≤ C * (fastConst * N ^ (-A)) :=
          mul_le_mul_of_nonneg_left (mul_le_of_le_one_left hX hTinv) hC
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ a ∈ Icc 1 Y, |c a * (colSum T N m M a - colFast T N A (fastOrder N A) a)|
      ≤ ∑ a ∈ Icc 1 Y, C * (fastConst * N ^ (-A)) := Finset.sum_le_sum hterm
    _ = (Y : ℝ) * (C * (fastConst * N ^ (-A))) := by simp
    _ ≤ N ^ (11 / 30 : ℝ) * (C * (fastConst * N ^ (-A))) :=
        mul_le_mul_of_nonneg_right hY hK

end ThreeTen
end DirichletDivisor
