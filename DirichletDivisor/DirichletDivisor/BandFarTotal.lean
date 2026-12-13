import DirichletDivisor.BandWindow

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem exp_neg_mul_log_eq (N A : ℝ) (hN : 0 < N) :
    Real.exp (-(A * Real.log N)) = N ^ (-A) := by
  rw [Real.rpow_def_of_pos hN]
  congr 1
  ring

/-- **All far columns of one band together are negligible.**  Columns `a ∈ [1,Y]` outside
`nearCols` contribute, with coefficients `|c a| ≤ C`, at most `Y · C · T⁻¹ · K' · N^{-A}`
(`K' = 3 dilK (1 + (1 + 768/dilC⁴)) / 2`). -/
theorem far_columns_total_le (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hb : A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2))
    (Y : ℕ) (c : ℕ → ℝ) (C : ℝ) (hc : ∀ a, |c a| ≤ C) :
    ∑ a ∈ Icc 1 Y \ nearCols N Y (nearThreshold T N A),
        |c a * ∑ n ∈ Finset.Ioc m M,
          partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))|
      ≤ (Y : ℝ) * (C * (T⁻¹ * (3 * dilK * (1 + (1 + 768 / dilC ^ 4)) / 2 * N ^ (-A)))) := by
  have hN0 : 0 < N := by linarith
  have hK : 0 ≤ 3 * dilK * (1 + (1 + 768 / dilC ^ 4)) / 2 := by
    have := dilK_nonneg; have := dilC_pos; positivity
  have hC : 0 ≤ C := le_trans (abs_nonneg _) (hc 0)
  have hTi : 0 ≤ T⁻¹ := inv_nonneg.2 (by linarith)
  have hterm : ∀ a ∈ Icc 1 Y \ nearCols N Y (nearThreshold T N A),
      |c a * ∑ n ∈ Finset.Ioc m M,
          partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))|
        ≤ C * (T⁻¹ * (3 * dilK * (1 + (1 + 768 / dilC ^ 4)) / 2 * N ^ (-A))) := by
    intro a ha
    rw [mem_sdiff] at ha
    obtain ⟨haI, hna⟩ := ha
    have hfar : nearThreshold T N A ≤ |N / (a : ℝ) - (round (N / (a : ℝ)) : ℝ)| := by
      by_contra hcon
      push Not at hcon
      exact hna (by unfold nearCols; rw [mem_filter]; exact ⟨haI, hcon⟩)
    have h := band_far_of_not_near T hT m M hm1 hmT hMT (N / (a : ℝ)) N A hN hA hb hfar
    rw [exp_neg_mul_log_eq N A hN0] at h
    rw [abs_mul]
    have h2 : |∑ n ∈ Finset.Ioc m M,
          partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))|
        ≤ T⁻¹ * (3 * dilK * (1 + (1 + 768 / dilC ^ 4)) / 2 * N ^ (-A)) := by
      refine h.trans (le_of_eq ?_)
      ring
    exact mul_le_mul (hc a) h2 (abs_nonneg _) hC
  have hcard : ((Icc 1 Y \ nearCols N Y (nearThreshold T N A)).card : ℝ) ≤ Y := by
    have : (Icc 1 Y \ nearCols N Y (nearThreshold T N A)).card ≤ (Icc 1 Y).card :=
      Finset.card_le_card Finset.sdiff_subset
    rw [Nat.card_Icc] at this
    have : (Icc 1 Y \ nearCols N Y (nearThreshold T N A)).card ≤ Y := by omega
    exact_mod_cast this
  have hpos : 0 ≤ C * (T⁻¹ * (3 * dilK * (1 + (1 + 768 / dilC ^ 4)) / 2 * N ^ (-A))) := by
    have : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN0.le _
    positivity
  calc _ ≤ ∑ a ∈ Icc 1 Y \ nearCols N Y (nearThreshold T N A),
        C * (T⁻¹ * (3 * dilK * (1 + (1 + 768 / dilC ^ 4)) / 2 * N ^ (-A))) :=
        Finset.sum_le_sum hterm
    _ = ((Icc 1 Y \ nearCols N Y (nearThreshold T N A)).card : ℝ) *
        (C * (T⁻¹ * (3 * dilK * (1 + (1 + 768 / dilC ^ 4)) / 2 * N ^ (-A)))) := by
        rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ _ := mul_le_mul_of_nonneg_right hcard hpos

end ThreeTen
end DirichletDivisor
