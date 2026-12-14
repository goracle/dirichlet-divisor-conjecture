import DirichletDivisor.BandFastTotal
import DirichletDivisor.BandFastColumnP

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-! # Total fast-evaluation error over columns and dyadic bands, monomial weights -/

theorem bandKP_mono (S p T T' : ℝ) (hp : -2 ≤ p) (hT : 0 ≤ T) (hTT : T ≤ T') :
    bandKP S p T ≤ bandKP S p T' := by
  unfold bandKP
  apply mul_le_mul_of_nonneg_right _ (dilKP_nonneg _ _)
  exact Real.rpow_le_rpow (by linarith) (by linarith) (by linarith)

theorem colConstP_eq (S p T : ℝ) :
    colConstP S p T = bandKP S p T *
      (3 * (1 + (1 + 768 / dilC ^ 4)) * (1 / 2)
        + (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * (1 / 2)) := by
  unfold colConstP; ring

theorem fastConstP_mono (S p T T' : ℝ) (hp : -2 ≤ p) (hT : 0 ≤ T) (hTT : T ≤ T') :
    fastConstP S p T ≤ fastConstP S p T' := by
  have hK := bandKP_mono S p T T' hp hT hTT
  have hk0 : 0 ≤ 3 * (1 + (1 + 768 / dilC ^ 4)) * (1 / 2)
        + (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * (1 / 2) := by
    have := dilC_pos; positivity
  have hc := mul_le_mul_of_nonneg_right hK hk0
  have hP : (2 * T) ^ (p + 1 + 1) ≤ (2 * T') ^ (p + 1 + 1) :=
    Real.rpow_le_rpow (by linarith) (by linarith) (by linarith)
  have hw := wCap_nonneg (p + 1)
  have hP' := mul_le_mul_of_nonneg_right hP hw
  unfold fastConstP
  rw [colConstP_eq, colConstP_eq]
  linarith

/-- **Fast column error with the chosen order, monomial weights.** -/
theorem column_fast_errorP_pick (S p T : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ T) (a : ℕ) :
    |colSumP p T N m M a - colFastP p T N A (fastOrder N A) a|
      ≤ T⁻¹ * (fastConstP S p T * N ^ (-A)) := by
  have hN0 : 0 < N := by linarith
  have hlog := Real.log_nonneg hN
  have hpi := Real.pi_pos
  have hc : 0 ≤ 8 * Real.pi * (A * Real.log N / dilC) ^ 2 := by positivity
  have hL : 0 ≤ A * Real.log N := mul_nonneg hA hlog
  have hnge : 9 * (8 * Real.pi * (A * Real.log N / dilC) ^ 2) + A * Real.log N + 1
      ≤ (fastOrder N A : ℝ) := by
    unfold fastOrder; exact Nat.le_ceil _
  obtain ⟨h1, h2⟩ := taylor_pick _ _ hc hL (fastOrder N A) hnge
  have hrp : N ^ (-A) = Real.exp (-(A * Real.log N)) := by
    rw [Real.rpow_def_of_pos hN0]; congr 1; ring
  refine column_fast_errorP_le S p T hS0 hp hpS hT m M hm1 hmT hMT N A hN hA hTl
    (fastOrder N A) h1 ?_ a
  rw [hrp]; exact h2

theorem band_fastP_ledger_large (S p T Tmax : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hTT : T ≤ Tmax) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN1 : 1 ≤ N) (hA : 0 ≤ A)
    (hN : (120 * A) ^ (60 : ℝ) ≤ N) (hTH : N ^ (1 / 15 : ℝ) ≤ T)
    (Y : ℕ) (hY : (Y : ℝ) ≤ N ^ (11 / 30 : ℝ)) (c : ℕ → ℝ) (C : ℝ) (hc : ∀ a, |c a| ≤ C) :
    |∑ a ∈ Icc 1 Y, c a * (colSumP p T N m M a - colFastP p T N A (fastOrder N A) a)|
      ≤ N ^ (11 / 30 : ℝ) * (C * (fastConstP S p Tmax * N ^ (-A))) := by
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
  have hFm := fastConstP_mono S p T Tmax hp (by linarith) hTT
  have hX : 0 ≤ fastConstP S p Tmax * N ^ (-A) :=
    mul_nonneg (fastConstP_nonneg S p Tmax (by linarith)) hNA
  have hK : 0 ≤ C * (fastConstP S p Tmax * N ^ (-A)) := mul_nonneg hC hX
  have hterm : ∀ a ∈ Icc 1 Y,
      |c a * (colSumP p T N m M a - colFastP p T N A (fastOrder N A) a)|
        ≤ C * (fastConstP S p Tmax * N ^ (-A)) := by
    intro a _
    rw [abs_mul]
    have h := column_fast_errorP_pick S p T hS0 hp hpS hT1 m M hm1 hmT hMT N A hN1 hA hTl a
    have hstep : T⁻¹ * (fastConstP S p T * N ^ (-A)) ≤ fastConstP S p Tmax * N ^ (-A) := by
      calc T⁻¹ * (fastConstP S p T * N ^ (-A))
          ≤ 1 * (fastConstP S p T * N ^ (-A)) :=
            mul_le_mul_of_nonneg_right hTinv
              (mul_nonneg (fastConstP_nonneg S p T (by linarith)) hNA)
        _ = fastConstP S p T * N ^ (-A) := one_mul _
        _ ≤ fastConstP S p Tmax * N ^ (-A) := mul_le_mul_of_nonneg_right hFm hNA
    calc |c a| * |colSumP p T N m M a - colFastP p T N A (fastOrder N A) a|
        ≤ C * (T⁻¹ * (fastConstP S p T * N ^ (-A))) :=
          mul_le_mul (hc a) h (abs_nonneg _) hC
      _ ≤ C * (fastConstP S p Tmax * N ^ (-A)) := mul_le_mul_of_nonneg_left hstep hC
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ a ∈ Icc 1 Y, |c a * (colSumP p T N m M a - colFastP p T N A (fastOrder N A) a)|
      ≤ ∑ a ∈ Icc 1 Y, C * (fastConstP S p Tmax * N ^ (-A)) := Finset.sum_le_sum hterm
    _ = (Y : ℝ) * (C * (fastConstP S p Tmax * N ^ (-A))) := by simp
    _ ≤ N ^ (11 / 30 : ℝ) * (C * (fastConstP S p Tmax * N ^ (-A))) :=
        mul_le_mul_of_nonneg_right hY hK

/-- **Total fast-evaluation error over all high bands, monomial weights `n^p`.** -/
theorem band_fastP_total (S p : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (H : ℝ) (J : ℕ) (m M : ℕ) (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ H)
    (hM : 4 * (H * 2 ^ J) ≤ (M : ℝ)) (N A : ℝ) (hN1 : 1 ≤ N) (hA : 0 ≤ A)
    (hN : (120 * A) ^ (60 : ℝ) ≤ N) (hH : N ^ (1 / 15 : ℝ) ≤ H)
    (Y : ℕ) (hY : (Y : ℝ) ≤ N ^ (11 / 30 : ℝ)) (c : ℕ → ℝ) (C : ℝ) (hc : ∀ a, |c a| ≤ C) :
    |∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        c a * (colSumP p (H * 2 ^ j) N m M a
          - colFastP p (H * 2 ^ j) N A (fastOrder N A) a)|
      ≤ (J : ℝ) * (N ^ (11 / 30 : ℝ) * (C * (fastConstP S p (H * 2 ^ J) * N ^ (-A)))) := by
  have hH1 : 1 ≤ H := by
    have : 1 ≤ N ^ (1 / 15 : ℝ) := Real.one_le_rpow hN1 (by norm_num)
    linarith
  have hH0 : 0 < H := by linarith
  have hterm : ∀ j ∈ Finset.range J,
      |∑ a ∈ Icc 1 Y,
        c a * (colSumP p (H * 2 ^ j) N m M a
          - colFastP p (H * 2 ^ j) N A (fastOrder N A) a)|
        ≤ N ^ (11 / 30 : ℝ) * (C * (fastConstP S p (H * 2 ^ J) * N ^ (-A))) := by
    intro j hj
    have hj' : j ≤ J := (Finset.mem_range.1 hj).le
    have h2j : (1 : ℝ) ≤ 2 ^ j := one_le_pow₀ (by norm_num)
    have h2J : (2 : ℝ) ^ j ≤ 2 ^ J := pow_le_pow_right₀ (by norm_num) hj'
    have hTj : H ≤ H * 2 ^ j := by nlinarith
    have hTJ : H * 2 ^ j ≤ H * 2 ^ J := mul_le_mul_of_nonneg_left h2J hH0.le
    exact band_fastP_ledger_large S p (H * 2 ^ j) (H * 2 ^ J) hS0 hp hpS hTJ m M hm1
      (hmH.trans hTj) (by linarith) N A hN1 hA hN (hH.trans hTj) Y hY c C hc
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ j ∈ Finset.range J,
        |∑ a ∈ Icc 1 Y,
          c a * (colSumP p (H * 2 ^ j) N m M a
            - colFastP p (H * 2 ^ j) N A (fastOrder N A) a)|
      ≤ ∑ j ∈ Finset.range J,
          N ^ (11 / 30 : ℝ) * (C * (fastConstP S p (H * 2 ^ J) * N ^ (-A))) :=
        Finset.sum_le_sum hterm
    _ = (J : ℝ) * (N ^ (11 / 30 : ℝ) * (C * (fastConstP S p (H * 2 ^ J) * N ^ (-A)))) := by
        simp

end ThreeTen
end DirichletDivisor
