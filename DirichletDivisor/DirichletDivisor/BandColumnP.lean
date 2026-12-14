import DirichletDivisor.BandPartAvgP
import DirichletDivisor.BandCentral

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-! # Column ledger for monomial band weights

Everything in `BandColumn`/`BandWindow`/`BandTruncChoice`/`BandColumnLedger`, for the weight
`thetaBand(n/T) n^p` (`-2 ≤ p`), with `K = bandKP S p T` in place of `dilK`. -/

theorem bandBoundP_le (S p T x N A : ℝ) (hN : 0 < N) (hT : 0 ≤ T)
    (ha : A * Real.log N ≤ dilC * Real.sqrt (T * x))
    (hb : A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2)) :
    bandBoundP S p T x ≤
      3 * bandKP S p T * (1 + (1 + 768 / dilC ^ 4)) * Real.exp (-(A * Real.log N)) := by
  have hK1 : 0 ≤ 1 + 768 / dilC ^ 4 := by have := dilC_pos; positivity
  have hK := bandKP_nonneg S p T hT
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
  unfold bandBoundP
  have t1 : bandKP S p T * Real.exp (-(dilC * Real.sqrt (T * x))) ≤ bandKP S p T * E :=
    mul_le_mul_of_nonneg_left e1 hK
  have t2 : bandKP S p T * (Real.exp (-((dilC / 2) * Real.sqrt T)) * (1 + 768 / dilC ^ 4))
      ≤ bandKP S p T * (E * (1 + 768 / dilC ^ 4)) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right e2 hK1) hK
  have t3 : 2 * bandKP S p T * (Real.exp (-(dilC * Real.sqrt (T * x)))
        + Real.exp (-((dilC / 2) * Real.sqrt (T / 2))) * (1 + 768 / dilC ^ 4))
      ≤ 2 * bandKP S p T * (E + E * (1 + 768 / dilC ^ 4)) :=
    mul_le_mul_of_nonneg_left (add_le_add e1 (mul_le_mul_of_nonneg_right e3 hK1))
      (by positivity)
  have hrewrite : bandKP S p T * E + bandKP S p T * (E * (1 + 768 / dilC ^ 4))
      + 2 * bandKP S p T * (E + E * (1 + 768 / dilC ^ 4))
      = 3 * bandKP S p T * (1 + (1 + 768 / dilC ^ 4)) * E := by ring
  linarith

theorem partWeightP_cos_sum_le_any (S p T : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (y : ℝ) :
    |∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * y)|
      ≤ T⁻¹ * (bandBoundP S p T |y - (round y : ℝ)| * (1 / 2)) := by
  have hr := abs_sub_round y
  have hcos : ∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) *
        Real.cos (2 * Real.pi * (n : ℝ) * y)
      = ∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) *
        Real.cos (2 * Real.pi * (n : ℝ) * |y - (round y : ℝ)|) := by
    apply Finset.sum_congr rfl
    intro n _
    rw [cos_reduce_round n y]
  rw [hcos]
  exact partWeightP_cos_sum_le S p T hS0 hp hpS hT m M hm1 hmT hMT _ (abs_nonneg _) hr

theorem band_farP_of_not_near (S p T : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (y N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hb : A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2))
    (hfar : nearThreshold T N A ≤ |y - (round y : ℝ)|) :
    |∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * y)|
      ≤ T⁻¹ * (3 * bandKP S p T * (1 + (1 + 768 / dilC ^ 4))
          * Real.exp (-(A * Real.log N)) * (1 / 2)) := by
  have hTpos : 0 < T := by linarith
  have hdc := dilC_pos
  have hlog : 0 ≤ Real.log N := Real.log_nonneg hN
  have hN0 : 0 < N := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hTpos.le
  have h1 : (A * Real.log N / dilC) ^ 2 ≤ T * |y - (round y : ℝ)| := by
    unfold nearThreshold at hfar
    rw [div_le_iff₀ hTpos] at hfar
    linarith
  have h2 : A * Real.log N / dilC ≤ Real.sqrt (T * |y - (round y : ℝ)|) :=
    Real.le_sqrt_of_sq_le h1
  have h3 : A * Real.log N ≤ dilC * Real.sqrt (T * |y - (round y : ℝ)|) := by
    have := mul_le_mul_of_nonneg_left h2 hdc.le
    rwa [mul_div_cancel₀ _ hdc.ne'] at this
  have hA1 := partWeightP_cos_sum_le_any S p T hS0 hp hpS hT m M hm1 hmT hMT y
  have hA2 := bandBoundP_le S p T |y - (round y : ℝ)| N A hN0 hTpos.le h3 hb
  refine hA1.trans (mul_le_mul_of_nonneg_left ?_ hTinv)
  exact mul_le_mul_of_nonneg_right hA2 (by norm_num)

/-! ## Truncated near evaluation, and the column ledger -/

theorem partWeightP_near_eval_small (S p T : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2)
    (N B : ℝ) (hN : 1 ≤ N) (hB : 0 ≤ B) :
    |∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * ∫ d in (1 / 2 : ℝ)..1, nearP (p + 1) T x (truncLen T N B dilC) d|
      ≤ T⁻¹ * (bandKP S p T * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-B) * (1 / 2)) := by
  have hT0 : 0 < T := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  have h1 := partWeightP_near_eval S p T hS0 hp hpS hT m M hm1 hmT hMT x hx0 hx1
    (truncLen T N B dilC)
  have hK0 := bandKP_nonneg S p T hT0.le
  have h2 := tailBd_le (bandKP S p T) dilC T x (truncLen T N B dilC) hK0 dilC_pos hT0.le hx0
  have h3 := truncLen_exp_le T N B dilC hT0 hN hB dilC_pos
  have hK : 0 ≤ bandKP S p T * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) := by
    have := dilC_pos; positivity
  have h4 : tailBd (bandKP S p T) dilC T x (truncLen T N B dilC)
      ≤ bandKP S p T * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-B) :=
    h2.trans (mul_le_mul_of_nonneg_left h3 hK)
  refine h1.trans (mul_le_mul_of_nonneg_left ?_ hTinv)
  exact mul_le_mul_of_nonneg_right h4 (by norm_num)

noncomputable def colSumP (p T N : ℝ) (m M a : ℕ) : ℝ :=
  ∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))

open Classical in
/-- Explicit evaluation of column `a` for the weight `n^p`: finite position-space average if near,
`0` if far. -/
noncomputable def colEvalP (p T N A : ℝ) (a : ℕ) : ℝ :=
  if colDist N a < nearThreshold T N A then
    T⁻¹ * ∫ d in (1 / 2 : ℝ)..1, nearP (p + 1) T (colDist N a) (truncLen T N A dilC) d
  else 0

theorem colSumP_eq_dist (p T N : ℝ) (m M a : ℕ) :
    colSumP p T N m M a
      = ∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) *
          Real.cos (2 * Real.pi * (n : ℝ) * colDist N a) := by
  unfold colSumP colDist
  apply Finset.sum_congr rfl
  intro n _
  rw [cos_reduce_round n (N / (a : ℝ))]

noncomputable def colConstP (S p T : ℝ) : ℝ :=
  3 * bandKP S p T * (1 + (1 + 768 / dilC ^ 4)) * (1 / 2)
    + bandKP S p T * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * (1 / 2)

theorem colConstP_nonneg (S p T : ℝ) (hT : 0 ≤ T) : 0 ≤ colConstP S p T := by
  have := bandKP_nonneg S p T hT; have := dilC_pos
  unfold colConstP
  positivity

theorem column_errorP_le (S p T : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hb : A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2)) (a : ℕ) :
    |colSumP p T N m M a - colEvalP p T N A a| ≤ T⁻¹ * (colConstP S p T * N ^ (-A)) := by
  classical
  have hT0 : 0 < T := by linarith
  have hN0 : 0 < N := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN0.le _
  have hz := abs_sub_round (N / (a : ℝ))
  have hz0 : 0 ≤ colDist N a := abs_nonneg _
  have hz1 : colDist N a ≤ 1 / 2 := hz
  have hK0 := bandKP_nonneg S p T hT0.le
  by_cases hnear : colDist N a < nearThreshold T N A
  · have hev : colEvalP p T N A a =
        T⁻¹ * ∫ d in (1 / 2 : ℝ)..1,
          nearP (p + 1) T (colDist N a) (truncLen T N A dilC) d := by
      unfold colEvalP
      rw [if_pos hnear]
    rw [hev, colSumP_eq_dist]
    have h := partWeightP_near_eval_small S p T hS0 hp hpS hT m M hm1 hmT hMT (colDist N a)
      hz0 hz1 N A hN hA
    refine h.trans (mul_le_mul_of_nonneg_left ?_ hTinv)
    have hk : 0 ≤ 3 * bandKP S p T * (1 + (1 + 768 / dilC ^ 4)) * (1 / 2) := by
      have := dilC_pos; positivity
    unfold colConstP
    nlinarith [mul_nonneg hk hNA]
  · have hev : colEvalP p T N A a = 0 := by
      unfold colEvalP
      rw [if_neg hnear]
    rw [hev, sub_zero]
    have hfar : nearThreshold T N A ≤ |N / (a : ℝ) - (round (N / (a : ℝ)) : ℝ)| := by
      unfold colDist at hnear
      exact not_lt.mp hnear
    have h := band_farP_of_not_near S p T hS0 hp hpS hT m M hm1 hmT hMT (N / (a : ℝ)) N A hN hA
      hb hfar
    rw [exp_neg_mul_log_eq N A hN0] at h
    unfold colSumP
    refine h.trans (mul_le_mul_of_nonneg_left ?_ hTinv)
    have hk2 : 0 ≤ bandKP S p T * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * (1 / 2) := by
      have := dilC_pos; positivity
    unfold colConstP
    nlinarith [mul_nonneg hk2 hNA]

theorem band_ledgerP_le (S p T : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hb : A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2))
    (Y : ℕ) (c : ℕ → ℝ) (C : ℝ) (hc : ∀ a, |c a| ≤ C) :
    |∑ a ∈ Icc 1 Y, c a * (colSumP p T N m M a - colEvalP p T N A a)|
      ≤ (Y : ℝ) * (C * (T⁻¹ * (colConstP S p T * N ^ (-A)))) := by
  have hN0 : 0 < N := by linarith
  have hT0 : 0 < T := by linarith
  have hC : 0 ≤ C := le_trans (abs_nonneg _) (hc 0)
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN0.le _
  have hpos : 0 ≤ C * (T⁻¹ * (colConstP S p T * N ^ (-A))) :=
    mul_nonneg hC (mul_nonneg hTinv (mul_nonneg (colConstP_nonneg S p T hT0.le) hNA))
  have hterm : ∀ a ∈ Icc 1 Y, |c a * (colSumP p T N m M a - colEvalP p T N A a)|
      ≤ C * (T⁻¹ * (colConstP S p T * N ^ (-A))) := by
    intro a _
    rw [abs_mul]
    exact mul_le_mul (hc a)
      (column_errorP_le S p T hS0 hp hpS hT m M hm1 hmT hMT N A hN hA hb a)
      (abs_nonneg _) hC
  calc |∑ a ∈ Icc 1 Y, c a * (colSumP p T N m M a - colEvalP p T N A a)|
      ≤ ∑ a ∈ Icc 1 Y, |c a * (colSumP p T N m M a - colEvalP p T N A a)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ a ∈ Icc 1 Y, C * (T⁻¹ * (colConstP S p T * N ^ (-A))) := Finset.sum_le_sum hterm
    _ = (Y : ℝ) * (C * (T⁻¹ * (colConstP S p T * N ^ (-A)))) := by
        rw [Finset.sum_const, Nat.card_Icc, nsmul_eq_mul]
        simp

end ThreeTen
end DirichletDivisor
