module

public import DirichletDivisor.FrequencyLocalized.QuadXMomentReflValue
public import DirichletDivisor.FrequencyLocalized.QuadOuterWeightValue
public import DirichletDivisor.FrequencyLocalized.QuadKernelWindowOuterRefl

@[expose] public section

set_option linter.style.whitespace false

/-!
# The reflected-window outer integral (`q₂ > 0`), explicit value
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem outer_weight_value_refl (η α β c K xa xb ε εA εP : ℝ) (j n R m : ℕ) (F : ℝ → ℂ) (cf : ℕ → ℂ)
    (hF : Continuous F) (hβ : 0 < β) (hK' : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hεP : 0 ≤ εP)
    (hFP : ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖F (xb - x) - ∑ k ∈ range n, cf k * ((xb - x : ℝ) : ℂ) ^ k‖ ≤ εP) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, F (xb - x) * quadPhase (α - 1 * y) β (x : ℂ)) -
      (∑ k ∈ range n, cf k * xmomentReflVal η α β c K xa xb ε εA j k R m)‖ ≤
      (∑ k ∈ range n, ‖cf k‖ * xmomentReflErr η α β c K xa xb ε εA j k R m) + K ^ j * K * ((xb - xa) * εP) := by
  have hK : 0 ≤ K := hK'.le

  set P : ℝ → ℂ := fun x => ∑ k ∈ range n, cf k * ((xb - x : ℝ) : ℂ) ^ k with hP
  have hPc : Continuous P := by
    rw [hP]
    exact continuous_finsetSum _ (fun k _ => continuous_const.mul
      ((Complex.continuous_ofReal.comp (continuous_const.sub continuous_id)).pow k))
  have hFc : Continuous fun x : ℝ => F (xb - x) := hF.comp (continuous_const.sub continuous_id)
  have hairyc := airyPhaseTerm_continuous c 0 η 0 j
  -- the polynomial part
  have hpoly : ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
      ∫ x in xa..xb, P x * quadPhase (α - (1 : ℝ) * y) β (x : ℂ)) - (∑ k ∈ range n, cf k * xmomentReflVal η α β c K xa xb ε εA j k R m)‖ ≤ (∑ k ∈ range n, ‖cf k‖ * xmomentReflErr η α β c K xa xb ε εA j k R m) := by
    set Ik : ℕ → ℝ → ℂ := fun k y => ∫ x in xa..xb,
      ((xb - x : ℝ) : ℂ) ^ k * quadPhase (α - (1 : ℝ) * y) β (x : ℂ) with hIk
    have hIkc : ∀ k, Continuous (Ik k) := fun k =>
      continuous_window_param (fun x => ((xb - x : ℝ) : ℂ) ^ k) (by fun_prop) α β (1 : ℝ) xa xb
    have hPI : ∀ y : ℝ, (∫ x in xa..xb, P x * quadPhase (α - (1 : ℝ) * y) β (x : ℂ)) =
        ∑ k ∈ range n, cf k * Ik k y := by
      intro y
      have hqc : Continuous fun x : ℝ => quadPhase (α - (1 : ℝ) * y) β (x : ℂ) :=
        quadPhase_real_continuous _ _
      have hterm : ∀ k : ℕ, Continuous fun x : ℝ => cf k * (((xb - x : ℝ) : ℂ) ^ k *
          quadPhase (α - (1 : ℝ) * y) β (x : ℂ)) := fun k => continuous_const.mul
        (((Complex.continuous_ofReal.comp (continuous_const.sub continuous_id)).pow k).mul hqc)
      have : (fun x : ℝ => P x * quadPhase (α - (1 : ℝ) * y) β (x : ℂ)) =
          fun x => ∑ k ∈ range n, cf k * (((xb - x : ℝ) : ℂ) ^ k *
            quadPhase (α - (1 : ℝ) * y) β (x : ℂ)) := by
        funext x; rw [hP]; simp only; rw [Finset.sum_mul]
        exact Finset.sum_congr rfl (fun k _ => by ring)
      rw [this, intervalIntegral.integral_finsetSum (fun k _ => (hterm k).intervalIntegrable _ _)]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      rw [intervalIntegral.integral_const_mul]
    have hfun : (fun y : ℝ => airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, P x * quadPhase (α - (1 : ℝ) * y) β (x : ℂ)) =
        fun y => ∑ k ∈ range n, cf k * (airyPhaseTerm c 0 η 0 j y * Ik k y) := by
      funext y; rw [hPI y, Finset.mul_sum]
      exact Finset.sum_congr rfl (fun k _ => by ring)
    have hcI : ∀ k ∈ range n, IntervalIntegrable
        (fun y : ℝ => cf k * (airyPhaseTerm c 0 η 0 j y * Ik k y)) volume 0 K := fun k _ =>
      (continuous_const.mul (hairyc.mul (hIkc k))).intervalIntegrable _ _
    rw [hfun, intervalIntegral.integral_finsetSum hcI]
    simp only [intervalIntegral.integral_const_mul]
    exact wsum_err _ _ _ _ _ (fun k _ => by
      show ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
          ∫ x in xa..xb, ((xb - x : ℝ) : ℂ) ^ k * quadPhase (α - 1 * y) β (x : ℂ)) -
        xmomentReflVal η α β c K xa xb ε εA j k R m‖ ≤ _
      exact xmoment_refl_value η α β c K xa xb ε εA j k R m hβ hK' hxab hε hεA)
  -- the remainder
  have hDc : Continuous fun y : ℝ => airyPhaseTerm c 0 η 0 j y *
      ∫ x in xa..xb, (F (xb - x) - P x) * quadPhase (α - (1 : ℝ) * y) β (x : ℂ) :=
    hairyc.mul (continuous_window_param _ (hFc.sub hPc) α β (1 : ℝ) xa xb)
  have hFcI : Continuous fun y : ℝ => airyPhaseTerm c 0 η 0 j y *
      ∫ x in xa..xb, F (xb - x) * quadPhase (α - (1 : ℝ) * y) β (x : ℂ) :=
    hairyc.mul (continuous_window_param _ hFc α β (1 : ℝ) xa xb)
  have hPcI : Continuous fun y : ℝ => airyPhaseTerm c 0 η 0 j y *
      ∫ x in xa..xb, P x * quadPhase (α - (1 : ℝ) * y) β (x : ℂ) :=
    hairyc.mul (continuous_window_param _ hPc α β (1 : ℝ) xa xb)
  have hsub : (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, F (xb - x) * quadPhase (α - (1 : ℝ) * y) β (x : ℂ)) -
      (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, P x * quadPhase (α - (1 : ℝ) * y) β (x : ℂ)) =
      ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, (F (xb - x) - P x) * quadPhase (α - (1 : ℝ) * y) β (x : ℂ) := by
    rw [← intervalIntegral.integral_sub (hFcI.intervalIntegrable _ _) (hPcI.intervalIntegrable _ _)]
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    show _ = _
    rw [← mul_sub]
    congr 1
    have hqc : Continuous fun x : ℝ => quadPhase (α - (1 : ℝ) * y) β (x : ℂ) :=
      quadPhase_real_continuous _ _
    have hI1 : IntervalIntegrable (fun x : ℝ => F (xb - x) * quadPhase (α - (1 : ℝ) * y) β (x : ℂ))
        volume xa xb := (hFc.mul hqc).intervalIntegrable _ _
    have hI2 : IntervalIntegrable (fun x : ℝ => P x * quadPhase (α - (1 : ℝ) * y) β (x : ℂ))
        volume xa xb := (hPc.mul hqc).intervalIntegrable _ _
    rw [← intervalIntegral.integral_sub hI1 hI2]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    ring
  have hrem : ‖∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, (F (xb - x) - P x) * quadPhase (α - (1 : ℝ) * y) β (x : ℂ)‖ ≤
      K ^ j * K * ((xb - xa) * εP) := by
    refine (intervalIntegral.norm_integral_le_of_norm_le_const (C := K ^ j * ((xb - xa) * εP))
      (fun y hy => ?_)).trans (by rw [sub_zero, abs_of_nonneg hK]; nlinarith [le_refl K])
    rw [Set.uIoc_of_le hK] at hy
    rw [norm_mul]
    have h1 : ‖airyPhaseTerm c 0 η 0 j y‖ ≤ K ^ j :=
      airyPhaseTerm_bound_Icc c 0 η 0 K j hK y (by rw [Set.uIcc_of_le hK]; exact ⟨hy.1.le, hy.2⟩)
    have h2 : ‖∫ x in xa..xb, (F (xb - x) - P x) * quadPhase (α - (1 : ℝ) * y) β (x : ℂ)‖ ≤
        εP * |xb - xa| := by
      refine intervalIntegral.norm_integral_le_of_norm_le_const (fun x hx => ?_)
      rw [Set.uIoc_of_le hxab] at hx
      rw [norm_mul]
      rw [norm_quadPhase_real_one, mul_one]
      exact hFP x hx.1.le hx.2
    rw [abs_of_nonneg (by linarith)] at h2
    calc _ ≤ K ^ j * (εP * (xb - xa)) := mul_le_mul h1 h2 (norm_nonneg _) (by positivity)
      _ = _ := by ring
  calc _ = ‖((∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, F (xb - x) * quadPhase (α - (1 : ℝ) * y) β (x : ℂ)) -
        (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, P x * quadPhase (α - (1 : ℝ) * y) β (x : ℂ))) +
        ((∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, P x * quadPhase (α - (1 : ℝ) * y) β (x : ℂ)) - (∑ k ∈ range n, cf k * xmomentReflVal η α β c K xa xb ε εA j k R m))‖ := by congr 1; ring
    _ ≤ _ := by
      refine (norm_add_le _ _).trans ?_
      rw [hsub]
      nlinarith [hrem, hpoly]

end ThreeTen
end DirichletDivisor
