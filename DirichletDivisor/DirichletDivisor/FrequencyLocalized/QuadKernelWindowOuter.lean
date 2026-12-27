module

public import DirichletDivisor.FrequencyLocalized.QuadXMomentShift

@[expose] public section

set_option linter.style.whitespace false

/-!
# A uniformly polynomial-approximable weight against the window, at any accuracy (WP2/WP4 assembly)

If `F` is continuous and within `ε` of a degree-`< n` polynomial in `x - xa` on `[xa, xb]`, then
`∫₀^K airyPhaseTerm c 0 η 0 j y · ∫_{xa}^{xb} F(x - xa) quadPhase(α - θy, β, x) dx dy` is within
`δ + K^{j+1} (xb - xa) ε` of an evaluator value, for every `δ > 0`.
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem continuous_window_param (G : ℝ → ℂ) (hG : Continuous G) (α β θ xa xb : ℝ) :
    Continuous fun y : ℝ => ∫ x in xa..xb, G x * quadPhase (α - θ * y) β (x : ℂ) := by
  have hq : Continuous fun p : ℝ × ℝ => quadPhase (α - θ * p.1) β (p.2 : ℂ) := by
    unfold quadPhase; fun_prop
  exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (μ := volume)
    (f := fun y x => G x * quadPhase (α - θ * y) β (x : ℂ))
    ((hG.comp continuous_snd).mul hq) xa xb

theorem norm_quadPhase_real_one (a β x : ℝ) : ‖quadPhase a β (x : ℂ)‖ = 1 := by
  unfold quadPhase
  rw [Complex.norm_exp]
  simp only [Complex.mul_re, Complex.sub_re, Complex.mul_im, Complex.sub_im, Complex.ofReal_re,
    Complex.ofReal_im, Complex.I_re, Complex.I_im, ← Complex.ofReal_pow, ← Complex.ofReal_mul]
  simp

theorem outer_weight_approx (η α β θ c K xa xb δ ε : ℝ) (j n : ℕ) (F : ℝ → ℂ) (cf : ℕ → ℂ)
    (hF : Continuous F) (hβ : 0 < β) (hK : 0 ≤ K) (hxab : xa ≤ xb) (hθ : θ < 0) (hδ : 0 < δ)
    (hε : 0 ≤ ε)
    (hFP : ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖F (x - xa) - ∑ k ∈ range n, cf k * ((x - xa : ℝ) : ℂ) ^ k‖ ≤ ε) :
    ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, F (x - xa) * quadPhase (α - θ * y) β (x : ℂ)) - v‖ ≤
      δ + K ^ j * K * ((xb - xa) * ε) := by
  set P : ℝ → ℂ := fun x => ∑ k ∈ range n, cf k * ((x - xa : ℝ) : ℂ) ^ k with hP
  have hPc : Continuous P := by
    rw [hP]
    exact continuous_finsetSum _ (fun k _ => continuous_const.mul
      ((Complex.continuous_ofReal.comp (continuous_id.sub continuous_const)).pow k))
  have hFc : Continuous fun x : ℝ => F (x - xa) := hF.comp (continuous_id.sub continuous_const)
  have hairyc := airyPhaseTerm_continuous c 0 η 0 j
  -- the polynomial part
  have hpoly : ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
      ∫ x in xa..xb, P x * quadPhase (α - θ * y) β (x : ℂ)) - v‖ ≤ δ := by
    set Ik : ℕ → ℝ → ℂ := fun k y => ∫ x in xa..xb,
      ((x - xa : ℝ) : ℂ) ^ k * quadPhase (α - θ * y) β (x : ℂ) with hIk
    have hIkc : ∀ k, Continuous (Ik k) := fun k =>
      continuous_window_param (fun x => ((x - xa : ℝ) : ℂ) ^ k) (by fun_prop) α β θ xa xb
    have hPI : ∀ y : ℝ, (∫ x in xa..xb, P x * quadPhase (α - θ * y) β (x : ℂ)) =
        ∑ k ∈ range n, cf k * Ik k y := by
      intro y
      have hqc : Continuous fun x : ℝ => quadPhase (α - θ * y) β (x : ℂ) :=
        quadPhase_real_continuous _ _
      have hterm : ∀ k : ℕ, Continuous fun x : ℝ => cf k * (((x - xa : ℝ) : ℂ) ^ k *
          quadPhase (α - θ * y) β (x : ℂ)) := fun k => continuous_const.mul
        (((Complex.continuous_ofReal.comp (continuous_id.sub continuous_const)).pow k).mul hqc)
      have : (fun x : ℝ => P x * quadPhase (α - θ * y) β (x : ℂ)) =
          fun x => ∑ k ∈ range n, cf k * (((x - xa : ℝ) : ℂ) ^ k *
            quadPhase (α - θ * y) β (x : ℂ)) := by
        funext x; rw [hP]; simp only; rw [Finset.sum_mul]
        exact Finset.sum_congr rfl (fun k _ => by ring)
      rw [this, intervalIntegral.integral_finsetSum (fun k _ => (hterm k).intervalIntegrable _ _)]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      rw [intervalIntegral.integral_const_mul]
    have hfun : (fun y : ℝ => airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, P x * quadPhase (α - θ * y) β (x : ℂ)) =
        fun y => ∑ k ∈ range n, cf k * (airyPhaseTerm c 0 η 0 j y * Ik k y) := by
      funext y; rw [hPI y, Finset.mul_sum]
      exact Finset.sum_congr rfl (fun k _ => by ring)
    have hcI : ∀ k ∈ range n, IntervalIntegrable
        (fun y : ℝ => cf k * (airyPhaseTerm c 0 η 0 j y * Ik k y)) volume 0 K := fun k _ =>
      (continuous_const.mul (hairyc.mul (hIkc k))).intervalIntegrable _ _
    rw [hfun, intervalIntegral.integral_finsetSum hcI]
    simp only [intervalIntegral.integral_const_mul]
    exact poly_family_approx n cf (fun k => ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y * Ik k y)
      (fun ε' hε' k => xmoment_outer_shifted η α β θ c K xa xb ε' j k hβ hK hxab hθ hε') δ hδ
  obtain ⟨vP, hvP⟩ := hpoly
  refine ⟨vP, ?_⟩
  -- the remainder
  have hDc : Continuous fun y : ℝ => airyPhaseTerm c 0 η 0 j y *
      ∫ x in xa..xb, (F (x - xa) - P x) * quadPhase (α - θ * y) β (x : ℂ) :=
    hairyc.mul (continuous_window_param _ (hFc.sub hPc) α β θ xa xb)
  have hFcI : Continuous fun y : ℝ => airyPhaseTerm c 0 η 0 j y *
      ∫ x in xa..xb, F (x - xa) * quadPhase (α - θ * y) β (x : ℂ) :=
    hairyc.mul (continuous_window_param _ hFc α β θ xa xb)
  have hPcI : Continuous fun y : ℝ => airyPhaseTerm c 0 η 0 j y *
      ∫ x in xa..xb, P x * quadPhase (α - θ * y) β (x : ℂ) :=
    hairyc.mul (continuous_window_param _ hPc α β θ xa xb)
  have hsub : (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, F (x - xa) * quadPhase (α - θ * y) β (x : ℂ)) -
      (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, P x * quadPhase (α - θ * y) β (x : ℂ)) =
      ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, (F (x - xa) - P x) * quadPhase (α - θ * y) β (x : ℂ) := by
    rw [← intervalIntegral.integral_sub (hFcI.intervalIntegrable _ _) (hPcI.intervalIntegrable _ _)]
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    show _ = _
    rw [← mul_sub]
    congr 1
    have hqc : Continuous fun x : ℝ => quadPhase (α - θ * y) β (x : ℂ) :=
      quadPhase_real_continuous _ _
    have hI1 : IntervalIntegrable (fun x : ℝ => F (x - xa) * quadPhase (α - θ * y) β (x : ℂ))
        volume xa xb := (hFc.mul hqc).intervalIntegrable _ _
    have hI2 : IntervalIntegrable (fun x : ℝ => P x * quadPhase (α - θ * y) β (x : ℂ))
        volume xa xb := (hPc.mul hqc).intervalIntegrable _ _
    rw [← intervalIntegral.integral_sub hI1 hI2]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    ring
  have hrem : ‖∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, (F (x - xa) - P x) * quadPhase (α - θ * y) β (x : ℂ)‖ ≤
      K ^ j * K * ((xb - xa) * ε) := by
    refine (intervalIntegral.norm_integral_le_of_norm_le_const (C := K ^ j * ((xb - xa) * ε))
      (fun y hy => ?_)).trans (by rw [sub_zero, abs_of_nonneg hK]; nlinarith [le_refl K])
    rw [Set.uIoc_of_le hK] at hy
    rw [norm_mul]
    have h1 : ‖airyPhaseTerm c 0 η 0 j y‖ ≤ K ^ j :=
      airyPhaseTerm_bound_Icc c 0 η 0 K j hK y (by rw [Set.uIcc_of_le hK]; exact ⟨hy.1.le, hy.2⟩)
    have h2 : ‖∫ x in xa..xb, (F (x - xa) - P x) * quadPhase (α - θ * y) β (x : ℂ)‖ ≤
        ε * |xb - xa| := by
      refine intervalIntegral.norm_integral_le_of_norm_le_const (fun x hx => ?_)
      rw [Set.uIoc_of_le hxab] at hx
      rw [norm_mul]
      rw [norm_quadPhase_real_one, mul_one]
      exact hFP x hx.1.le hx.2
    rw [abs_of_nonneg (by linarith)] at h2
    calc _ ≤ K ^ j * (ε * (xb - xa)) := mul_le_mul h1 h2 (norm_nonneg _) (by positivity)
      _ = _ := by ring
  calc _ = ‖((∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, F (x - xa) * quadPhase (α - θ * y) β (x : ℂ)) -
        (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, P x * quadPhase (α - θ * y) β (x : ℂ))) +
        ((∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, P x * quadPhase (α - θ * y) β (x : ℂ)) - vP)‖ := by congr 1; ring
    _ ≤ _ := by
      refine (norm_add_le _ _).trans ?_
      rw [hsub]
      nlinarith [hrem, hvP]

end ThreeTen
end DirichletDivisor
