module

public import DirichletDivisor.FrequencyLocalized.FsDecayNeg

@[expose] public section

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor

/-! # The band kernel `κ(ξ) = ∫ φ(v) v⁻² cos(2π ξ v) dv`

`φ(v) = η((v − 4/3)·(3/2))` is the Gevrey bump supported on `[2/3, 2]`.  Substituting
`v = 4/3 + (2/3)τ` turns `v⁻²` into `(9/16)(1 + τ/2)⁻²`, i.e. the weight of `Fs (-2) (1/2)`;
so `κ(ξ) = (3/8) · Re( e(4ξ/3) · Fs(-2, 1/2, 2ξ/3) )` and `FsDecayNeg` gives the decay. -/

/-- The band kernel for the bump supported on `[2/3, 2]`. -/
noncomputable def bandKernel (ξ : ℝ) : ℝ :=
  ∫ v in (2 / 3 : ℝ)..2, eta ((v - 4 / 3) * (3 / 2)) * v ^ (-2 : ℝ) *
    Real.cos (2 * Real.pi * ξ * v)

theorem bandKernel_eq (ξ : ℝ) :
    bandKernel ξ =
      (3 / 8) * (Complex.exp (((2 * Real.pi * ξ * (4 / 3) : ℝ) : ℂ) * Complex.I)
        * Fs (-2) (1 / 2) (2 * ξ / 3)).re := by
  set F : ℝ → ℝ := fun v => eta ((v - 4 / 3) * (3 / 2)) * v ^ (-2 : ℝ) *
    Real.cos (2 * Real.pi * ξ * v) with hF
  have hcomp := intervalIntegral.integral_comp_mul_add (f := F) (a := (-1 : ℝ)) (b := 1)
    (c := (2 / 3 : ℝ)) (by norm_num) (4 / 3 : ℝ)
  rw [show (2 / 3 : ℝ) * (-1) + 4 / 3 = 2 / 3 by norm_num,
    show (2 / 3 : ℝ) * 1 + 4 / 3 = 2 by norm_num, smul_eq_mul] at hcomp
  have hA : bandKernel ξ = (2 / 3) * ∫ τ in (-1 : ℝ)..1, F (2 / 3 * τ + 4 / 3) := by
    have hdef : bandKernel ξ = ∫ v in (2 / 3 : ℝ)..2, F v := rfl
    rw [hdef, hcomp]
    field_simp
  -- pointwise rewriting of the integrand
  have hB : ∫ τ in (-1 : ℝ)..1, F (2 / 3 * τ + 4 / 3)
      = ∫ τ in (-1 : ℝ)..1, (9 / 16) * (eta τ * (1 + (1 / 2 : ℝ) * τ) ^ (-2 : ℝ) *
          Real.cos (2 * Real.pi * ξ * (2 / 3 * τ + 4 / 3))) := by
    apply intervalIntegral.integral_congr
    intro τ hτ
    rw [Set.uIcc_of_le (by norm_num)] at hτ
    have hpos : 0 ≤ 1 + (1 / 2 : ℝ) * τ := by linarith [hτ.1]
    have hv : 2 / 3 * τ + 4 / 3 = 4 / 3 * (1 + (1 / 2 : ℝ) * τ) := by ring
    have harg : (2 / 3 * τ + 4 / 3 - 4 / 3) * (3 / 2) = τ := by ring
    have hpow : (4 / 3 * (1 + (1 / 2 : ℝ) * τ)) ^ (-2 : ℝ)
        = (9 / 16) * (1 + (1 / 2 : ℝ) * τ) ^ (-2 : ℝ) := by
      rw [Real.mul_rpow (by norm_num) hpos, Real.rpow_neg (by norm_num),
        show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
      norm_num
    simp only [hF]
    rw [harg, hv, hpow]
    ring_nf
  -- the complex side
  have hc1 : ContinuousOn (fun τ : ℝ => eta τ * (1 + (1 / 2 : ℝ) * τ) ^ (-2 : ℝ))
      (Set.Icc (-1 : ℝ) 1) := by
    refine eta_continuous.continuousOn.mul (ContinuousOn.rpow_const (by fun_prop) ?_)
    intro τ hτ
    exact Or.inl (by linarith [hτ.1] : (0 : ℝ) < 1 + (1 / 2 : ℝ) * τ).ne'
  have hint : IntervalIntegrable (fun τ : ℝ =>
      Complex.exp (((2 * Real.pi * ξ * (4 / 3) : ℝ) : ℂ) * Complex.I) *
        (((eta τ * (1 + (1 / 2 : ℝ) * τ) ^ (-2 : ℝ) : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * (2 * ξ / 3) * τ : ℝ) : ℂ) * Complex.I)))
      volume (-1) 1 := by
    apply ContinuousOn.intervalIntegrable_of_Icc (by norm_num)
    apply continuousOn_const.mul
    apply (Complex.continuous_ofReal.comp_continuousOn hc1).mul
    exact (by fun_prop : Continuous fun τ : ℝ =>
      Complex.exp (((2 * Real.pi * (2 * ξ / 3) * τ : ℝ) : ℂ) * Complex.I)).continuousOn
  have hC : (Complex.exp (((2 * Real.pi * ξ * (4 / 3) : ℝ) : ℂ) * Complex.I)
        * Fs (-2) (1 / 2) (2 * ξ / 3)).re
      = ∫ τ in (-1 : ℝ)..1, eta τ * (1 + (1 / 2 : ℝ) * τ) ^ (-2 : ℝ) *
          Real.cos (2 * Real.pi * ξ * (2 / 3 * τ + 4 / 3)) := by
    unfold Fs
    rw [← intervalIntegral.integral_const_mul]
    have hcomm := Complex.reCLM.intervalIntegral_comp_comm hint
    simp only [Complex.reCLM_apply] at hcomm
    rw [← hcomm]
    apply intervalIntegral.integral_congr
    intro τ _
    simp only
    have hmul : Complex.exp (((2 * Real.pi * ξ * (4 / 3) : ℝ) : ℂ) * Complex.I) *
        (((eta τ * (1 + (1 / 2 : ℝ) * τ) ^ (-2 : ℝ) : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * (2 * ξ / 3) * τ : ℝ) : ℂ) * Complex.I))
        = ((eta τ * (1 + (1 / 2 : ℝ) * τ) ^ (-2 : ℝ) : ℝ) : ℂ) *
          Complex.exp ((((2 * Real.pi * ξ * (4 / 3) + 2 * Real.pi * (2 * ξ / 3) * τ : ℝ)) : ℂ)
            * Complex.I) := by
      rw [Complex.ofReal_add, add_mul, Complex.exp_add]
      ring
    rw [hmul, Complex.re_ofReal_mul, Complex.exp_ofReal_mul_I_re]
    congr 2
    ring
  rw [hA, hB, hC, intervalIntegral.integral_const_mul]
  ring

theorem bandKernel_abs_le (ξ : ℝ) :
    |bandKernel ξ| ≤ (3 / 8) * (2 ^ 20 * Real.exp (-(2 * Real.sqrt |2 * ξ / 3|))) := by
  rw [bandKernel_eq, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3 / 8)]
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  calc |(Complex.exp (((2 * Real.pi * ξ * (4 / 3) : ℝ) : ℂ) * Complex.I)
          * Fs (-2) (1 / 2) (2 * ξ / 3)).re|
      ≤ ‖Complex.exp (((2 * Real.pi * ξ * (4 / 3) : ℝ) : ℂ) * Complex.I)
          * Fs (-2) (1 / 2) (2 * ξ / 3)‖ := Complex.abs_re_le_norm _
    _ = ‖Fs (-2) (1 / 2) (2 * ξ / 3)‖ := by
        rw [norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul]
    _ ≤ 2 ^ 20 * Real.exp (-(2 * Real.sqrt |2 * ξ / 3|)) :=
        Fs_norm_le_exp2 (-2) (1 / 2) (2 * ξ / 3) (by norm_num) (by norm_num) (by norm_num)
          (by norm_num)

end DirichletDivisor
