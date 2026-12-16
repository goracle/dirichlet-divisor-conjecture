module
public import DirichletDivisor.FsDecayNeg
public import DirichletDivisor.BandKernel

@[expose] public section

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor

/-! # The dilated-bump kernel `Gk(ζ) = ∫_1^2 ρ(u) u⁻¹ cos(2π ζ u) du`

`ρ(u) = 2 η(2u − 3)` is the unit-mass bump on `[1, 2]`, and `ψ(v) = ∫_{v/2}^{v} ρ`.  Writing
`ψ(v) v⁻² = ∫_{1/2}^{1} v⁻¹ ρ(vs) ds` makes the partition band an average of dilated bumps, each of
whose cosine transforms is `Gk(ξ/s)`.  Substituting `u = 3/2 + τ/2` turns `u⁻¹` into the weight of
`Fs (-1) (1/3)`, so `FsDecayNeg` gives the decay. -/

/-- The unit-mass bump on `[1, 2]`. -/
noncomputable def rhoBump (u : ℝ) : ℝ := 2 * eta (2 * u - 3)

/-- The dilated-bump kernel. -/
noncomputable def dilKernel (ζ : ℝ) : ℝ :=
  ∫ u in (1 : ℝ)..2, rhoBump u * u ^ (-1 : ℝ) * Real.cos (2 * Real.pi * ζ * u)

theorem dilKernel_eq (ζ : ℝ) :
    dilKernel ζ =
      (2 / 3) * (Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I)
        * Fs (-1) (1 / 3) (ζ / 2)).re := by
  set F : ℝ → ℝ := fun u => rhoBump u * u ^ (-1 : ℝ) * Real.cos (2 * Real.pi * ζ * u) with hF
  have hcomp := intervalIntegral.integral_comp_mul_add (f := F) (a := (-1 : ℝ)) (b := 1)
    (c := (1 / 2 : ℝ)) (by norm_num) (3 / 2 : ℝ)
  rw [show (1 / 2 : ℝ) * (-1) + 3 / 2 = 1 by norm_num,
    show (1 / 2 : ℝ) * 1 + 3 / 2 = 2 by norm_num, smul_eq_mul,
    show ((1 / 2 : ℝ))⁻¹ = 2 by norm_num] at hcomp
  have hA : dilKernel ζ = (1 / 2) * ∫ τ in (-1 : ℝ)..1, F (1 / 2 * τ + 3 / 2) := by
    have hdef : dilKernel ζ = ∫ u in (1 : ℝ)..2, F u := rfl
    rw [hdef]
    linarith [hcomp]
  have hB : ∫ τ in (-1 : ℝ)..1, F (1 / 2 * τ + 3 / 2)
      = ∫ τ in (-1 : ℝ)..1, (4 / 3) * (eta τ * (1 + (1 / 3 : ℝ) * τ) ^ (-1 : ℝ) *
          Real.cos (2 * Real.pi * ζ * (1 / 2 * τ + 3 / 2))) := by
    apply intervalIntegral.integral_congr
    intro τ hτ
    rw [Set.uIcc_of_le (by norm_num)] at hτ
    have hpos : 0 ≤ 1 + (1 / 3 : ℝ) * τ := by linarith [hτ.1]
    have hv : 1 / 2 * τ + 3 / 2 = 3 / 2 * (1 + (1 / 3 : ℝ) * τ) := by ring
    have harg : 2 * (1 / 2 * τ + 3 / 2) - 3 = τ := by ring
    have hpow : (3 / 2 * (1 + (1 / 3 : ℝ) * τ)) ^ (-1 : ℝ)
        = (2 / 3) * (1 + (1 / 3 : ℝ) * τ) ^ (-1 : ℝ) := by
      rw [Real.mul_rpow (by norm_num) hpos]
      simp only [Real.rpow_neg_one]
      norm_num
    simp only [hF, rhoBump]
    rw [harg, hv, hpow]
    ring_nf
  have hc1 : ContinuousOn (fun τ : ℝ => eta τ * (1 + (1 / 3 : ℝ) * τ) ^ (-1 : ℝ))
      (Set.Icc (-1 : ℝ) 1) := by
    refine eta_continuous.continuousOn.mul (ContinuousOn.rpow_const (by fun_prop) ?_)
    intro τ hτ
    exact Or.inl (by linarith [hτ.1] : (0 : ℝ) < 1 + (1 / 3 : ℝ) * τ).ne'
  have hint : IntervalIntegrable (fun τ : ℝ =>
      Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I) *
        (((eta τ * (1 + (1 / 3 : ℝ) * τ) ^ (-1 : ℝ) : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * (ζ / 2) * τ : ℝ) : ℂ) * Complex.I)))
      volume (-1) 1 := by
    apply ContinuousOn.intervalIntegrable_of_Icc (by norm_num)
    apply continuousOn_const.mul
    apply (Complex.continuous_ofReal.comp_continuousOn hc1).mul
    exact (by fun_prop : Continuous fun τ : ℝ =>
      Complex.exp (((2 * Real.pi * (ζ / 2) * τ : ℝ) : ℂ) * Complex.I)).continuousOn
  have hC : (Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I)
        * Fs (-1) (1 / 3) (ζ / 2)).re
      = ∫ τ in (-1 : ℝ)..1, eta τ * (1 + (1 / 3 : ℝ) * τ) ^ (-1 : ℝ) *
          Real.cos (2 * Real.pi * ζ * (1 / 2 * τ + 3 / 2)) := by
    unfold Fs
    rw [← intervalIntegral.integral_const_mul]
    have hcomm := Complex.reCLM.intervalIntegral_comp_comm hint
    simp only [Complex.reCLM_apply] at hcomm
    rw [← hcomm]
    apply intervalIntegral.integral_congr
    intro τ _
    simp only
    have hmul : Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I) *
        (((eta τ * (1 + (1 / 3 : ℝ) * τ) ^ (-1 : ℝ) : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * (ζ / 2) * τ : ℝ) : ℂ) * Complex.I))
        = ((eta τ * (1 + (1 / 3 : ℝ) * τ) ^ (-1 : ℝ) : ℝ) : ℂ) *
          Complex.exp ((((2 * Real.pi * ζ * (3 / 2) + 2 * Real.pi * (ζ / 2) * τ : ℝ)) : ℂ)
            * Complex.I) := by
      rw [Complex.ofReal_add, add_mul, Complex.exp_add]
      ring
    rw [hmul, Complex.re_ofReal_mul, Complex.exp_ofReal_mul_I_re]
    congr 2
    ring
  rw [hA, hB, hC, intervalIntegral.integral_const_mul]
  ring

theorem dilKernel_abs_le (ζ : ℝ) :
    |dilKernel ζ| ≤ (2 / 3) * (2 ^ 20 * Real.exp (-(2 * Real.sqrt |ζ / 2|))) := by
  rw [dilKernel_eq, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2 / 3)]
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  calc |(Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I)
          * Fs (-1) (1 / 3) (ζ / 2)).re|
      ≤ ‖Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I)
          * Fs (-1) (1 / 3) (ζ / 2)‖ := Complex.abs_re_le_norm _
    _ = ‖Fs (-1) (1 / 3) (ζ / 2)‖ := by
        rw [norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul]
    _ ≤ 2 ^ 20 * Real.exp (-(2 * Real.sqrt |ζ / 2|)) :=
        Fs_norm_le_exp2 (-1) (1 / 3) (ζ / 2) (by norm_num) (by norm_num) (by norm_num)
          (by norm_num)

noncomputable def dilK : ℝ := (2 / 3) * 2 ^ 20

noncomputable def dilC : ℝ := 2 * Real.sqrt (1 / 2)

theorem dilK_nonneg : 0 ≤ dilK := by unfold dilK; positivity

theorem dilC_pos : 0 < dilC := by
  unfold dilC
  have : 0 < Real.sqrt (1 / 2) := Real.sqrt_pos.2 (by norm_num)
  linarith

/-- Decay in the form used by the dual tail lemmas. -/
theorem dilKernel_decay (ξ : ℝ) :
    |dilKernel ξ| ≤ dilK * Real.exp (-(dilC * Real.sqrt |ξ|)) := by
  have h := dilKernel_abs_le ξ
  have habs : |ξ / 2| = 1 / 2 * |ξ| := by
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    ring
  have hs : Real.sqrt |ξ / 2| = Real.sqrt (1 / 2) * Real.sqrt |ξ| := by
    rw [habs]
    exact Real.sqrt_mul (by norm_num) _
  have e : -(2 * Real.sqrt |ξ / 2|) = -(dilC * Real.sqrt |ξ|) := by
    rw [hs]
    unfold dilC
    ring
  rw [e] at h
  calc |dilKernel ξ| ≤ _ := h
    _ = dilK * Real.exp (-(dilC * Real.sqrt |ξ|)) := by unfold dilK; ring

end DirichletDivisor
