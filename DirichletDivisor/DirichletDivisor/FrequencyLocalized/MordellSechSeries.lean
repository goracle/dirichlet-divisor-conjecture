module

public import DirichletDivisor.FrequencyLocalized.MordellWatsonGeo
public import Mathlib.Analysis.Complex.CauchyIntegral

@[expose] public section

set_option linter.style.whitespace false

/-!
# Taylor series of `e^{-πσz²}/cosh(πθz)` at the origin

`sechGauss σ z = e^{-πσ z²}/cosh(πθ z)` is holomorphic on `|z| ≤ 1/4` (the nearest zero of
`cosh(πθ z)` is at `|z| = 1/2`).  Its Cauchy power series has coefficients bounded by
`2 e^{πσ/16} · 4^j`.  These are the ingredients for the remainder `R_K` of the half-line expansion.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set Finset

/-- `cosh` is bounded below by the cosine of its imaginary part. -/
theorem abs_cos_im_le_norm_cosh (w : ℂ) : |Real.cos w.im| ≤ ‖Complex.cosh w‖ := by
  have h1 : |(Complex.cosh w).re| ≤ ‖Complex.cosh w‖ := Complex.abs_re_le_norm _
  have hc : (Complex.cosh w).re = Real.cosh w.re * Real.cos w.im := by
    have hw : w = (w.re : ℂ) + (w.im : ℂ) * Complex.I := (Complex.re_add_im w).symm
    conv_lhs => rw [hw]
    rw [Complex.cosh_add, Complex.cosh_mul_I, Complex.sinh_mul_I, ← Complex.ofReal_cosh,
      ← Complex.ofReal_sinh, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    simp
    exact Or.inl (by rw [← Complex.ofReal_cos, Complex.ofReal_re])
  rw [hc, abs_mul, abs_of_pos (Real.cosh_pos _)] at h1
  have h2 : 1 ≤ Real.cosh w.re := Real.one_le_cosh _
  have h3 : 0 ≤ |Real.cos w.im| := abs_nonneg _
  nlinarith

/-- On `‖z‖ ≤ 1/4`, `‖cosh(πθz)‖ ≥ 1/2`. -/
theorem half_le_norm_cosh_small (z : ℂ) (hz : ‖z‖ ≤ 1 / 4) :
    1 / 2 ≤ ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * z)‖ := by
  set w : ℂ := (Real.pi : ℂ) * mordellTheta * z with hw
  have hnorm : ‖w‖ ≤ Real.pi / 4 := by
    rw [hw, norm_mul, norm_mul, mordellTheta_norm_eq_one, mul_one, Complex.norm_real,
      Real.norm_eq_abs, abs_of_pos Real.pi_pos]
    nlinarith [Real.pi_pos]
  have him : |w.im| ≤ Real.pi / 4 := (Complex.abs_im_le_norm w).trans hnorm
  have hc : Real.cos (Real.pi / 4) ≤ Real.cos |w.im| :=
    Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _) (by linarith [Real.pi_pos]) him
  rw [Real.cos_abs, Real.cos_pi_div_four] at hc
  have hs : (1 : ℝ) / 2 ≤ Real.sqrt 2 / 2 := by
    have : (1 : ℝ) ≤ Real.sqrt 2 := by
      rw [show (1 : ℝ) = Real.sqrt 1 by simp]
      exact Real.sqrt_le_sqrt (by norm_num)
    linarith
  have hpos : 0 ≤ Real.cos w.im := le_trans (by linarith) hc
  have := abs_cos_im_le_norm_cosh w
  rw [abs_of_nonneg hpos] at this
  linarith

/-- The function whose Taylor coefficients drive the remainder. -/
noncomputable def sechGauss (σ : ℝ) (z : ℂ) : ℂ :=
  Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * z ^ 2) /
    Complex.cosh ((Real.pi : ℂ) * mordellTheta * z)

/-- Radius `1/4` as a nonnegative real. -/
noncomputable def mordellRad : NNReal := ⟨1 / 4, by norm_num⟩

theorem mordellRad_coe : (mordellRad : ℝ) = 1 / 4 := rfl

theorem norm_sechGauss_le (σ : ℝ) (hσ : 0 ≤ σ) (z : ℂ) (hz : ‖z‖ ≤ 1 / 4) :
    ‖sechGauss σ z‖ ≤ 2 * Real.exp (Real.pi * σ / 16) := by
  unfold sechGauss
  rw [norm_div, Complex.norm_exp]
  have hc := half_le_norm_cosh_small z hz
  have hre : (-((Real.pi * σ : ℝ) : ℂ) * z ^ 2).re ≤ Real.pi * σ / 16 := by
    have h1 : (-((Real.pi * σ : ℝ) : ℂ) * z ^ 2).re = -(Real.pi * σ) * (z ^ 2).re := by
      rw [show (-((Real.pi * σ : ℝ) : ℂ)) = ((-(Real.pi * σ) : ℝ) : ℂ) by push_cast; ring,
        Complex.re_ofReal_mul]
    have h2 : -(z ^ 2).re ≤ ‖z‖ ^ 2 := by
      have := Complex.abs_re_le_norm (z ^ 2)
      rw [norm_pow] at this
      have := neg_le_abs ((z ^ 2).re)
      linarith
    have h3 : ‖z‖ ^ 2 ≤ 1 / 16 := by nlinarith [norm_nonneg z]
    have hps : 0 ≤ Real.pi * σ := by positivity
    rw [h1]
    nlinarith
  have he : Real.exp (-((Real.pi * σ : ℝ) : ℂ) * z ^ 2).re ≤ Real.exp (Real.pi * σ / 16) :=
    Real.exp_le_exp.2 hre
  have hpos : 0 < ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * z)‖ := by linarith
  rw [div_le_iff₀ hpos]
  have : 0 ≤ Real.exp (Real.pi * σ / 16) := (Real.exp_pos _).le
  nlinarith

theorem differentiableOn_sechGauss (σ : ℝ) :
    DifferentiableOn ℂ (sechGauss σ) (Metric.closedBall (0 : ℂ) (mordellRad : ℝ)) := by
  intro z hz
  have hz' : ‖z‖ ≤ 1 / 4 := by
    have := mem_closedBall_zero_iff.1 hz
    rwa [mordellRad_coe] at this
  have hne : Complex.cosh ((Real.pi : ℂ) * mordellTheta * z) ≠ 0 := by
    intro h
    have := half_le_norm_cosh_small z hz'
    rw [h, norm_zero] at this
    linarith
  refine DifferentiableAt.differentiableWithinAt ?_
  unfold sechGauss
  exact (by fun_prop : DifferentiableAt ℂ (fun z : ℂ =>
    Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * z ^ 2)) z).div
    (by fun_prop) hne

/-- The `j`-th Taylor coefficient of `sechGauss σ` at `0`. -/
noncomputable def mordellCoef (σ : ℝ) (j : ℕ) : ℂ :=
  (cauchyPowerSeries (sechGauss σ) 0 (mordellRad : ℝ)).coeff j

theorem hasFPowerSeriesOnBall_sechGauss (σ : ℝ) :
    HasFPowerSeriesOnBall (sechGauss σ) (cauchyPowerSeries (sechGauss σ) 0 (mordellRad : ℝ))
      0 mordellRad :=
  (differentiableOn_sechGauss σ).hasFPowerSeriesOnBall (by
    show (0 : NNReal) < mordellRad
    exact_mod_cast (by norm_num : (0 : ℝ) < 1 / 4))

theorem norm_mordellCoef_le (σ : ℝ) (hσ : 0 ≤ σ) (j : ℕ) :
    ‖mordellCoef σ j‖ ≤ 2 * Real.exp (Real.pi * σ / 16) * 4 ^ j := by
  unfold mordellCoef
  rw [← FormalMultilinearSeries.norm_apply_eq_norm_coef]
  refine (norm_cauchyPowerSeries_le _ _ _ _).trans ?_
  have hint : ∫ θ : ℝ in (0 : ℝ)..2 * Real.pi,
      ‖sechGauss σ (circleMap 0 (mordellRad : ℝ) θ)‖ ≤
        2 * Real.exp (Real.pi * σ / 16) * (2 * Real.pi) := by
    have h := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := 0) (b := 2 * Real.pi) (f := fun θ : ℝ =>
        ‖sechGauss σ (circleMap 0 (mordellRad : ℝ) θ)‖)
      (C := 2 * Real.exp (Real.pi * σ / 16)) (by
        intro θ _
        rw [norm_norm]
        apply norm_sechGauss_le σ hσ
        rw [circleMap_zero, norm_mul, Complex.norm_exp_ofReal_mul_I, mul_one,
          Complex.norm_real, Real.norm_eq_abs, mordellRad_coe]
        rw [abs_of_pos (by norm_num)])
    have h2 : |2 * Real.pi - 0| = 2 * Real.pi := by
      rw [sub_zero, abs_of_pos (by positivity)]
    rw [h2] at h
    exact (le_abs_self _).trans (by simpa using h)
  have hR : |((mordellRad : ℝ))|⁻¹ ^ j = 4 ^ j := by
    rw [mordellRad_coe, abs_of_pos (by norm_num)]
    norm_num
  rw [hR]
  have hpi : (2 * Real.pi)⁻¹ * (2 * Real.exp (Real.pi * σ / 16) * (2 * Real.pi)) =
      2 * Real.exp (Real.pi * σ / 16) := by
    field_simp
  have h4 : 0 ≤ (4 : ℝ) ^ j := by positivity
  calc _ ≤ (2 * Real.pi)⁻¹ * (2 * Real.exp (Real.pi * σ / 16) * (2 * Real.pi)) * 4 ^ j := by
        apply mul_le_mul_of_nonneg_right _ h4
        exact mul_le_mul_of_nonneg_left hint (by positivity)
    _ = _ := by rw [hpi]

/-- The Taylor series of `sechGauss σ` converges to it on the real segment `|y| < 1/4`. -/
theorem hasSum_sechGauss (σ : ℝ) (y : ℝ) (hy : |y| < 1 / 4) :
    HasSum (fun j : ℕ => mordellCoef σ j * (y : ℂ) ^ j) (sechGauss σ (y : ℂ)) := by
  have h := (hasFPowerSeriesOnBall_sechGauss σ).hasSum
    (y := (y : ℂ)) (by
      first | rw [Metric.mem_eball_zero_iff] | rw [mem_eball_zero_iff]
      rw [eNorm_lt_coe, ← NNReal.coe_lt_coe, coe_nnnorm, Complex.norm_real, Real.norm_eq_abs,
        mordellRad_coe]
      exact hy)
  have e : ∀ n : ℕ, (cauchyPowerSeries (sechGauss σ) 0 (mordellRad : ℝ)) n (fun _ => (y : ℂ)) =
      mordellCoef σ n * (y : ℂ) ^ n := by
    intro n
    rw [FormalMultilinearSeries.apply_eq_pow_smul_coeff, smul_eq_mul, mul_comm]
    rfl
  have hfun : (fun n : ℕ => mordellCoef σ n * (y : ℂ) ^ n) =
      fun n : ℕ => (cauchyPowerSeries (sechGauss σ) 0 (mordellRad : ℝ)) n (fun _ => (y : ℂ)) :=
    funext fun n => (e n).symm
  rw [hfun]
  simpa using h

end ThreeTen
end DirichletDivisor
