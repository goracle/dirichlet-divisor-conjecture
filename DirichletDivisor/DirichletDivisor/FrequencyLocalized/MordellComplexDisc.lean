module

public import DirichletDivisor.FrequencyLocalized.MordellKernelLink

@[expose] public section

set_option linter.style.whitespace false

/-!
# Complex-`u` Mordell moment: a uniform bound on a disc

For complex `u` with `‖u‖ ≤ U`, the numerator `e^{-πσy² - 2πuθy}` and the Mordell moment
`M₀(σ,u) = ∫ e^{-πσy²-2πuθy}/cosh(πθy) dy` are bounded by a fixed constant, uniform in the disc.
This is the sup bound needed for a Cauchy estimate on Taylor coefficients.
-/

open MeasureTheory Set

namespace DirichletDivisor
namespace ThreeTen

/-- The complex-`u` numerator. -/
noncomputable def mordellNumC (σ : ℝ) (u : ℂ) (y : ℝ) : ℂ :=
  Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 + (-(2 * (Real.pi : ℂ) * u * mordellTheta)) * (y : ℂ))

/-- The complex-`u` Mordell moment (`k = 0`). -/
noncomputable def mordellMomentC (σ : ℝ) (u : ℂ) : ℂ :=
  ∫ y : ℝ, mordellNumC σ u y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))

theorem norm_mordellNumC_le (σ U : ℝ) (u : ℂ) (hu : ‖u‖ ≤ U) (y : ℝ) :
    ‖mordellNumC σ u y‖ ≤ Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) := by
  unfold mordellNumC
  rw [Complex.norm_exp]
  apply Real.exp_le_exp.mpr
  have hre := Complex.re_le_norm (-(2 * (Real.pi : ℂ) * u * mordellTheta) * (y : ℂ))
  have hw : ‖-(2 * (Real.pi : ℂ) * u * mordellTheta) * (y : ℂ)‖ ≤ 2 * Real.pi * U * |y| := by
    rw [norm_mul, norm_neg, norm_mul, norm_mul, norm_mul, norm_mordellTheta_one]
    have h2 : ‖(2 : ℂ)‖ = 2 := by norm_num
    have hpi : ‖(Real.pi : ℂ)‖ = Real.pi := by
      rw [Complex.norm_real, Real.norm_of_nonneg Real.pi_pos.le]
    have hyy : ‖(y : ℂ)‖ = |y| := Complex.norm_real y
    rw [h2, hpi, hyy]
    have hpos : 0 ≤ 2 * Real.pi * |y| := by positivity
    nlinarith [mul_le_mul_of_nonneg_left hu hpos]
  have hsplit : (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
      (-(2 * (Real.pi : ℂ) * u * mordellTheta)) * (y : ℂ)).re =
      -(Real.pi * σ * y ^ 2) + (-(2 * (Real.pi : ℂ) * u * mordellTheta) * (y : ℂ)).re := by
    have : -((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 = ((-(Real.pi * σ * y ^ 2) : ℝ) : ℂ) := by
      push_cast; ring
    rw [show (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
      (-(2 * (Real.pi : ℂ) * u * mordellTheta)) * (y : ℂ)) =
      ((-(Real.pi * σ * y ^ 2) : ℝ) : ℂ) + (-(2 * (Real.pi : ℂ) * u * mordellTheta) * (y : ℂ)) by
        push_cast; ring]
    rw [Complex.add_re, Complex.ofReal_re]
  rw [hsplit]
  have := (Complex.re_le_norm _).trans hw
  linarith

theorem norm_mordellMomentC_le (σ U : ℝ) (hσ : 0 < σ) (u : ℂ) (hu : ‖u‖ ≤ U) :
    ‖mordellMomentC σ u‖ ≤ ∫ y : ℝ, mordellDom 0 σ U y := by
  unfold mordellMomentC
  refine (norm_integral_le_of_norm_le (integrable_mordellDom 0 σ U hσ) ?_)
  refine MeasureTheory.ae_of_all _ (fun y => ?_)
  have hc : 1 ≤ ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ :=
    one_le_norm_cosh_mordell y
  rw [norm_div]
  have hN := norm_mordellNumC_le σ U u hu y
  have e2 : Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) ≤
      Real.exp (-(Real.pi * σ / 2) * y ^ 2) * Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := by
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (exp_gauss_absorb σ U y hσ)
  have hdom : mordellDom 0 σ U y =
      Real.exp (-(Real.pi * σ / 2) * y ^ 2) * Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := by
    unfold mordellDom
    rw [abs_mul, abs_of_pos (Real.exp_pos _)]
    simp
  rw [hdom]
  calc ‖mordellNumC σ u y‖ / ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖
      ≤ ‖mordellNumC σ u y‖ := div_le_self (norm_nonneg _) hc
    _ ≤ _ := hN.trans e2

/-- **Uniform bound on a disc.** For `‖u - a‖ ≤ r`, `M₀(σ,u)` is bounded by a constant
independent of `u`: the constant is the dominating moment at radius `‖a‖ + r`. -/
theorem norm_mordellMomentC_disc (σ a r : ℝ) (hσ : 0 < σ) (u : ℂ) (hu : ‖u - (a : ℂ)‖ ≤ r) :
    ‖mordellMomentC σ u‖ ≤ ∫ y : ℝ, mordellDom 0 σ (|a| + r) y := by
  refine norm_mordellMomentC_le σ (|a| + r) hσ u ?_
  calc ‖u‖ = ‖(u - (a : ℂ)) + (a : ℂ)‖ := by ring_nf
    _ ≤ ‖u - (a : ℂ)‖ + ‖(a : ℂ)‖ := norm_add_le _ _
    _ ≤ r + |a| := by
        rw [Complex.norm_real, Real.norm_eq_abs]; linarith
    _ = |a| + r := by ring

end ThreeTen
end DirichletDivisor
