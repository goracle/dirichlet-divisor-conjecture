module

public import DirichletDivisor.FrequencyLocalized.MordellKernel
public import Mathlib.Analysis.Calculus.ParametricIntegral
public import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

@[expose] public section

set_option linter.style.whitespace false

/-!
# Derivatives of the Mordell integral in the shift parameter `u`

For `σ > 0` the integrand `G k σ u y = (-(2πθy))^k · e^{-πσy² - 2πuθy} / cosh(πθy)` satisfies
`∂_u G k = G (k+1)`.  On a bounded range `|u| < U` every `G k` is dominated by a fixed integrable
Gaussian-type function, so differentiation under the integral sign gives
`∂_u (∫ G k) = ∫ G (k+1)`, with an explicit bound on each `∫ G k`.
-/

open MeasureTheory Complex

namespace DirichletDivisor
namespace ThreeTen

/-- The derivative coefficient `c(y) = -(2πθy)`. -/
noncomputable def mordellDerivC (y : ℝ) : ℂ := -(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))

theorem norm_mordellTheta_one : ‖mordellTheta‖ = 1 := by
  unfold mordellTheta
  have h : (Real.pi : ℂ) / 4 * Complex.I = (((Real.pi / 4 : ℝ)) : ℂ) * Complex.I := by
    push_cast; ring
  rw [h, Complex.norm_exp_ofReal_mul_I]

theorem norm_mordellC (y : ℝ) : ‖mordellDerivC y‖ = 2 * Real.pi * |y| := by
  unfold mordellDerivC
  rw [norm_neg, norm_mul, norm_mul, norm_mul, norm_mordellTheta_one, mul_one]
  rw [show ((2 : ℂ)) = ((2 : ℝ) : ℂ) by norm_num, show ((Real.pi : ℝ) : ℂ) = ((Real.pi : ℝ) : ℂ) from rfl,
    Complex.norm_real, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs,
    Real.norm_eq_abs, abs_of_pos Real.pi_pos, abs_of_pos (by norm_num : (0:ℝ) < 2)]

/-- The Gaussian-times-`c^k` integrand, with the cosh denominator. -/
noncomputable def mordellMomentG (k : ℕ) (σ u : ℝ) (y : ℝ) : ℂ :=
  (mordellDerivC y) ^ k * mordellNum σ u y /
    Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))

theorem mordellNum_eq_exp_split (σ u y : ℝ) :
    mordellNum σ u y =
      Complex.exp (((-(Real.pi * σ * y ^ 2) : ℝ) : ℂ)) *
        Complex.exp (-(((2 * Real.pi * u : ℝ) : ℂ) * mordellTheta) * (y : ℂ)) := by
  unfold mordellNum
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

/-- `∂_u` of the numerator. -/
theorem hasDerivAt_mordellNum (σ y u : ℝ) :
    HasDerivAt (fun v : ℝ => mordellNum σ v y) (mordellDerivC y * mordellNum σ u y) u := by
  have hfun : (fun v : ℝ => mordellNum σ v y) = fun v : ℝ =>
      Complex.exp (((-(Real.pi * σ * y ^ 2) : ℝ) : ℂ) + (v : ℂ) * mordellDerivC y) := by
    funext v
    unfold mordellNum mordellDerivC
    congr 1
    push_cast
    ring
  have hnum : mordellNum σ u y = Complex.exp (((-(Real.pi * σ * y ^ 2) : ℝ) : ℂ) +
      (u : ℂ) * mordellDerivC y) := congrFun hfun u
  rw [hfun]
  have h1 : HasDerivAt (fun v : ℝ => (v : ℂ)) 1 u := by
    simpa using (hasDerivAt_id u).ofReal_comp
  have h2 := ((h1.mul_const (mordellDerivC y)).const_add
    (((-(Real.pi * σ * y ^ 2) : ℝ) : ℂ))).cexp
  convert h2 using 1
  rw [one_mul, hnum]
  ring

theorem hasDerivAt_mordellG (k : ℕ) (σ u y : ℝ) :
    HasDerivAt (fun v : ℝ => mordellMomentG k σ v y) (mordellMomentG (k + 1) σ u y) u := by
  unfold mordellMomentG
  have hcos : Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) ≠ 0 :=
    cosh_mordell_ne_zero y
  have h := ((hasDerivAt_mordellNum σ y u).const_mul ((mordellDerivC y) ^ k)).div_const
    (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))
  convert h using 1
  rw [pow_succ]
  ring

/-- Continuity in `y`. -/
theorem continuous_mordellG (k : ℕ) (σ u : ℝ) :
    Continuous fun y : ℝ => mordellMomentG k σ u y := by
  unfold mordellMomentG
  have hc : Continuous fun y : ℝ => mordellDerivC y := by
    unfold mordellDerivC; fun_prop
  have hn : Continuous fun y : ℝ => mordellNum σ u y := by
    unfold mordellNum; fun_prop
  refine Continuous.div ((hc.pow k).mul hn) ?_ ?_
  · exact Complex.continuous_cosh.comp (by fun_prop)
  · intro y
    exact cosh_mordell_ne_zero y

/-- Numerator bound on `|u| ≤ U`. -/
theorem norm_mordellNum_le (σ U u y : ℝ) (hu : |u| ≤ U) :
    ‖mordellNum σ u y‖ ≤ Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) := by
  rw [mordellNum_eq_exp_split, norm_mul, Complex.norm_exp_ofReal, Complex.norm_exp, ← Real.exp_add]
  apply Real.exp_le_exp.mpr
  have hre := Complex.re_le_norm (-(((2 * Real.pi * u : ℝ) : ℂ) * mordellTheta) * (y : ℂ))
  have hn : ‖-(((2 * Real.pi * u : ℝ) : ℂ) * mordellTheta) * (y : ℂ)‖ = 2 * Real.pi * |u| * |y| := by
    rw [norm_mul, norm_neg, norm_mul, norm_mordellTheta_one, mul_one]
    simp only [Complex.norm_real, Real.norm_eq_abs, abs_mul, abs_of_pos Real.pi_pos, abs_two]
  have hy : 0 ≤ 2 * Real.pi * |y| := by positivity
  have : 2 * Real.pi * |u| * |y| ≤ 2 * Real.pi * U * |y| := by
    have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hu (by positivity : (0:ℝ) ≤ 2 * Real.pi)) (abs_nonneg y)
    linarith
  linarith

/-- Pointwise bound for `G k` on `|u| ≤ U`. -/
theorem norm_mordellG_le (k : ℕ) (σ U u y : ℝ) (hu : |u| ≤ U) :
    ‖mordellMomentG k σ u y‖ ≤ (2 * Real.pi * |y|) ^ k *
      Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) := by
  unfold mordellMomentG
  rw [norm_div, norm_mul, norm_pow, norm_mordellC]
  have hc : 1 ≤ ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := one_le_norm_cosh_mordell y
  have hN := norm_mordellNum_le σ U u y hu
  calc (2 * Real.pi * |y|) ^ k * ‖mordellNum σ u y‖ /
        ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖
      ≤ (2 * Real.pi * |y|) ^ k * ‖mordellNum σ u y‖ := div_le_self (by positivity) hc
    _ ≤ (2 * Real.pi * |y|) ^ k * Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) :=
        mul_le_mul_of_nonneg_left hN (by positivity)

/-- Completing the square: the Gaussian `e^{-πσy²}` absorbs the linear `|y|` term at the price of a
constant `(πU)²/b`, with `b = πσ/2`. -/
theorem exp_gauss_absorb (σ U y : ℝ) (hσ : 0 < σ) :
    -(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y| ≤
      -(Real.pi * σ / 2) * y ^ 2 + (Real.pi * U) ^ 2 / (Real.pi * σ / 2) := by
  have hb : 0 < Real.pi * σ / 2 := div_pos (mul_pos Real.pi_pos hσ) two_pos
  have hpy : Real.pi * σ * y ^ 2 = 2 * (Real.pi * σ / 2) * y ^ 2 := by ring
  have hc : (Real.pi * U) ^ 2 / (Real.pi * σ / 2) * (Real.pi * σ / 2) = (Real.pi * U) ^ 2 :=
    div_mul_cancel₀ _ hb.ne'
  have key : 0 ≤ (Real.pi * σ / 2) * y ^ 2 - 2 * Real.pi * U * |y| +
      (Real.pi * U) ^ 2 / (Real.pi * σ / 2) := by
    have hy2 : |y| ^ 2 = y ^ 2 := sq_abs y
    have hbX : (Real.pi * σ / 2) * ((Real.pi * σ / 2) * y ^ 2 - 2 * Real.pi * U * |y| +
        (Real.pi * U) ^ 2 / (Real.pi * σ / 2)) = ((Real.pi * σ / 2) * |y| - Real.pi * U) ^ 2 := by
      linear_combination (-(Real.pi * σ / 2) ^ 2) * hy2 + hc
    have hsq : 0 ≤ (Real.pi * σ / 2) * ((Real.pi * σ / 2) * y ^ 2 - 2 * Real.pi * U * |y| +
        (Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := by
      rw [hbX]; exact sq_nonneg _
    exact (mul_nonneg_iff_of_pos_left hb).mp hsq
  rw [hpy]
  linarith

/-- The dominating function, uniform over `|u| ≤ U`: a polynomial-times-Gaussian. -/
noncomputable def mordellDom (k : ℕ) (σ U y : ℝ) : ℝ :=
  (2 * Real.pi) ^ k * (|y ^ k * Real.exp (-(Real.pi * σ / 2) * y ^ 2)|) *
    Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2))

theorem mordellG_norm_le_dom (k : ℕ) (σ U u y : ℝ) (hσ : 0 < σ) (hu : |u| ≤ U) :
    ‖mordellMomentG k σ u y‖ ≤ mordellDom k σ U y := by
  have h1 := norm_mordellG_le k σ U u y hu
  have e2 : Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) ≤
      Real.exp (-(Real.pi * σ / 2) * y ^ 2) * Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := by
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (exp_gauss_absorb σ U y hσ)
  calc ‖mordellMomentG k σ u y‖
      ≤ (2 * Real.pi * |y|) ^ k * Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) := h1
    _ ≤ (2 * Real.pi * |y|) ^ k *
          (Real.exp (-(Real.pi * σ / 2) * y ^ 2) * Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2))) :=
        mul_le_mul_of_nonneg_left e2 (by positivity)
    _ = mordellDom k σ U y := by
        unfold mordellDom
        rw [abs_mul, abs_of_pos (Real.exp_pos _), mul_pow, abs_pow]
        ring

theorem integrable_mordellDom (k : ℕ) (σ U : ℝ) (hσ : 0 < σ) :
    MeasureTheory.Integrable (mordellDom k σ U) := by
  have hb : 0 < Real.pi * σ / 2 := div_pos (mul_pos Real.pi_pos hσ) two_pos
  have hs : (-1 : ℝ) < (k : ℝ) := by
    have := (Nat.cast_nonneg k : (0 : ℝ) ≤ k); linarith
  have hI : MeasureTheory.Integrable fun y : ℝ => y ^ k * Real.exp (-(Real.pi * σ / 2) * y ^ 2) := by
    have := integrable_rpow_mul_exp_neg_mul_sq hb hs
    simpa [Real.rpow_natCast] using this
  exact ((hI.abs.const_mul ((2 * Real.pi) ^ k)).mul_const _)

/-- **Differentiation under the integral sign** for the `k`-th Mordell moment, on `|u0| < U`. -/
theorem hasDerivAt_mordellD (k : ℕ) (σ U u0 : ℝ) (hσ : 0 < σ) (hu0 : |u0| < U) :
    HasDerivAt (fun v : ℝ => ∫ y : ℝ, mordellMomentG k σ v y)
      (∫ y : ℝ, mordellMomentG (k + 1) σ u0 y) u0 := by
  have hball : Metric.ball (0 : ℝ) U ∈ nhds u0 := by
    apply Metric.isOpen_ball.mem_nhds
    simpa [Real.dist_eq] using hu0
  have hmem : ∀ v ∈ Metric.ball (0 : ℝ) U, |v| ≤ U := by
    intro v hv
    simp only [Metric.mem_ball, Real.dist_eq, sub_zero] at hv
    exact hv.le
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := MeasureTheory.volume)
    (s := Metric.ball (0 : ℝ) U) (bound := mordellDom (k + 1) σ U) hball
    (Filter.Eventually.of_forall fun v => (continuous_mordellG k σ v).aestronglyMeasurable)
    ?_ (continuous_mordellG (k + 1) σ u0).aestronglyMeasurable ?_
    (integrable_mordellDom (k + 1) σ U hσ) ?_).2
  · refine MeasureTheory.Integrable.mono' (integrable_mordellDom k σ U hσ)
      (continuous_mordellG k σ u0).aestronglyMeasurable
      (MeasureTheory.ae_of_all _ fun y => mordellG_norm_le_dom k σ U u0 y hσ hu0.le)
  · exact MeasureTheory.ae_of_all _ fun y v hv => mordellG_norm_le_dom (k + 1) σ U v y hσ (hmem v hv)
  · exact MeasureTheory.ae_of_all _ fun y v _ => hasDerivAt_mordellG k σ v y

end ThreeTen
end DirichletDivisor
