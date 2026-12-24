module

public import DirichletDivisor.FrequencyLocalized.MordellParams

@[expose] public section

set_option linter.style.whitespace false

/-!
# σ-uniform bounds for the Mordell integrand

The earlier dominating functions used only `‖cosh(πθy)‖ ≥ 1`, which costs a factor
`e^{(πU)²/(πσ/2)}` — exponentially large for small `σ`.  The true denominator grows like
`e^{π|y|/√2}`: `e^{π|y|√2/2} ≤ 4‖cosh(πθy)‖`.  Hence for `‖u‖ ≤ U < 1/(2√2)` and `c = π(√2/2 - 2U)`,
`‖e^{-πσy²-2πuθy}/cosh(πθy)‖ ≤ 4 e^{-c|y|}`, uniformly in `σ > 0`.
-/

open MeasureTheory Set

namespace DirichletDivisor
namespace ThreeTen

theorem abs_sinh_le_norm_cosh (y : ℝ) :
    |Real.sinh (Real.pi * y * (Real.sqrt 2 / 2))| ≤
      ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
  set a : ℝ := Real.pi * y * (Real.sqrt 2 / 2) with ha
  have hz : (Real.pi : ℂ) * mordellTheta * (y : ℂ) = (a : ℂ) + (a : ℂ) * Complex.I := by
    rw [mordellTheta_eq, ha]
    push_cast
    ring
  have hc : Complex.cosh ((a : ℂ) + (a : ℂ) * Complex.I) =
      ((Real.cosh a * Real.cos a : ℝ) : ℂ) + ((Real.sinh a * Real.sin a : ℝ) : ℂ) * Complex.I := by
    rw [Complex.cosh_add, Complex.cosh_mul_I, Complex.sinh_mul_I, ← Complex.ofReal_cosh,
      ← Complex.ofReal_sinh, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    push_cast
    ring
  rw [hz, hc, Complex.norm_add_mul_I]
  apply Real.abs_le_sqrt
  have hcosh : Real.cosh a ^ 2 = Real.sinh a ^ 2 + 1 := Real.cosh_sq a
  have hcos : Real.cos a ^ 2 = 1 - Real.sin a ^ 2 := Real.cos_sq' a
  have : (Real.cosh a * Real.cos a) ^ 2 + (Real.sinh a * Real.sin a) ^ 2 =
      Real.sinh a ^ 2 + Real.cos a ^ 2 := by
    calc (Real.cosh a * Real.cos a) ^ 2 + (Real.sinh a * Real.sin a) ^ 2
        = Real.cosh a ^ 2 * Real.cos a ^ 2 + Real.sinh a ^ 2 * Real.sin a ^ 2 := by ring
      _ = (Real.sinh a ^ 2 + 1) * Real.cos a ^ 2 + Real.sinh a ^ 2 * (1 - Real.cos a ^ 2) := by
          rw [hcosh]
          have := Real.sin_sq_add_cos_sq a
          have h2 : Real.sin a ^ 2 = 1 - Real.cos a ^ 2 := by linarith
          rw [h2]
      _ = Real.sinh a ^ 2 + Real.cos a ^ 2 := by ring
  rw [this]
  nlinarith [sq_nonneg (Real.cos a)]

/-- `exp(π|y|√2/2) / 4 ≤ ‖cosh(πθy)‖`. -/
theorem exp_div_four_le_norm_cosh (y : ℝ) :
    Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) / 4 ≤
      ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
  have h1 := one_le_norm_cosh_mordell y
  have h2 := abs_sinh_le_norm_cosh y
  set t : ℝ := Real.pi * |y| * (Real.sqrt 2 / 2) with ht
  have ht0 : 0 ≤ t := by positivity
  have habs : |Real.pi * y * (Real.sqrt 2 / 2)| = t := by
    rw [ht, abs_mul, abs_mul, abs_of_pos Real.pi_pos,
      abs_of_pos (by positivity : (0 : ℝ) < Real.sqrt 2 / 2)]
  have hsinh : |Real.sinh (Real.pi * y * (Real.sqrt 2 / 2))| = Real.sinh t := by
    rw [Real.abs_sinh, habs]
  rw [hsinh] at h2
  by_cases hc : Real.exp t ≤ 4
  · linarith
  · push_neg at hc
    have hsd : Real.sinh t = (Real.exp t - Real.exp (-t)) / 2 := Real.sinh_eq t
    have hneg : Real.exp (-t) * Real.exp t = 1 := by rw [← Real.exp_add]; simp
    have hp : 0 < Real.exp t := Real.exp_pos t
    have hn : 0 < Real.exp (-t) := Real.exp_pos (-t)
    have : Real.exp (-t) ≤ 1 / 4 := by
      by_contra hcon
      push_neg at hcon
      nlinarith
    nlinarith

theorem norm_mordellNumC_le_four_cosh (σ U : ℝ) (hσ : 0 < σ) (hU : 2 * U ≤ Real.sqrt 2 / 2)
    (u : ℂ) (hu : ‖u‖ ≤ U) (y : ℝ) :
    ‖mordellNumC σ u y‖ ≤ 4 * ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
  have h1 := norm_mordellNumC_le σ U u hu y
  have h2 := exp_div_four_le_norm_cosh y
  have h3 : Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) ≤
      Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) := by
    apply Real.exp_le_exp.mpr
    have : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
    have : 2 * Real.pi * U * |y| ≤ Real.pi * |y| * (Real.sqrt 2 / 2) := by
      have := mul_le_mul_of_nonneg_left hU (by positivity : 0 ≤ Real.pi * |y|)
      nlinarith
    linarith
  linarith

/-- **σ-uniform sup bound**: `‖g(u,y)‖ ≤ 4 e^{-c|y|}` with `c = π(√2/2 - 2U)`. -/
theorem norm_mordellIntegrandC_unif (σ U : ℝ) (hσ : 0 < σ) (u : ℂ) (hu : ‖u‖ ≤ U) (y : ℝ) :
    ‖mordellIntegrandC σ u y‖ ≤ 4 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * U)) * |y|) := by
  unfold mordellIntegrandC
  rw [norm_div]
  have h1 := norm_mordellNumC_le σ U u hu y
  have h2 := exp_div_four_le_norm_cosh y
  have hp : 0 < Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) := Real.exp_pos _
  have hcpos : 0 < ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
    have := one_le_norm_cosh_mordell y; linarith
  have h3 : Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) ≤
      Real.exp (2 * Real.pi * U * |y|) := by
    apply Real.exp_le_exp.mpr
    have : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
    linarith
  rw [div_le_iff₀ hcpos]
  have hid : Real.exp (2 * Real.pi * U * |y|) =
      Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * U)) * |y|) *
        Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) := by
    rw [← Real.exp_add]; congr 1; ring
  have hE := Real.exp_pos (-(Real.pi * (Real.sqrt 2 / 2 - 2 * U)) * |y|)
  calc ‖mordellNumC σ u y‖ ≤ Real.exp (2 * Real.pi * U * |y|) := h1.trans h3
    _ = Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * U)) * |y|) *
          Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) := hid
    _ ≤ Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * U)) * |y|) *
          (4 * ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖) := by
        apply mul_le_mul_of_nonneg_left _ hE.le
        linarith
    _ = 4 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * U)) * |y|) *
          ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by ring

/-- **σ-uniform `y`-derivative bound** (no exponential factor): for `|y| ≤ Y` and `2U ≤ √2/2`,
`‖g'(y)‖ ≤ 4(2πσY + 2πU + π√2)`. -/
theorem norm_mordellIntegrandY'_unif (σ U Y : ℝ) (hσ : 0 < σ) (hU : 2 * U ≤ Real.sqrt 2 / 2)
    (u : ℂ) (hu : ‖u‖ ≤ U) (y : ℝ) (hy : |y| ≤ Y) :
    ‖mordellIntegrandY' σ u y‖ ≤ 4 * (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2) := by
  unfold mordellIntegrandY'
  set cosh_ := Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) with hcosh_
  set num := mordellNumC σ u y with hnum
  have hc1 : 1 ≤ ‖cosh_‖ := one_le_norm_cosh_mordell y
  have hsinh := norm_sinh_le_sqrt_two_mul y
  have hN := norm_mordellNumC_le_four_cosh σ U hσ hU u hu y
  have hY0 : 0 ≤ Y := (abs_nonneg y).trans hy
  have hU0 : 0 ≤ U := (norm_nonneg u).trans hu
  have hA : ‖-(((Real.pi * σ : ℝ) : ℂ) * (2 * (y : ℂ))) + (-(2 * (Real.pi : ℂ) * u * mordellTheta))‖
      ≤ 2 * Real.pi * σ * Y + 2 * Real.pi * U := by
    refine (norm_add_le _ _).trans ?_
    have e1 : ‖-(((Real.pi * σ : ℝ) : ℂ) * (2 * (y : ℂ)))‖ = 2 * Real.pi * σ * |y| := by
      simp [abs_of_pos hσ, abs_of_pos Real.pi_pos]
      ring
    have e2 : ‖-(2 * (Real.pi : ℂ) * u * mordellTheta)‖ = 2 * Real.pi * ‖u‖ := by
      simp [norm_mordellTheta_one, abs_of_pos Real.pi_pos]
    rw [e1, e2]
    have hpsY : 2 * Real.pi * σ * |y| ≤ 2 * Real.pi * σ * Y :=
      mul_le_mul_of_nonneg_left hy (by positivity)
    have hpU : 2 * Real.pi * ‖u‖ ≤ 2 * Real.pi * U :=
      mul_le_mul_of_nonneg_left hu (by positivity)
    linarith
  have hcpos : 0 < ‖cosh_‖ := by linarith
  rw [norm_div, norm_pow]
  rw [div_le_iff₀ (by positivity)]
  have hterm1 : ‖(-(((Real.pi * σ : ℝ) : ℂ) * (2 * (y : ℂ))) +
        (-(2 * (Real.pi : ℂ) * u * mordellTheta))) * num * cosh_‖ ≤
      (2 * Real.pi * σ * Y + 2 * Real.pi * U) * (4 * ‖cosh_‖) * ‖cosh_‖ := by
    rw [norm_mul, norm_mul]
    gcongr
  have hterm2 : ‖num * (Complex.sinh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) *
        ((Real.pi : ℂ) * mordellTheta))‖ ≤
      (4 * ‖cosh_‖) * (Real.sqrt 2 * ‖cosh_‖ * Real.pi) := by
    rw [norm_mul, norm_mul, norm_mul, norm_mordellTheta_one]
    have hpi : ‖(Real.pi : ℂ)‖ = Real.pi := by
      rw [Complex.norm_real, Real.norm_of_nonneg Real.pi_pos.le]
    rw [hpi, mul_one]
    gcongr
  have hsub := norm_sub_le
    ((-(((Real.pi * σ : ℝ) : ℂ) * (2 * (y : ℂ))) +
        (-(2 * (Real.pi : ℂ) * u * mordellTheta))) * num * cosh_)
    (num * (Complex.sinh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) *
        ((Real.pi : ℂ) * mordellTheta)))
  calc _ ≤ _ := hsub
    _ ≤ (2 * Real.pi * σ * Y + 2 * Real.pi * U) * (4 * ‖cosh_‖) * ‖cosh_‖ +
        (4 * ‖cosh_‖) * (Real.sqrt 2 * ‖cosh_‖ * Real.pi) := add_le_add hterm1 hterm2
    _ = 4 * (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2) * ‖cosh_‖ ^ 2 := by ring

end ThreeTen
end DirichletDivisor
