module

public import DirichletDivisor.FrequencyLocalized.MordellYLipschitz

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `y`-derivative of the Mordell integrand, and its Lipschitz constant

For `g(y) = e^{-πσy²-2πuθy}/cosh(πθy)` and `‖u‖ ≤ U`, `|y| ≤ Y`:
`‖g'(y)‖ ≤ L := (2πσY + 2πU + π√2) · e^{(πU)²/(πσ/2)}`, so `g` is `L`-Lipschitz on `[-Y, Y]`.
-/

open Set

namespace DirichletDivisor
namespace ThreeTen

/-- The `y`-derivative of the integrand. -/
noncomputable def mordellIntegrandY' (σ : ℝ) (u : ℂ) (y : ℝ) : ℂ :=
  ((-(((Real.pi * σ : ℝ) : ℂ) * (2 * (y : ℂ))) + (-(2 * (Real.pi : ℂ) * u * mordellTheta))) *
        mordellNumC σ u y *
        Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) -
      mordellNumC σ u y *
        (Complex.sinh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) *
          ((Real.pi : ℂ) * mordellTheta))) /
    Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) ^ 2

theorem hasDerivAt_mordellNumC_y (σ : ℝ) (u : ℂ) (y : ℝ) :
    HasDerivAt (fun y : ℝ => mordellNumC σ u y)
      ((-(((Real.pi * σ : ℝ) : ℂ) * (2 * (y : ℂ))) + (-(2 * (Real.pi : ℂ) * u * mordellTheta))) *
        mordellNumC σ u y) y := by
  have h1 : HasDerivAt (fun z : ℂ => -((Real.pi * σ : ℝ) : ℂ) * z ^ 2 +
      (-(2 * (Real.pi : ℂ) * u * mordellTheta)) * z)
      (-(((Real.pi * σ : ℝ) : ℂ) * (2 * (y : ℂ))) + (-(2 * (Real.pi : ℂ) * u * mordellTheta)))
      (y : ℂ) := by
    have h := ((hasDerivAt_pow 2 (y : ℂ)).const_mul (-((Real.pi * σ : ℝ) : ℂ))).add
      ((hasDerivAt_id (y : ℂ)).const_mul (-(2 * (Real.pi : ℂ) * u * mordellTheta)))
    have h' : HasDerivAt (fun z : ℂ => -((Real.pi * σ : ℝ) : ℂ) * z ^ 2 +
        (-(2 * (Real.pi : ℂ) * u * mordellTheta)) * z)
        (-((Real.pi * σ : ℝ) : ℂ) * ((2 : ℕ) * (y : ℂ) ^ (2 - 1)) +
          (-(2 * (Real.pi : ℂ) * u * mordellTheta)) * 1) (y : ℂ) := h
    convert h' using 1
    simp
  have h2 := (h1.cexp).comp_ofReal
  unfold mordellNumC
  convert h2 using 1
  ring

theorem hasDerivAt_mordellIntegrandC_y (σ : ℝ) (u : ℂ) (y : ℝ) :
    HasDerivAt (fun y : ℝ => mordellIntegrandC σ u y) (mordellIntegrandY' σ u y) y := by
  have hc : HasDerivAt (fun y : ℝ => Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))
      (Complex.sinh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) *
        ((Real.pi : ℂ) * mordellTheta)) y := by
    have h1 : HasDerivAt (fun z : ℂ => (Real.pi : ℂ) * mordellTheta * z)
        ((Real.pi : ℂ) * mordellTheta) (y : ℂ) := by
      simpa using (hasDerivAt_id (y : ℂ)).const_mul ((Real.pi : ℂ) * mordellTheta)
    exact (h1.ccosh).comp_ofReal
  have := (hasDerivAt_mordellNumC_y σ u y).div hc (cosh_mordell_ne_zero y)
  unfold mordellIntegrandC mordellIntegrandY'
  convert this using 1

theorem norm_mordellIntegrandY'_le (σ U Y : ℝ) (hσ : 0 < σ) (u : ℂ) (hu : ‖u‖ ≤ U) (y : ℝ)
    (hy : |y| ≤ Y) :
    ‖mordellIntegrandY' σ u y‖ ≤
      (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2) *
        Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := by
  unfold mordellIntegrandY'
  set cosh_ := Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) with hcosh_
  set num := mordellNumC σ u y with hnum
  have hc1 : 1 ≤ ‖cosh_‖ := one_le_norm_cosh_mordell y
  have hsinh := norm_sinh_le_sqrt_two_mul y
  have hN : ‖num‖ ≤ Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := by
    refine (norm_mordellNumC_le σ U u hu y).trans ?_
    apply Real.exp_le_exp.mpr
    have := exp_gauss_absorb σ U y hσ
    nlinarith [sq_nonneg y, Real.pi_pos, mul_pos Real.pi_pos hσ]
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
  have hE0 : 0 ≤ Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := (Real.exp_pos _).le
  have hcpos : 0 < ‖cosh_‖ := by linarith
  rw [norm_div, norm_pow]
  rw [div_le_iff₀ (by positivity)]
  have hterm1 : ‖(-(((Real.pi * σ : ℝ) : ℂ) * (2 * (y : ℂ))) +
        (-(2 * (Real.pi : ℂ) * u * mordellTheta))) * num * cosh_‖ ≤
      (2 * Real.pi * σ * Y + 2 * Real.pi * U) *
        Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) * ‖cosh_‖ := by
    rw [norm_mul, norm_mul]
    gcongr
  have hterm2 : ‖num * (Complex.sinh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) *
        ((Real.pi : ℂ) * mordellTheta))‖ ≤
      Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) * (Real.sqrt 2 * ‖cosh_‖ * Real.pi) := by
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
  have hsq : 0 ≤ Real.sqrt 2 := Real.sqrt_nonneg 2
  have hcsq : ‖cosh_‖ ≤ ‖cosh_‖ ^ 2 := by nlinarith
  calc _ ≤ _ := hsub
    _ ≤ (2 * Real.pi * σ * Y + 2 * Real.pi * U) *
          Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) * ‖cosh_‖ +
        Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) * (Real.sqrt 2 * ‖cosh_‖ * Real.pi) :=
          add_le_add hterm1 hterm2
    _ = (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2) *
          Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) * ‖cosh_‖ := by ring
    _ ≤ _ := by
        have hL : 0 ≤ (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2) *
            Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := by
          positivity
        exact mul_le_mul_of_nonneg_left hcsq hL

/-- **`y`-Lipschitz bound** on `[-Y, Y]`. -/
theorem lipschitz_mordellIntegrandC (σ U Y : ℝ) (hσ : 0 < σ) (u : ℂ) (hu : ‖u‖ ≤ U)
    (y1 y2 : ℝ) (h1 : y1 ∈ Icc (-Y) Y) (h2 : y2 ∈ Icc (-Y) Y) :
    ‖mordellIntegrandC σ u y2 - mordellIntegrandC σ u y1‖ ≤
      ((2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2) *
        Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2))) * ‖y2 - y1‖ := by
  refine Convex.norm_image_sub_le_of_norm_deriv_le (f := fun y : ℝ => mordellIntegrandC σ u y)
    (s := Icc (-Y) Y) (fun y _ => (hasDerivAt_mordellIntegrandC_y σ u y).differentiableAt)
    (fun y hy => ?_) (convex_Icc _ _) h1 h2
  rw [(hasDerivAt_mordellIntegrandC_y σ u y).deriv]
  exact norm_mordellIntegrandY'_le σ U Y hσ u hu y (abs_le.mpr ⟨hy.1, hy.2⟩)

end ThreeTen
end DirichletDivisor
