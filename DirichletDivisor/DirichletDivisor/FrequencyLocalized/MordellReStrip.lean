module

public import DirichletDivisor.FrequencyLocalized.MordellPolyApproxUnif

@[expose] public section

set_option linter.style.whitespace false

/-!
# Strip version of the σ-uniform Mordell bounds

Only `Re(uθ)` matters: `|exp(-2πuθ y)| = exp(-2π Re(uθ) y)`.  So the uniform bounds hold whenever
`|Re(uθ)| ≤ R` with `2R < √2/2`.  For `u = a + s t` this gives the radius `|a|/√2 + s‖t‖` instead of
`|a| + s‖t‖`, i.e. all real centres `|a| < 1/2` (not only `|a| < √2/4`).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem norm_mordellNumC_le_re (σ R : ℝ) (u : ℂ) (hu : |(u * mordellTheta).re| ≤ R) (y : ℝ) :
    ‖mordellNumC σ u y‖ ≤ Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * R * |y|) := by
  unfold mordellNumC
  rw [Complex.norm_exp]
  apply Real.exp_le_exp.mpr
  have hre : (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
      (-(2 * (Real.pi : ℂ) * u * mordellTheta)) * (y : ℂ)).re =
      -(Real.pi * σ * y ^ 2) - 2 * Real.pi * y * (u * mordellTheta).re := by
    have e : (-(2 * (Real.pi : ℂ) * u * mordellTheta)) =
        -((2 * Real.pi : ℝ) : ℂ) * (u * mordellTheta) := by push_cast; ring
    rw [e]
    simp [Complex.add_re, Complex.mul_re, Complex.neg_re, Complex.neg_im, Complex.mul_im,
      pow_two]
    ring
  rw [hre]
  have h1 : -(2 * Real.pi * y * (u * mordellTheta).re) ≤ 2 * Real.pi * R * |y| := by
    have : |2 * Real.pi * y * (u * mordellTheta).re| ≤ 2 * Real.pi * R * |y| := by
      rw [abs_mul, abs_mul, abs_mul, abs_of_pos (by positivity : (0:ℝ) < 2),
        abs_of_pos Real.pi_pos]
      nlinarith [mul_le_mul_of_nonneg_left hu (by positivity : 0 ≤ 2 * Real.pi * |y|)]
    linarith [neg_abs_le (2 * Real.pi * y * (u * mordellTheta).re)]
  linarith

theorem norm_mordellIntegrandC_re (σ R : ℝ) (hσ : 0 < σ) (u : ℂ)
    (hu : |(u * mordellTheta).re| ≤ R) (y : ℝ) :
    ‖mordellIntegrandC σ u y‖ ≤ 4 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * R)) * |y|) := by
  unfold mordellIntegrandC
  rw [norm_div]
  have h1 := norm_mordellNumC_le_re σ R u hu y
  have h2 := exp_div_four_le_norm_cosh y
  have hp : 0 < Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) := Real.exp_pos _
  have hcpos : 0 < ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
    have := one_le_norm_cosh_mordell y; linarith
  have h3 : Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * R * |y|) ≤
      Real.exp (2 * Real.pi * R * |y|) := by
    apply Real.exp_le_exp.mpr
    have : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
    linarith
  rw [div_le_iff₀ hcpos]
  have hid : Real.exp (2 * Real.pi * R * |y|) =
      Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * R)) * |y|) *
        Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) := by
    rw [← Real.exp_add]; congr 1; ring
  have hE := Real.exp_pos (-(Real.pi * (Real.sqrt 2 / 2 - 2 * R)) * |y|)
  calc ‖mordellNumC σ u y‖ ≤ Real.exp (2 * Real.pi * R * |y|) := h1.trans h3
    _ = Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * R)) * |y|) *
          Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) := hid
    _ ≤ Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * R)) * |y|) *
          (4 * ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖) := by
        apply mul_le_mul_of_nonneg_left _ hE.le
        linarith
    _ = 4 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * R)) * |y|) *
          ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by ring

theorem norm_mordellMomentC_le_re (σ R : ℝ) (hσ : 0 < σ) (hR : 2 * R < Real.sqrt 2 / 2)
    (u : ℂ) (hu : |(u * mordellTheta).re| ≤ R) :
    ‖mordellMomentC σ u‖ ≤ 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * R)) := by
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2 - 2 * R) := mul_pos Real.pi_pos (by linarith)
  have hint := tailMajorU_integrable _ 0 hc le_rfl
  have h := integral_tailMajorU _ 0 hc le_rfl
  have hle : ‖mordellMomentC σ u‖ ≤ ∫ y, tailMajorU (Real.pi * (Real.sqrt 2 / 2 - 2 * R)) 0 y := by
    unfold mordellMomentC
    refine MeasureTheory.norm_integral_le_of_norm_le hint ?_
    filter_upwards [(Set.countable_singleton (0 : ℝ)).ae_notMem MeasureTheory.volume] with y hy
    have hy' : y ∈ tailSet 0 := by
      simp only [tailSet, Set.mem_setOf_eq]
      exact abs_pos.mpr (by simpa using hy)
    unfold tailMajorU
    rw [Set.indicator_of_mem hy']
    exact norm_mordellIntegrandC_re σ R hσ u hu y
  rw [h] at hle
  simpa using hle

/-- Strip radius for `u = a + s t`, `‖t‖ ≤ T`: `|Re(uθ)| ≤ |a|/√2 + s T`. -/
theorem abs_re_mul_theta_le (a s T : ℝ) (hs : 0 ≤ s) (t : ℂ) (ht : ‖t‖ ≤ T) :
    |(((a : ℂ) + (s : ℂ) * t) * mordellTheta).re| ≤ |a| * (Real.sqrt 2 / 2) + s * T := by
  have e : ((a : ℂ) + (s : ℂ) * t) * mordellTheta = (a : ℂ) * mordellTheta +
      (s : ℂ) * (t * mordellTheta) := by ring
  rw [e, Complex.add_re]
  have h1 : ((a : ℂ) * mordellTheta).re = a * (Real.sqrt 2 / 2) := by
    rw [mordellTheta_eq]
    simp [Complex.mul_re]
  have h2 : |((s : ℂ) * (t * mordellTheta)).re| ≤ s * T := by
    refine (Complex.abs_re_le_norm _).trans ?_
    rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hs, norm_mul, norm_mordellTheta_one,
      mul_one]
    exact mul_le_mul_of_nonneg_left ht hs
  rw [h1]
  have h3 : |a * (Real.sqrt 2 / 2)| = |a| * (Real.sqrt 2 / 2) := by
    rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < Real.sqrt 2 / 2)]
  calc |a * (Real.sqrt 2 / 2) + ((s : ℂ) * (t * mordellTheta)).re|
      ≤ |a * (Real.sqrt 2 / 2)| + |((s : ℂ) * (t * mordellTheta)).re| := abs_add_le _ _
    _ ≤ _ := by rw [h3]; linarith

end ThreeTen
end DirichletDivisor
