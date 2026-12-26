module

public import DirichletDivisor.FrequencyLocalized.MordellPolyApproxUnif

@[expose] public section

set_option linter.style.whitespace false

/-!
# σ-uniform bound for the peeled Mordell moment near `u = -1/2` (WP2, edge band)

`M₀(σ,u) = ∫ e^{-πσy²-2πuθy}/cosh(πθy) dy` has a near-pole `2E(σ,u+1/2)` as `u → -1/2`, where
`E(σ,v) = ∫₀^∞ e^{-πσy²-2πvθy} dy`.  The *peeled* integrand removes the `l = 0` Watson term
`2 e^{-πθy}` on `y > 0`:
`1/cosh z - 2e^{-z} = -e^{-2z}/cosh z`, which decays like `e^{-√2πy}`.  We prove, uniformly in
`σ > 0` and for `‖u + 1/2‖ ≤ r < √2/4`, that `‖∫ peeled‖ ≤ 8/(π(√2/2 - 2r))`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Complex

/-- The integrand of `M₀` with the `l = 0` Watson term `2e^{-πθy}` removed on `y > 0`. -/
noncomputable def mordellPeeledIntegrand (σ : ℝ) (u : ℂ) (y : ℝ) : ℂ :=
  mordellNumC σ u y *
    (1 / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) -
      if 0 < y then 2 * Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))) else 0)

/-- The peeled moment. -/
noncomputable def mordellPeeledC (σ : ℝ) (u : ℂ) : ℂ := ∫ y : ℝ, mordellPeeledIntegrand σ u y

theorem re_mordellTheta : mordellTheta.re = Real.sqrt 2 / 2 := by
  rw [mordellTheta_eq]; simp

theorem norm_mordellNumC_eq (σ : ℝ) (u : ℂ) (y : ℝ) :
    ‖mordellNumC σ u y‖ =
      Real.exp (-(Real.pi * σ * y ^ 2) - 2 * Real.pi * y * (u * mordellTheta).re) := by
  unfold mordellNumC
  rw [Complex.norm_exp]
  congr 1
  have : (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
      (-(2 * (Real.pi : ℂ) * u * mordellTheta)) * (y : ℂ)) =
      ((-(Real.pi * σ * y ^ 2) : ℝ) : ℂ) + ((-(2 * Real.pi * y) : ℝ) : ℂ) * (u * mordellTheta) := by
    push_cast; ring
  rw [this, Complex.add_re, Complex.ofReal_re, Complex.re_ofReal_mul]
  ring

/-- Near `-1/2`, `Re(uθ) ≈ -√2/4`. -/
theorem abs_re_mul_theta_add_le (u : ℂ) (r : ℝ) (hu : ‖u + (1 / 2 : ℂ)‖ ≤ r) :
    |(u * mordellTheta).re + Real.sqrt 2 / 4| ≤ r := by
  have h : u * mordellTheta = (-(1 / 2 : ℂ)) * mordellTheta + (u + 1 / 2) * mordellTheta := by ring
  have h1 : ((-(1 / 2 : ℂ)) * mordellTheta).re = -(Real.sqrt 2 / 4) := by
    have : (-(1 / 2 : ℂ)) * mordellTheta = ((-(1 / 2) : ℝ) : ℂ) * mordellTheta := by push_cast; ring
    rw [this, Complex.re_ofReal_mul, re_mordellTheta]; ring
  have h2 : |((u + 1 / 2) * mordellTheta).re| ≤ r :=
    (Complex.abs_re_le_norm _).trans (by rw [norm_mul, norm_mordellTheta_one, mul_one]; exact hu)
  rw [h, Complex.add_re, h1]
  simpa using h2

theorem peel_identity (z : ℂ) (hc : Complex.cosh z ≠ 0) :
    1 / Complex.cosh z - 2 * Complex.exp (-z) = -(Complex.exp (-(2 * z)) / Complex.cosh z) := by
  have hexp : Complex.exp (-(2 * z)) = Complex.exp (-z) ^ 2 := by
    rw [← Complex.exp_nat_mul]; congr 1; push_cast; ring
  have hmul : Complex.exp z * Complex.exp (-z) = 1 := by rw [← Complex.exp_add]; simp
  have key : 2 * Complex.exp (-z) * Complex.cosh z = 1 + Complex.exp (-z) ^ 2 := by
    rw [Complex.cosh]
    linear_combination hmul
  rw [hexp]
  field_simp
  linear_combination -key

theorem norm_peeled_le (σ r : ℝ) (hσ : 0 < σ) (u : ℂ) (hu : ‖u + (1 / 2 : ℂ)‖ ≤ r) (y : ℝ) :
    ‖mordellPeeledIntegrand σ u y‖ ≤
      Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * r)) * |y|) := by
  have hre := abs_re_mul_theta_add_le u r hu
  have hlo := (abs_le.mp hre).1
  have hhi := (abs_le.mp hre).2
  have hpi := Real.pi_pos
  have hc1 := one_le_norm_cosh_mordell y
  unfold mordellPeeledIntegrand
  rw [norm_mul, norm_mordellNumC_eq]
  by_cases hy : 0 < y
  · rw [if_pos hy]
    set z : ℂ := (Real.pi : ℂ) * mordellTheta * (y : ℂ) with hz
    have hcne : Complex.cosh z ≠ 0 := by
      intro h; rw [h, norm_zero] at hc1; linarith
    have hzre : z.re = Real.pi * y * (Real.sqrt 2 / 2) := by
      rw [hz, mordellTheta_eq]; simp; ring
    rw [peel_identity z hcne, norm_neg, norm_div, Complex.norm_exp]
    have h2 : (-(2 * z)).re = -(2 * (Real.pi * y * (Real.sqrt 2 / 2))) := by
      simp [hzre]
    have hq : Real.exp (-(2 * z)).re / ‖Complex.cosh z‖ ≤
        Real.exp (-(2 * (Real.pi * y * (Real.sqrt 2 / 2)))) := by
      rw [h2]; exact div_le_self (Real.exp_pos _).le hc1
    calc _ ≤ Real.exp (-(Real.pi * σ * y ^ 2) - 2 * Real.pi * y * (u * mordellTheta).re) *
            Real.exp (-(2 * (Real.pi * y * (Real.sqrt 2 / 2)))) :=
          mul_le_mul_of_nonneg_left hq (Real.exp_pos _).le
      _ = Real.exp ((-(Real.pi * σ * y ^ 2) - 2 * Real.pi * y * (u * mordellTheta).re) +
            (-(2 * (Real.pi * y * (Real.sqrt 2 / 2))))) := (Real.exp_add _ _).symm
      _ ≤ _ := by
        apply Real.exp_le_exp.mpr
        rw [abs_of_pos hy]
        have h3 : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
        have h4 : -(2 * Real.pi * y * (u * mordellTheta).re) ≤
            2 * Real.pi * y * (Real.sqrt 2 / 4 + r) := by
          have := mul_le_mul_of_nonneg_left (show -(u * mordellTheta).re ≤ Real.sqrt 2 / 4 + r by
            linarith) (show 0 ≤ 2 * Real.pi * y by positivity)
          linarith
        nlinarith
  · rw [if_neg hy, sub_zero]
    have hy' : y ≤ 0 := not_lt.mp hy
    have hq : ‖1 / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ ≤ 1 := by
      rw [norm_div, norm_one]; exact div_le_self zero_le_one hc1
    calc _ ≤ Real.exp (-(Real.pi * σ * y ^ 2) - 2 * Real.pi * y * (u * mordellTheta).re) * 1 :=
          mul_le_mul_of_nonneg_left hq (Real.exp_pos _).le
      _ ≤ _ := by
        rw [mul_one]
        apply Real.exp_le_exp.mpr
        rw [abs_of_nonpos hy']
        have h3 : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
        have h4 : 2 * Real.pi * (-y) * (u * mordellTheta).re ≤
            2 * Real.pi * (-y) * (-(Real.sqrt 2 / 4) + r) := by
          exact mul_le_mul_of_nonneg_left (by linarith) (by nlinarith)
        nlinarith

/-- **σ-uniform bound for the peeled Mordell moment** near `u = -1/2`. -/
theorem norm_mordellPeeledC_le (σ r : ℝ) (hσ : 0 < σ) (hr : 2 * r < Real.sqrt 2 / 2)
    (u : ℂ) (hu : ‖u + (1 / 2 : ℂ)‖ ≤ r) :
    ‖mordellPeeledC σ u‖ ≤ 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r)) := by
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2 - 2 * r) := mul_pos Real.pi_pos (by linarith)
  have hint := tailMajorU_integrable _ 0 hc le_rfl
  have h := integral_tailMajorU _ 0 hc le_rfl
  have hle : ‖mordellPeeledC σ u‖ ≤
      ∫ y, tailMajorU (Real.pi * (Real.sqrt 2 / 2 - 2 * r)) 0 y := by
    unfold mordellPeeledC
    refine norm_integral_le_of_norm_le hint ?_
    filter_upwards [(Set.countable_singleton (0 : ℝ)).ae_notMem MeasureTheory.volume] with y hy
    have hy' : y ∈ tailSet 0 := by
      simp only [tailSet, Set.mem_setOf_eq]
      exact abs_pos.mpr (by simpa using hy)
    unfold tailMajorU
    rw [Set.indicator_of_mem hy']
    have := norm_peeled_le σ r hσ u hu y
    have h4 : (1 : ℝ) ≤ 4 := by norm_num
    nlinarith [Real.exp_pos (-(Real.pi * (Real.sqrt 2 / 2 - 2 * r)) * |y|)]
  rw [h] at hle
  simpa using hle

end ThreeTen
end DirichletDivisor
