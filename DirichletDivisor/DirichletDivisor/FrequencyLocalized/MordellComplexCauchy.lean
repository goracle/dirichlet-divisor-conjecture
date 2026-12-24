module

public import DirichletDivisor.FrequencyLocalized.MordellComplexDisc

@[expose] public section

set_option linter.style.whitespace false

/-!
# The complex-`u` Mordell moment is entire; Cauchy bounds its Taylor coefficients

`u ↦ M₀(σ,u)` is differentiable at every complex `u`: the `u`-derivative of the integrand is
dominated by `mordellDom 1` on a unit disc.  The Cauchy estimate then bounds every iterated
derivative at `a` by the sup over a circle, which is controlled by `norm_mordellMomentC_disc`.
-/

open MeasureTheory Set Metric Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- The integrand of `M₀` (complex `u`). -/
noncomputable def mordellIntegrandC (σ : ℝ) (u : ℂ) (y : ℝ) : ℂ :=
  mordellNumC σ u y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))

/-- The `u`-derivative of the integrand. -/
noncomputable def mordellIntegrandC' (σ : ℝ) (u : ℂ) (y : ℝ) : ℂ :=
  (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * mordellNumC σ u y /
    Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))

theorem hasDerivAt_mordellNumC (σ : ℝ) (y : ℝ) (u : ℂ) :
    HasDerivAt (fun x : ℂ => mordellNumC σ x y)
      ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * mordellNumC σ u y) u := by
  unfold mordellNumC
  have hg : HasDerivAt (fun x : ℂ =>
      -((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 + (-(2 * (Real.pi : ℂ) * x * mordellTheta)) * (y : ℂ))
      (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) u := by
    have h1 : HasDerivAt (fun x : ℂ => (-(2 * (Real.pi : ℂ) * mordellTheta)) * x)
        (-(2 * (Real.pi : ℂ) * mordellTheta)) u := by
      simpa using (hasDerivAt_id u).const_mul (-(2 * (Real.pi : ℂ) * mordellTheta))
    have h2 := (h1.mul_const (y : ℂ)).const_add (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2)
    convert h2 using 1
    · funext x; ring
    · ring
  have := hg.cexp
  convert this using 1
  ring

theorem norm_mordellIntegrandC_le (σ U : ℝ) (hσ : 0 < σ) (u : ℂ) (hu : ‖u‖ ≤ U) (y : ℝ) :
    ‖mordellIntegrandC σ u y‖ ≤ mordellDom 0 σ U y := by
  unfold mordellIntegrandC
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

theorem norm_mordellIntegrandC'_le (σ U : ℝ) (hσ : 0 < σ) (u : ℂ) (hu : ‖u‖ ≤ U) (y : ℝ) :
    ‖mordellIntegrandC' σ u y‖ ≤ mordellDom 1 σ U y := by
  unfold mordellIntegrandC'
  have hc : 1 ≤ ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ :=
    one_le_norm_cosh_mordell y
  rw [norm_div, norm_mul]
  have hk : ‖-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ ≤ 2 * Real.pi * |y| := by
    rw [norm_neg, norm_mul, norm_mul, norm_mul, norm_mordellTheta_one]
    have h2 : ‖(2 : ℂ)‖ = 2 := by norm_num
    have hpi : ‖(Real.pi : ℂ)‖ = Real.pi := by
      rw [Complex.norm_real, Real.norm_of_nonneg Real.pi_pos.le]
    rw [h2, hpi, Complex.norm_real]
    simp
  have hN := norm_mordellNumC_le σ U u hu y
  have e2 : Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) ≤
      Real.exp (-(Real.pi * σ / 2) * y ^ 2) * Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := by
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (exp_gauss_absorb σ U y hσ)
  have hdom : mordellDom 1 σ U y =
      2 * Real.pi * |y| * (Real.exp (-(Real.pi * σ / 2) * y ^ 2) *
        Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2))) := by
    unfold mordellDom
    have hE := Real.exp_pos (-(Real.pi * σ / 2) * y ^ 2)
    simp [abs_mul, abs_of_pos hE, abs_of_pos Real.pi_pos]
    ring
  rw [hdom]
  have hnum : ‖mordellNumC σ u y‖ ≤ Real.exp (-(Real.pi * σ / 2) * y ^ 2) *
      Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := hN.trans e2
  calc ‖-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ * ‖mordellNumC σ u y‖ /
        ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖
      ≤ ‖-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ * ‖mordellNumC σ u y‖ :=
        div_le_self (by positivity) hc
    _ ≤ (2 * Real.pi * |y|) * (Real.exp (-(Real.pi * σ / 2) * y ^ 2) *
        Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2))) :=
        mul_le_mul hk hnum (norm_nonneg _) (by positivity)

/-- **The complex-`u` Mordell moment is differentiable everywhere.** -/
theorem differentiableAt_mordellMomentC (σ : ℝ) (hσ : 0 < σ) (u0 : ℂ) :
    DifferentiableAt ℂ (mordellMomentC σ) u0 := by
  have hmeas : ∀ x : ℂ, Continuous (fun y : ℝ => mordellIntegrandC σ x y) := by
    intro x
    unfold mordellIntegrandC mordellNumC
    refine Continuous.div (by fun_prop) (by fun_prop) (fun y => cosh_mordell_ne_zero y)
  have hmeas' : ∀ x : ℂ, Continuous (fun y : ℝ => mordellIntegrandC' σ x y) := by
    intro x
    unfold mordellIntegrandC' mordellNumC
    refine Continuous.div (by fun_prop) (by fun_prop) (fun y => cosh_mordell_ne_zero y)
  set U : ℝ := ‖u0‖ + 1 with hUdef
  have hU : ∀ x ∈ ball u0 1, ‖x‖ ≤ U := by
    intro x hx
    have := mem_ball.mp hx
    have h := norm_le_norm_add_norm_sub' x u0
    rw [dist_eq_norm] at this
    linarith
  have hd : HasDerivAt (fun x : ℂ => ∫ y : ℝ, mordellIntegrandC σ x y)
      (∫ y : ℝ, mordellIntegrandC' σ u0 y) u0 := by
    refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume)
      (F := fun x y => mordellIntegrandC σ x y) (F' := fun x y => mordellIntegrandC' σ x y)
      (x₀ := u0) (s := ball u0 1) (bound := fun y => mordellDom 1 σ U y)
      (ball_mem_nhds u0 one_pos)
      (Filter.Eventually.of_forall fun x => (hmeas x).aestronglyMeasurable)
      ?_ (hmeas' u0).aestronglyMeasurable ?_ ?_ ?_).2
    · exact (integrable_mordellDom 0 σ U hσ).mono' (hmeas u0).aestronglyMeasurable
        (ae_of_all _ fun y => norm_mordellIntegrandC_le σ U hσ u0
          (by exact (hU u0 (mem_ball_self one_pos))) y)
    · refine ae_of_all _ (fun y x hx => norm_mordellIntegrandC'_le σ U hσ x (hU x hx) y)
    · exact integrable_mordellDom 1 σ U hσ
    · refine ae_of_all _ (fun y x _ => ?_)
      have := (hasDerivAt_mordellNumC σ y x).div_const
        (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))
      unfold mordellIntegrandC mordellIntegrandC'
      exact this
  exact hd.differentiableAt

/-- **Cauchy bound on the Taylor coefficients of `M₀` at `a`.** -/
theorem norm_iteratedDeriv_mordellMomentC_le (σ a r : ℝ) (hσ : 0 < σ) (hr : 0 < r) (n : ℕ) :
    ‖iteratedDeriv n (mordellMomentC σ) (a : ℂ)‖ ≤
      n.factorial * (∫ y : ℝ, mordellDom 0 σ (|a| + r) y) / r ^ n := by
  have hdiff : Differentiable ℂ (mordellMomentC σ) :=
    fun z => differentiableAt_mordellMomentC σ hσ z
  have := Complex.norm_iteratedDeriv_le_of_forall_mem_sphere_norm_le (c := (a : ℂ)) (R := r)
    (C := ∫ y : ℝ, mordellDom 0 σ (|a| + r) y) n hr
    (hdiff.diffContOnCl (s := ball (a : ℂ) r)) ?_
  · exact this
  · intro z hz
    have hz' : ‖z - (a : ℂ)‖ ≤ r := by
      rw [mem_sphere_iff_norm] at hz
      exact hz.le
    exact norm_mordellMomentC_disc σ a r hσ z hz'

end ThreeTen
end DirichletDivisor
