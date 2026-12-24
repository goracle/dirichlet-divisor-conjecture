module

public import DirichletDivisor.FrequencyLocalized.MordellComplexCauchy

@[expose] public section

set_option linter.style.whitespace false

/-!
# Truncation of the Mordell moment: an exponentially small tail, uniformly on a disc

Let `S_Y = {|y| > Y}` and `tail_Y(u) = ∫_{S_Y} e^{-πσy²-2πuθy}/cosh(πθy) dy`.  Then
`M₀(u) = (integral over |y| ≤ Y) + tail_Y(u)`, and the tail is entire in `u`.  Cauchy's estimate
bounds its Taylor coefficients at `a` by `n! · T / rⁿ`, where
`T = e^{-πσY²/4} · ∫ e^{-πσy²/4} · e^{(π(|a|+r))²/(πσ/2)}` is exponentially small in `Y²`.
So the Taylor coefficients of `M₀` are approximated by those of the finite-interval integral with
an explicit exponentially small error.
-/

open MeasureTheory Set Metric Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- The tail set `{y : |y| > Y}`. -/
def tailSet (Y : ℝ) : Set ℝ := {y : ℝ | Y < |y|}

/-- The tail integral of the Mordell moment, for complex `u`. -/
noncomputable def mordellTailC (σ Y : ℝ) (u : ℂ) : ℂ :=
  ∫ y : ℝ, (tailSet Y).indicator (fun y => mordellIntegrandC σ u y) y

theorem mordellDom0_eq (σ R y : ℝ) :
    mordellDom 0 σ R y = Real.exp (-(Real.pi * σ / 2) * y ^ 2) *
      Real.exp ((Real.pi * R) ^ 2 / (Real.pi * σ / 2)) := by
  unfold mordellDom
  have hE := Real.exp_pos (-(Real.pi * σ / 2) * y ^ 2)
  simp [abs_mul, abs_of_pos hE]

/-- The Gaussian majorant of the tail, with the tail width `Y`. -/
noncomputable def tailMajor (σ R Y : ℝ) (y : ℝ) : ℝ :=
  Real.exp (-(Real.pi * σ / 4) * Y ^ 2) *
    (Real.exp ((Real.pi * R) ^ 2 / (Real.pi * σ / 2)) * Real.exp (-(Real.pi * σ / 4) * y ^ 2))

theorem tailMajor_integrable (σ R Y : ℝ) (hσ : 0 < σ) :
    Integrable (tailMajor σ R Y) := by
  have hb : 0 < Real.pi * σ / 4 := by positivity
  have h := (integrable_exp_neg_mul_sq hb).const_mul
    (Real.exp ((Real.pi * R) ^ 2 / (Real.pi * σ / 2)))
  have h2 := h.const_mul (Real.exp (-(Real.pi * σ / 4) * Y ^ 2))
  refine h2.congr (ae_of_all _ fun y => ?_)
  simp only [tailMajor]

theorem norm_tail_integrand_le (σ R Y : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (u : ℂ) (hu : ‖u‖ ≤ R)
    (y : ℝ) :
    ‖(tailSet Y).indicator (fun y => mordellIntegrandC σ u y) y‖ ≤ tailMajor σ R Y y := by
  by_cases hy : y ∈ tailSet Y
  · rw [Set.indicator_of_mem hy]
    have h1 := norm_mordellIntegrandC_le σ R hσ u hu y
    rw [mordellDom0_eq] at h1
    have hyY : Y ^ 2 ≤ y ^ 2 := by
      have : Y < |y| := hy
      have h0 : 0 ≤ |y| := abs_nonneg y
      have : Y ^ 2 < |y| ^ 2 := by nlinarith
      rw [sq_abs] at this
      exact this.le
    have hexp : Real.exp (-(Real.pi * σ / 2) * y ^ 2) ≤
        Real.exp (-(Real.pi * σ / 4) * Y ^ 2) * Real.exp (-(Real.pi * σ / 4) * y ^ 2) := by
      rw [← Real.exp_add]
      apply Real.exp_le_exp.mpr
      have hpos : 0 ≤ Real.pi * σ / 4 := by positivity
      nlinarith [mul_le_mul_of_nonneg_left hyY hpos]
    unfold tailMajor
    calc ‖mordellIntegrandC σ u y‖ ≤ Real.exp (-(Real.pi * σ / 2) * y ^ 2) *
          Real.exp ((Real.pi * R) ^ 2 / (Real.pi * σ / 2)) := h1
      _ ≤ _ := by
        have hc := Real.exp_pos ((Real.pi * R) ^ 2 / (Real.pi * σ / 2))
        nlinarith [mul_le_mul_of_nonneg_right hexp hc.le]
  · rw [Set.indicator_of_notMem hy, norm_zero]
    unfold tailMajor
    have := Real.exp_pos (-(Real.pi * σ / 4) * Y ^ 2)
    have := Real.exp_pos ((Real.pi * R) ^ 2 / (Real.pi * σ / 2))
    have := Real.exp_pos (-(Real.pi * σ / 4) * y ^ 2)
    positivity

/-- The tail is entire in `u`. -/
theorem differentiableAt_mordellTailC (σ Y : ℝ) (hσ : 0 < σ) (u0 : ℂ) :
    DifferentiableAt ℂ (mordellTailC σ Y) u0 := by
  have hS : MeasurableSet (tailSet Y) :=
    measurableSet_lt measurable_const continuous_abs.measurable
  have hmeas : ∀ x : ℂ, AEStronglyMeasurable
      (fun y : ℝ => (tailSet Y).indicator (fun y => mordellIntegrandC σ x y) y) volume := by
    intro x
    have hc : Continuous (fun y : ℝ => mordellIntegrandC σ x y) := by
      unfold mordellIntegrandC mordellNumC
      exact Continuous.div (by fun_prop) (by fun_prop) (fun y => cosh_mordell_ne_zero y)
    exact (hc.aestronglyMeasurable).indicator hS
  have hmeas' : ∀ x : ℂ, AEStronglyMeasurable
      (fun y : ℝ => (tailSet Y).indicator (fun y => mordellIntegrandC' σ x y) y) volume := by
    intro x
    have hc : Continuous (fun y : ℝ => mordellIntegrandC' σ x y) := by
      unfold mordellIntegrandC' mordellNumC
      exact Continuous.div (by fun_prop) (by fun_prop) (fun y => cosh_mordell_ne_zero y)
    exact (hc.aestronglyMeasurable).indicator hS
  set U : ℝ := ‖u0‖ + 1 with hUdef
  have hU : ∀ x ∈ ball u0 1, ‖x‖ ≤ U := by
    intro x hx
    have := mem_ball.mp hx
    have h := norm_le_norm_add_norm_sub' x u0
    rw [dist_eq_norm] at this
    linarith
  have hd : HasDerivAt (fun x : ℂ => ∫ y : ℝ, (tailSet Y).indicator (fun y => mordellIntegrandC σ x y) y)
      (∫ y : ℝ, (tailSet Y).indicator (fun y => mordellIntegrandC' σ u0 y) y) u0 := by
    refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume)
      (F := fun x y => (tailSet Y).indicator (fun y => mordellIntegrandC σ x y) y)
      (F' := fun x y => (tailSet Y).indicator (fun y => mordellIntegrandC' σ x y) y)
      (x₀ := u0) (s := ball u0 1) (bound := fun y => mordellDom 1 σ U y)
      (ball_mem_nhds u0 one_pos)
      (Filter.Eventually.of_forall fun x => hmeas x)
      ?_ (hmeas' u0) ?_ ?_ ?_).2
    · refine (integrable_mordellDom 0 σ U hσ).mono' (hmeas u0) (ae_of_all _ fun y => ?_)
      refine le_trans (norm_indicator_le_norm_self _ _) ?_
      exact norm_mordellIntegrandC_le σ U hσ u0 (hU u0 (mem_ball_self one_pos)) y
    · refine ae_of_all _ (fun y x hx => ?_)
      refine le_trans (norm_indicator_le_norm_self _ _) ?_
      exact norm_mordellIntegrandC'_le σ U hσ x (hU x hx) y
    · exact integrable_mordellDom 1 σ U hσ
    · refine ae_of_all _ (fun y x _ => ?_)
      by_cases hy : y ∈ tailSet Y
      · simp only [Set.indicator_of_mem hy]
        have := (hasDerivAt_mordellNumC σ y x).div_const
          (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))
        unfold mordellIntegrandC mordellIntegrandC'
        exact this
      · simp only [Set.indicator_of_notMem hy]
        exact hasDerivAt_const _ _
  exact hd.differentiableAt

/-- **Cauchy bound on the Taylor coefficients of the tail at `a`.** -/
theorem norm_iteratedDeriv_mordellTailC_le (σ Y a r : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (hr : 0 < r)
    (n : ℕ) :
    ‖iteratedDeriv n (mordellTailC σ Y) (a : ℂ)‖ ≤
      n.factorial * (∫ y : ℝ, tailMajor σ (|a| + r) Y y) / r ^ n := by
  have hdiff : Differentiable ℂ (mordellTailC σ Y) :=
    fun z => differentiableAt_mordellTailC σ Y hσ z
  have := Complex.norm_iteratedDeriv_le_of_forall_mem_sphere_norm_le (c := (a : ℂ)) (R := r)
    (C := ∫ y : ℝ, tailMajor σ (|a| + r) Y y) n hr
    (hdiff.diffContOnCl (s := ball (a : ℂ) r)) ?_
  · exact this
  · intro z hz
    have hz' : ‖z - (a : ℂ)‖ ≤ r := by
      rw [mem_sphere_iff_norm] at hz
      exact hz.le
    have hzu : ‖z‖ ≤ |a| + r := by
      calc ‖z‖ = ‖(z - (a : ℂ)) + (a : ℂ)‖ := by ring_nf
        _ ≤ ‖z - (a : ℂ)‖ + ‖(a : ℂ)‖ := norm_add_le _ _
        _ ≤ r + |a| := by rw [Complex.norm_real, Real.norm_eq_abs]; linarith
        _ = |a| + r := by ring
    unfold mordellTailC
    refine (norm_integral_le_of_norm_le (tailMajor_integrable σ (|a| + r) Y hσ)
      (ae_of_all _ fun y => norm_tail_integrand_le σ (|a| + r) Y hσ hY z hzu y))

end ThreeTen
end DirichletDivisor
