module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleMoments

@[expose] public section

set_option linter.style.whitespace false

/-!
# The zeroth Gaussian moment (Hiary Lemma 5.5; WP C7)

`saddleGaussMoment b T 0 = ∫_0^T e^{-b r²} dr` equals the half Gaussian
integral `√(π/b)/2` up to the tail `∫_T^∞ e^{-b r²} ≤ e^{-bT²}/(2bT)`.
Together with `saddleGaussMoment_rec` (which moves from `G_k` to `G_{k+2}`)
and the closed form for `G_1`, this reduces every moment to the single
constant `√(π/b)`.
-/

open MeasureTheory Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- Tail primitive: `d/dr (-(1/(2bT)) e^{-b r²}) = (r/T) e^{-b r²}`. -/
theorem saddle_tail_hasDerivAt (b T r : ℝ) (hb : 0 < b) (hT : 0 < T) :
    HasDerivAt (fun x : ℝ => -(1 / (2 * b * T)) * Real.exp (-(b * x ^ 2)))
      ((r / T) * Real.exp (-(b * r ^ 2))) r := by
  have h2 : HasDerivAt (fun x : ℝ => -(b * x ^ 2)) (-(b * (2 * r))) r :=
    (((hasDerivAt_pow 2 r).const_mul b).neg).congr_deriv (by norm_num)
  have h3 := (h2.exp).const_mul (-(1 / (2 * b * T)))
  refine h3.congr_deriv ?_
  field_simp
  ring

theorem saddle_tail_tendsto (b T : ℝ) (hb : 0 < b) :
    Tendsto (fun x : ℝ => -(1 / (2 * b * T)) * Real.exp (-(b * x ^ 2)))
      atTop (𝓝 0) := by
  have h1 : Tendsto (fun x : ℝ => -(b * x ^ 2)) atTop atBot := by
    apply tendsto_neg_atTop_atBot.comp
    exact (tendsto_pow_atTop (by norm_num : 2 ≠ 0)).const_mul_atTop hb
  have h2 := Real.tendsto_exp_atBot.comp h1
  simpa using h2.const_mul (-(1 / (2 * b * T)))

/-- The tail of the Gaussian beyond `T`. -/
theorem saddle_tail_le (b T : ℝ) (hb : 0 < b) (hT : 0 < T) :
    ∫ r in Set.Ioi T, Real.exp (-(b * r ^ 2)) ≤
      Real.exp (-(b * T ^ 2)) / (2 * b * T) := by
  set f : ℝ → ℝ := fun x => -(1 / (2 * b * T)) * Real.exp (-(b * x ^ 2)) with hf
  set g : ℝ → ℝ := fun r => (r / T) * Real.exp (-(b * r ^ 2)) with hg
  have hderiv : ∀ x ∈ Set.Ioi T, HasDerivAt f (g x) x :=
    fun x _ => saddle_tail_hasDerivAt b T x hb hT
  have hgnn : ∀ x ∈ Set.Ioi T, 0 ≤ g x := by
    intro x hx
    have hx0 : 0 < x := lt_trans hT hx
    exact mul_nonneg (div_pos hx0 hT).le (Real.exp_pos _).le
  have hcont : ContinuousWithinAt f (Set.Ici T) T :=
    (by fun_prop : Continuous f).continuousWithinAt
  have hint : IntegrableOn g (Set.Ioi T) :=
    integrableOn_Ioi_deriv_of_nonneg hcont hderiv hgnn (saddle_tail_tendsto b T hb)
  have hval : ∫ r in Set.Ioi T, g r = Real.exp (-(b * T ^ 2)) / (2 * b * T) := by
    rw [integral_Ioi_of_hasDerivAt_of_tendsto hcont hderiv hint
      (saddle_tail_tendsto b T hb)]
    simp only [hf]
    field_simp
    ring
  have hgauss : Integrable (fun x : ℝ => Real.exp (-(b * x ^ 2))) := by
    simpa [neg_mul] using integrable_exp_neg_mul_sq hb
  calc
    ∫ r in Set.Ioi T, Real.exp (-(b * r ^ 2))
        ≤ ∫ r in Set.Ioi T, g r := by
          apply setIntegral_mono_on hgauss.integrableOn hint measurableSet_Ioi
          intro x hx
          have hx1 : T < x := hx
          have hxT : 1 ≤ x / T := by
            rw [le_div_iff₀ hT]; linarith
          have hpos := Real.exp_pos (-(b * x ^ 2))
          simp only [hg]
          nlinarith
    _ = _ := hval

/-- **Zeroth Gaussian moment.** -/
theorem saddleGaussMoment_zero_approx (b T : ℝ) (hb : 0 < b) (hT : 0 < T) :
    |saddleGaussMoment b T 0 - Real.sqrt (Real.pi / b) / 2| ≤
      Real.exp (-(b * T ^ 2)) / (2 * b * T) := by
  have hgauss : Integrable (fun x : ℝ => Real.exp (-(b * x ^ 2))) := by
    simpa [neg_mul] using integrable_exp_neg_mul_sq hb
  have hfull : ∫ r in Set.Ioi (0 : ℝ), Real.exp (-(b * r ^ 2)) =
      Real.sqrt (Real.pi / b) / 2 := by
    simpa [neg_mul] using integral_gaussian_Ioi b
  have hsplit : ∫ r in Set.Ioi (0 : ℝ), Real.exp (-(b * r ^ 2)) =
      (∫ r in Set.Ioc (0 : ℝ) T, Real.exp (-(b * r ^ 2))) +
        ∫ r in Set.Ioi T, Real.exp (-(b * r ^ 2)) := by
    rw [← Set.Ioc_union_Ioi_eq_Ioi hT.le]
    exact setIntegral_union
      (Set.disjoint_left.2 (fun x hx hy => (not_le.mpr hy) hx.2))
      measurableSet_Ioi hgauss.integrableOn hgauss.integrableOn
  have hG0 : saddleGaussMoment b T 0 =
      ∫ r in Set.Ioc (0 : ℝ) T, Real.exp (-(b * r ^ 2)) := by
    unfold saddleGaussMoment
    rw [intervalIntegral.integral_of_le hT.le]
    simp
  have htail0 : 0 ≤ ∫ r in Set.Ioi T, Real.exp (-(b * r ^ 2)) :=
    setIntegral_nonneg measurableSet_Ioi (fun x _ => (Real.exp_pos _).le)
  have htail := saddle_tail_le b T hb hT
  rw [hG0, ← hfull, hsplit]
  rw [show (∫ r in Set.Ioc (0 : ℝ) T, Real.exp (-(b * r ^ 2))) -
      ((∫ r in Set.Ioc (0 : ℝ) T, Real.exp (-(b * r ^ 2))) +
        ∫ r in Set.Ioi T, Real.exp (-(b * r ^ 2))) =
      -(∫ r in Set.Ioi T, Real.exp (-(b * r ^ 2))) by ring,
    abs_neg, abs_of_nonneg htail0]
  exact htail

end ThreeTen
end DirichletDivisor
