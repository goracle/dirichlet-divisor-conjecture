module

public import DirichletDivisor.FrequencyLocalized.QuadRaySwap

@[expose] public section

set_option linter.style.whitespace false

/-!
# Infinite ray formula (route (B), brick 3a)

For `m, β > 0`: `V(-m) = -i ∫_{(0,∞)} e^{-2πmt} e^{2πiβt²} dt`, where `V = quadHalfLineValue`.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

theorem rayInt_norm (β m t : ℝ) : ‖rayInt β m t‖ = Real.exp (-(2 * Real.pi * m * t)) := by
  unfold rayInt
  rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
  have e : 2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ) =
      ((2 * Real.pi * (β * t ^ 2) : ℝ) : ℂ) * Complex.I := by push_cast; ring
  rw [e, Complex.norm_exp_ofReal_mul_I, mul_one]

theorem rayInt_integrableOn (β m : ℝ) (hm : 0 < m) :
    IntegrableOn (fun t : ℝ => rayInt β m t) (Set.Ioi 0) := by
  have h1 : IntegrableOn (fun t : ℝ => Real.exp (-(2 * Real.pi * m) * t)) (Set.Ioi 0) :=
    exp_neg_integrableOn_Ioi 0 (by positivity)
  refine h1.mono' ?_ ?_
  · exact (rayInt_continuous β |>.comp (by fun_prop : Continuous fun t : ℝ => (m, t))).aestronglyMeasurable
  · refine Filter.Eventually.of_forall (fun t => ?_)
    rw [rayInt_norm]
    exact le_of_eq (by congr 1; ring)

theorem quadHalfLineValue_neg_eq_ray (m β : ℝ) (hm : 0 < m) (hβ : 0 < β) :
    quadHalfLineValue (-m) β = (-Complex.I) * ∫ t in Set.Ioi (0 : ℝ), rayInt β m t := by
  have hV := quad_half_line_tendsto' (-m) β hβ
  have hI := intervalIntegral_tendsto_integral_Ioi (0 : ℝ) (rayInt_integrableOn β m hm)
    (tendsto_id : Tendsto (fun K : ℝ => K) atTop atTop)
  have h2 : Tendsto (fun K : ℝ => (∫ x in (0 : ℝ)..K, quadPhase (-m) β (x : ℂ)) -
      (-Complex.I) * ∫ t in (0 : ℝ)..K, rayInt β m t) atTop (𝓝 0) := by
    rw [tendsto_zero_iff_norm_tendsto_zero]
    refine squeeze_zero' (g := fun K : ℝ => 1 / (Real.pi * (m + β * K)) +
        2 * K * Real.exp (-(Real.pi * K * m)))
      (Filter.Eventually.of_forall (fun _ => norm_nonneg _)) ?_ ?_
    · filter_upwards [eventually_gt_atTop 0] with K hK
      exact quad_ray_exact_finite m β K hm hβ hK
    · have hA : Tendsto (fun K : ℝ => 1 / (Real.pi * (m + β * K))) atTop (𝓝 0) := by
        have h1 : Tendsto (fun K : ℝ => β * K) atTop atTop :=
          tendsto_id.const_mul_atTop hβ
        have h2 : Tendsto (fun K : ℝ => m + β * K) atTop atTop :=
          tendsto_atTop_add_const_left _ _ h1
        have h3 : Tendsto (fun K : ℝ => Real.pi * (m + β * K)) atTop atTop :=
          h2.const_mul_atTop Real.pi_pos
        have := h3.inv_tendsto_atTop
        refine this.congr (fun K => ?_)
        simp [one_div]
      have hB : Tendsto (fun K : ℝ => 2 * K * Real.exp (-(Real.pi * K * m))) atTop (𝓝 0) := by
        have h := (Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).comp
          (tendsto_id.const_mul_atTop (by positivity : 0 < Real.pi * m))
        have h' := h.const_mul (2 / (Real.pi * m))
        rw [mul_zero] at h'
        refine h'.congr (fun K => ?_)
        simp only [Function.comp, id, pow_one]
        have hpm : Real.pi * m ≠ 0 := by positivity
        have : -(Real.pi * m * K) = -(Real.pi * K * m) := by ring
        rw [this]; field_simp
      simpa using hA.add hB
  have h3 := hV.sub (((tendsto_const_nhds (x := (-Complex.I))).mul hI))
  have h5 := tendsto_nhds_unique h3 (by simpa using h2)
  rw [sub_eq_zero] at h5
  exact h5

end ThreeTen
end DirichletDivisor
