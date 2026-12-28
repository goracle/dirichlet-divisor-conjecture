module

public import DirichletDivisor.FrequencyLocalized.EdgeE0Cheb

@[expose] public section

set_option linter.style.whitespace false

open MeasureTheory Set Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Complex-`s` extension of the singular part `E_σ`: the half-line Gaussian integral. -/
noncomputable def edgeEZ (σ : ℝ) (s : ℂ) : ℂ :=
  2 * mordellTheta * ∫ y in Ioi (0 : ℝ),
    Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 + (-(2 * (Real.pi : ℂ) * s * mordellTheta)) * (y : ℂ))

theorem edgeEZ_real (σ s : ℝ) : edgeEZ σ (s : ℂ) = edgeE σ s := by
  unfold edgeEZ edgeE mordellNum
  congr 2
  ext y
  congr 1
  push_cast
  ring

/-- Pointwise bound. -/
theorem norm_edgeEZ_integrand_le (σ : ℝ) (s : ℂ) (y : ℝ) (hy : 0 ≤ y) :
    ‖Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 + (-(2 * (Real.pi : ℂ) * s * mordellTheta)) * (y : ℂ))‖ ≤
      Real.exp (-(Real.pi * σ) * y ^ 2 + 2 * Real.pi * ‖s‖ * y) := by
  rw [Complex.norm_exp]
  apply Real.exp_le_exp.2
  have h1 : (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2).re = -(Real.pi * σ) * y ^ 2 := by
    simp [pow_two]
  have h2 : ((-(2 * (Real.pi : ℂ) * s * mordellTheta)) * (y : ℂ)).re ≤ 2 * Real.pi * ‖s‖ * y := by
    have : ‖(-(2 * (Real.pi : ℂ) * s * mordellTheta)) * (y : ℂ)‖ = 2 * Real.pi * ‖s‖ * y := by
      rw [norm_mul, norm_neg, norm_mul, norm_mul, norm_mul, norm_mordellTheta_one, Complex.norm_real,
        Complex.norm_real]
      simp [abs_of_pos Real.pi_pos, abs_of_nonneg hy]
    calc _ ≤ ‖(-(2 * (Real.pi : ℂ) * s * mordellTheta)) * (y : ℂ)‖ := Complex.re_le_norm _
      _ = _ := this
  rw [Complex.add_re, h1]
  linarith

/-- The integrand of `edgeEZ`. -/
noncomputable def edgeEZInt (σ : ℝ) (s : ℂ) (y : ℝ) : ℂ :=
  Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 + (-(2 * (Real.pi : ℂ) * s * mordellTheta)) * (y : ℂ))

/-- `s`-derivative of the integrand. -/
noncomputable def edgeEZInt' (σ : ℝ) (s : ℂ) (y : ℝ) : ℂ :=
  (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * edgeEZInt σ s y

theorem hasDerivAt_edgeEZInt (σ : ℝ) (y : ℝ) (s : ℂ) :
    HasDerivAt (fun x : ℂ => edgeEZInt σ x y) (edgeEZInt' σ s y) s := by
  unfold edgeEZInt edgeEZInt'
  have h : HasDerivAt (fun x : ℂ => -((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
      (-(2 * (Real.pi : ℂ) * x * mordellTheta)) * (y : ℂ))
      (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) s := by
    have h1 : HasDerivAt (fun x : ℂ => (-(2 * (Real.pi : ℂ) * x * mordellTheta)) * (y : ℂ))
        (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) s := by
      have := ((hasDerivAt_id s).const_mul (2 * (Real.pi : ℂ))).mul_const mordellTheta
      have := (this.neg).mul_const (y : ℂ)
      convert this using 1
      simp
      ring
    simpa using h1.const_add (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2)
  exact (h.cexp).congr_deriv (by simp only [edgeEZInt]; ring)

theorem norm_edgeEZInt_le (σ : ℝ) (hσ : 0 < σ) (S : ℝ) (s : ℂ) (hs : ‖s‖ ≤ S) (y : ℝ) (hy : 0 ≤ y) :
    ‖edgeEZInt σ s y‖ ≤ Real.exp (2 * Real.pi * S ^ 2 / σ) * Real.exp (-(Real.pi * σ / 2) * y ^ 2) := by
  have h := norm_edgeEZ_integrand_le σ s y hy
  unfold edgeEZInt
  refine h.trans ?_
  rw [← Real.exp_add]
  apply Real.exp_le_exp.2
  have hS : 0 ≤ S := (norm_nonneg _).trans hs
  have hpσ : 0 < Real.pi * σ := mul_pos Real.pi_pos hσ
  have h1 : 2 * Real.pi * ‖s‖ * y ≤ 2 * Real.pi * S * y := by
    have : 0 ≤ 2 * Real.pi * y := by positivity
    nlinarith
  have h2 : 2 * Real.pi * S * y ≤ Real.pi * σ / 2 * y ^ 2 + 2 * Real.pi * S ^ 2 / σ := by
    have : 0 ≤ Real.pi * σ / 2 * (y - 2 * S / σ) ^ 2 := by positivity
    have e : Real.pi * σ / 2 * (y - 2 * S / σ) ^ 2 =
        Real.pi * σ / 2 * y ^ 2 - 2 * Real.pi * S * y + 2 * Real.pi * S ^ 2 / σ := by
      field_simp; ring
    linarith
  nlinarith

theorem continuous_edgeEZInt (σ : ℝ) (s : ℂ) : Continuous (fun y : ℝ => edgeEZInt σ s y) := by
  unfold edgeEZInt; fun_prop

theorem norm_edgeEZInt'_le (σ : ℝ) (hσ : 0 < σ) (S : ℝ) (s : ℂ) (hs : ‖s‖ ≤ S) (y : ℝ) (hy : 0 ≤ y) :
    ‖edgeEZInt' σ s y‖ ≤ 2 * Real.pi * (y * (Real.exp (2 * Real.pi * S ^ 2 / σ) *
      Real.exp (-(Real.pi * σ / 2) * y ^ 2))) := by
  unfold edgeEZInt'
  rw [norm_mul, norm_neg, norm_mul, norm_mul, norm_mordellTheta_one, Complex.norm_real]
  have := norm_edgeEZInt_le σ hσ S s hs y hy
  have hn : ‖(2 : ℂ) * (Real.pi : ℂ)‖ = 2 * Real.pi := by
    rw [norm_mul, Complex.norm_real]; simp [abs_of_pos Real.pi_pos]
  rw [hn, Real.norm_of_nonneg hy]
  calc 2 * Real.pi * 1 * y * ‖edgeEZInt σ s y‖ ≤ 2 * Real.pi * 1 * y * (Real.exp (2 * Real.pi * S ^ 2 / σ) *
      Real.exp (-(Real.pi * σ / 2) * y ^ 2)) :=
        mul_le_mul_of_nonneg_left this (by positivity)
    _ = _ := by ring

theorem differentiable_edgeEZ (σ : ℝ) (hσ : 0 < σ) : Differentiable ℂ (edgeEZ σ) := by
  intro s0
  set S : ℝ := ‖s0‖ + 1 with hS
  have hb : 0 < Real.pi * σ / 2 := by positivity
  have hU : ∀ x ∈ Metric.ball s0 1, ‖x‖ ≤ S := by
    intro x hx
    have := Metric.mem_ball.mp hx
    have h := norm_le_norm_add_norm_sub' x s0
    rw [dist_eq_norm] at this
    linarith
  have hi0 : IntegrableOn (fun y : ℝ => Real.exp (2 * Real.pi * S ^ 2 / σ) *
      Real.exp (-(Real.pi * σ / 2) * y ^ 2)) (Ioi 0) := by
    have : IntegrableOn _ (Ioi (0:ℝ)) := (integrableOn_pow_gauss (Real.pi * σ / 2) hb 0).const_mul (Real.exp (2 * Real.pi * S ^ 2 / σ))
    refine IntegrableOn.congr_fun this (fun y _ => ?_) measurableSet_Ioi
    simp only [pow_zero, one_mul, neg_mul]
  have hi1 : IntegrableOn (fun y : ℝ => 2 * Real.pi * (y * (Real.exp (2 * Real.pi * S ^ 2 / σ) *
      Real.exp (-(Real.pi * σ / 2) * y ^ 2)))) (Ioi 0) := by
    have : IntegrableOn _ (Ioi (0:ℝ)) := ((integrableOn_pow_gauss (Real.pi * σ / 2) hb 1).const_mul
      (2 * Real.pi * Real.exp (2 * Real.pi * S ^ 2 / σ)))
    refine IntegrableOn.congr_fun this (fun y _ => ?_) measurableSet_Ioi
    simp only [pow_one, neg_mul]; ring
  have hd : HasDerivAt (fun x : ℂ => ∫ y in Ioi (0 : ℝ), edgeEZInt σ x y)
      (∫ y in Ioi (0 : ℝ), edgeEZInt' σ s0 y) s0 := by
    refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume.restrict (Ioi (0 : ℝ)))
      (F := fun x y => edgeEZInt σ x y) (F' := fun x y => edgeEZInt' σ x y)
      (x₀ := s0) (s := Metric.ball s0 1)
      (bound := fun y => 2 * Real.pi * (y * (Real.exp (2 * Real.pi * S ^ 2 / σ) *
        Real.exp (-(Real.pi * σ / 2) * y ^ 2))))
      (Metric.ball_mem_nhds s0 one_pos)
      (Filter.Eventually.of_forall fun x => (continuous_edgeEZInt σ x).aestronglyMeasurable)
      ?_ ?_ ?_ hi1 ?_).2
    · refine hi0.mono' (continuous_edgeEZInt σ s0).aestronglyMeasurable
        ((ae_restrict_iff' measurableSet_Ioi).2 (ae_of_all _ fun y hy =>
          norm_edgeEZInt_le σ hσ S s0 (hU s0 (Metric.mem_ball_self one_pos)) y (le_of_lt hy)))
    · unfold edgeEZInt'
      exact (Continuous.mul (by fun_prop) (continuous_edgeEZInt σ s0)).aestronglyMeasurable
    · exact (ae_restrict_iff' measurableSet_Ioi).2 (ae_of_all _ fun y hy x hx =>
        norm_edgeEZInt'_le σ hσ S x (hU x hx) y (le_of_lt hy))
    · exact ae_of_all _ fun y x _ => hasDerivAt_edgeEZInt σ y x
  exact (hd.const_mul (2 * mordellTheta)).differentiableAt

/-- Bound for `edgeEZ` on a disc. -/
theorem norm_edgeEZ_le (σ : ℝ) (hσ : 0 < σ) (S : ℝ) (s : ℂ) (hs : ‖s‖ ≤ S) :
    ‖edgeEZ σ s‖ ≤ 2 * (Real.exp (2 * Real.pi * S ^ 2 / σ) * (Real.sqrt (2 / σ) / 2)) := by
  have hb : 0 < Real.pi * σ / 2 := by positivity
  unfold edgeEZ
  rw [norm_mul]
  have hth : ‖2 * mordellTheta‖ = 2 := by rw [norm_mul, norm_mordellTheta_one]; simp
  rw [hth]
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  have hg : ∫ y in Ioi (0 : ℝ), Real.exp (-(Real.pi * σ / 2) * y ^ 2) = Real.sqrt (2 / σ) / 2 := by
    have h := integral_gaussian_Ioi (Real.pi * σ / 2)
    simp only [neg_mul] at h ⊢
    rw [h]
    congr 2
    field_simp
  have hint : IntegrableOn (fun y : ℝ => Real.exp (-(Real.pi * σ / 2) * y ^ 2)) (Ioi 0) := by
    have := integrableOn_pow_gauss (Real.pi * σ / 2) hb 0
    refine this.congr_fun (fun y _ => ?_) measurableSet_Ioi
    simp only [pow_zero, one_mul, neg_mul]
  calc ‖∫ y in Ioi (0 : ℝ), edgeEZInt σ s y‖ ≤ ∫ y in Ioi (0 : ℝ), Real.exp (2 * Real.pi * S ^ 2 / σ) *
        Real.exp (-(Real.pi * σ / 2) * y ^ 2) := by
        refine norm_integral_le_of_norm_le (hint.const_mul _) ?_
        exact (ae_restrict_iff' measurableSet_Ioi).2 (ae_of_all _ fun y hy =>
          norm_edgeEZInt_le σ hσ S s hs y (le_of_lt hy))
    _ = _ := by rw [integral_const_mul, hg]

/-- **Decaying-exponential bound** when `Re(sθ) ≥ κ > 0`: no `σ`-dependence. -/
theorem norm_edgeEZ_le_re (σ : ℝ) (hσ : 0 < σ) (s : ℂ) (κ : ℝ) (hκ : 0 < κ) (hs : κ ≤ (s * mordellTheta).re) :
    ‖edgeEZ σ s‖ ≤ 2 * (1 / (2 * Real.pi * κ)) := by
  unfold edgeEZ
  rw [norm_mul]
  have hth : ‖2 * mordellTheta‖ = 2 := by rw [norm_mul, norm_mordellTheta_one]; simp
  rw [hth]
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  have hc : 0 < 2 * Real.pi * κ := by positivity
  have hint : IntegrableOn (fun y : ℝ => Real.exp (-(2 * Real.pi * κ) * y)) (Ioi 0) :=
    integrableOn_exp_mul_Ioi (by linarith) 0
  calc ‖∫ y in Ioi (0 : ℝ), edgeEZInt σ s y‖ ≤ ∫ y in Ioi (0 : ℝ), Real.exp (-(2 * Real.pi * κ) * y) := by
        refine norm_integral_le_of_norm_le hint ?_
        refine (ae_restrict_iff' measurableSet_Ioi).2 (ae_of_all _ fun y hy => ?_)
        have hy0 : 0 ≤ y := le_of_lt hy
        unfold edgeEZInt
        rw [Complex.norm_exp]
        apply Real.exp_le_exp.2
        have h1 : (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2).re = -(Real.pi * σ) * y ^ 2 := by
          simp [pow_two]
        have h2 : ((-(2 * (Real.pi : ℂ) * s * mordellTheta)) * (y : ℂ)).re = -(2 * Real.pi * (s * mordellTheta).re) * y := by
          simp [mul_assoc]
          ring
        rw [Complex.add_re, h1, h2]
        have hpσ : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
        have : 2 * Real.pi * κ * y ≤ 2 * Real.pi * (s * mordellTheta).re * y := by
          have : 0 ≤ 2 * Real.pi * y := by positivity
          nlinarith
        nlinarith
    _ = 1 / (2 * Real.pi * κ) := by
        have := integral_exp_mul_Ioi (a := -(2 * Real.pi * κ)) (by linarith) 0
        simp only [mul_zero, Real.exp_zero] at this
        rw [this]
        field_simp

end ThreeTen
end DirichletDivisor
