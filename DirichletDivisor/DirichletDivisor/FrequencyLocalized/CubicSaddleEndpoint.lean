module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleAssembly

@[expose] public section

set_option linter.style.whitespace false

/-!
# Endpoint (closing segment) of the saddle contour (Hiary Lemma 5.5; WP C7)

The closing segment of `saddle_ray_decomposition` runs vertically from
`K - iK` up to the real point `K`.  Substituting `w = K(1-t)` turns it into
`i ∫_0^K saddleIntegrand(K - i w) dw`; along it the integrand decays like
`e^{-a w}` with `a = 2πK(2β - 3cK) ≥ 2πβK`.  Its leading terms are computed
exactly from exponential moments (next file).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The vertical integral `∫_0^K f(K - i w) dw`. -/
noncomputable def saddleEndpointInt (i : ℕ) (c β K : ℝ) : ℂ :=
  ∫ w in (0 : ℝ)..K, saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ))

theorem saddle_closing_eq (i : ℕ) (c β R : ℝ) (hR : R ≠ 0) :
    (∫ t in (0 : ℝ)..1,
        saddleIntegrand i c β (((R : ℂ) * uRot) + (t : ℂ) *
          (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))) *
          (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))) =
      Complex.I * saddleEndpointInt i c β (R * (Real.sqrt 2 / 2)) := by
  set K : ℝ := R * (Real.sqrt 2 / 2) with hKdef
  have hs2 : 0 < Real.sqrt 2 / 2 := by positivity
  have hK0 : K ≠ 0 := mul_ne_zero hR hs2.ne'
  have hu : (R : ℂ) * uRot = (K : ℂ) - Complex.I * (K : ℂ) := by
    rw [ray_point_eq R]
    apply Complex.ext <;> simp [hKdef]
  set h : ℝ → ℂ := fun w => saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ)) with hh
  have h1 : (∫ t in (0 : ℝ)..1,
        saddleIntegrand i c β (((R : ℂ) * uRot) + (t : ℂ) *
          (((K : ℝ) : ℂ) - ((R : ℂ) * uRot))) * (((K : ℝ) : ℂ) - ((R : ℂ) * uRot))) =
      ∫ t in (0 : ℝ)..1, h (K * (1 - t)) * (Complex.I * (K : ℂ)) := by
    refine intervalIntegral.integral_congr (fun t _ => ?_)
    have e1 : ((R : ℂ) * uRot + (t : ℂ) * ((K : ℂ) - (R : ℂ) * uRot)) =
        (K : ℂ) - Complex.I * ((K * (1 - t) : ℝ) : ℂ) := by
      rw [hu]
      push_cast
      ring
    have e2 : (K : ℂ) - (R : ℂ) * uRot = Complex.I * (K : ℂ) := by
      rw [hu]
      ring
    rw [e1, e2]
    all_goals rfl
  rw [h1, intervalIntegral.integral_mul_const]
  have h2 : (∫ t in (0 : ℝ)..1, h (K * (1 - t))) = ∫ s in (0 : ℝ)..1, h (K * s) := by
    have := intervalIntegral.integral_comp_sub_left (fun s => h (K * s)) (a := 0) (b := 1) 1
    simpa using this
  have h3 : (∫ s in (0 : ℝ)..1, h (K * s)) = K⁻¹ • ∫ w in (K * 0)..(K * 1), h w :=
    intervalIntegral.integral_comp_mul_left (fun w => h w) hK0
  rw [h2, h3]
  simp only [mul_zero, mul_one, Complex.real_smul]
  unfold saddleEndpointInt
  have hKc : (K : ℂ) ≠ 0 := by exact_mod_cast hK0
  push_cast
  field_simp
  all_goals rfl

end ThreeTen
end DirichletDivisor
