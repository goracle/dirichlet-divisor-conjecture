module

public import DirichletDivisor.FrequencyLocalized.QuadRayExact

@[expose] public section

set_option linter.style.whitespace false

/-!
# Order swap for the ray representation (route (B), brick 2)

After the rotated-ray formula, the half-line Fresnel value inside the `y`-integral is
`-i ∫₀^T e^{-2πm(y)t} e^{2πiβt²} dt`; swapping the order exposes the inner `y`-integral
`∫ y^j e(cy³+ηy) e^{-2π m(y) t} dy`, an Airy-type integral with complex linear coefficient.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Fubini for a jointly continuous integrand over a rectangle. -/
theorem interval_swap_continuous (F : ℝ → ℝ → ℂ) (hF : Continuous (Function.uncurry F))
    (a b c d : ℝ) :
    (∫ y in a..b, ∫ t in c..d, F y t) = ∫ t in c..d, ∫ y in a..b, F y t := by
  have h : IntegrableOn (Function.uncurry F) (Set.uIoc a b ×ˢ Set.uIoc c d) volume := by
    have hc : ContinuousOn (Function.uncurry F) (Set.uIcc a b ×ˢ Set.uIcc c d) := hF.continuousOn
    have hK : IsCompact (Set.uIcc a b ×ˢ Set.uIcc c d) := isCompact_uIcc.prod isCompact_uIcc
    exact (hc.integrableOn_compact hK).mono_set
      (Set.prod_mono Set.uIoc_subset_uIcc Set.uIoc_subset_uIcc)
  exact intervalIntegral_intervalIntegral_swap h

/-- The ray integrand `e^{-2π m t} e^{2πiβt²}`. -/
noncomputable def rayInt (β m t : ℝ) : ℂ :=
  ((Real.exp (-(2 * Real.pi * m * t)) : ℝ) : ℂ) *
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ))

theorem rayInt_continuous (β : ℝ) : Continuous (fun p : ℝ × ℝ => rayInt β p.1 p.2) := by
  unfold rayInt; fun_prop

/-- **Swap.**  For continuous weight `H` and continuous slope function `m`, the `y`-integral of
`H(y)` times the truncated ray integral equals the `t`-integral of `e^{2πiβt²}` times the inner
`y`-integral `∫ H(y) e^{-2π m(y) t} dy`. -/
theorem ray_y_swap (β T a b : ℝ) (H : ℝ → ℂ) (m : ℝ → ℝ) (hH : Continuous H)
    (hm : Continuous m) :
    (∫ y in a..b, H y * ∫ t in (0 : ℝ)..T, rayInt β (m y) t) =
      ∫ t in (0 : ℝ)..T, Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ)) *
        ∫ y in a..b, H y * ((Real.exp (-(2 * Real.pi * m y * t)) : ℝ) : ℂ) := by
  have h1 : ∀ y : ℝ, H y * ∫ t in (0 : ℝ)..T, rayInt β (m y) t =
      ∫ t in (0 : ℝ)..T, H y * rayInt β (m y) t := fun y =>
    (intervalIntegral.integral_const_mul _ _).symm
  simp only [h1]
  rw [interval_swap_continuous (fun y t => H y * rayInt β (m y) t) ?_ a b 0 T]
  · refine intervalIntegral.integral_congr (fun t _ => ?_)
    simp only [rayInt]
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    ring
  · have : Continuous (Function.uncurry fun y t : ℝ => rayInt β (m y) t) :=
      (rayInt_continuous β).comp ((hm.comp continuous_fst).prodMk continuous_snd)
    exact (hH.comp continuous_fst).mul this

end ThreeTen
end DirichletDivisor
