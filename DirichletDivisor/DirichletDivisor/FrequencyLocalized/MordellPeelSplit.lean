module

public import DirichletDivisor.FrequencyLocalized.MordellPeeledQuad

@[expose] public section

set_option linter.style.whitespace false

/-!
# `M₀ = peeled + 2E` (WP2 edge band, item (a))

The Watson `l = 0` term near `u = -1/2`: the half-line Gaussian-type integral
`E(σ,u) = ∫_{y>0} num(σ,u,y) e^{-πθy} dy` is the singular part; the peeled moment is the smooth
remainder (already Taylor-bounded in `MordellPeeledTaylorX`).
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Complex

/-- The singular half-line piece `E(σ,u) = ∫_{y>0} num · e^{-πθy}`. -/
noncomputable def mordellHalfE (σ : ℝ) (u : ℂ) : ℂ :=
  ∫ y : ℝ, if 0 < y then mordellNumC σ u y * Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ)))
    else 0

theorem mordellIntegrandC_eq_peeled_add (σ : ℝ) (u : ℂ) (y : ℝ) :
    mordellIntegrandC σ u y = mordellPeeledIntegrand σ u y +
      2 * (if 0 < y then mordellNumC σ u y *
        Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))) else 0) := by
  unfold mordellIntegrandC mordellPeeledIntegrand
  by_cases h : 0 < y <;> simp [h] <;> ring

theorem integrable_mordellHalfE_integrand (σ r : ℝ) (hσ : 0 < σ) (hr : 2 * r < Real.sqrt 2 / 2)
    (u : ℂ) (hu : ‖u + (1 / 2 : ℂ)‖ ≤ r) :
    Integrable (fun y : ℝ => if 0 < y then mordellNumC σ u y *
        Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))) else 0) := by
  have h1 : Integrable (fun y : ℝ => mordellIntegrandC σ u y) :=
    integrable_mordellIntegrandC σ (‖u‖) hσ u le_rfl
  have h2 := integrable_mordellPeeledIntegrand σ r hσ hr u hu
  have h3 := (h1.sub h2).const_mul ((1 / 2 : ℂ))
  refine h3.congr (ae_of_all _ fun y => ?_)
  simp only [Pi.sub_apply]
  rw [mordellIntegrandC_eq_peeled_add σ u y]
  ring

/-- **`M₀ = peeled + 2E`** for `u` near `-1/2`. -/
theorem mordellMomentC_eq_peeled_add (σ r : ℝ) (hσ : 0 < σ) (hr : 2 * r < Real.sqrt 2 / 2)
    (u : ℂ) (hu : ‖u + (1 / 2 : ℂ)‖ ≤ r) :
    mordellMomentC σ u = mordellPeeledC σ u + 2 * mordellHalfE σ u := by
  have h2 := integrable_mordellPeeledIntegrand σ r hσ hr u hu
  have h3 := (integrable_mordellHalfE_integrand σ r hσ hr u hu).const_mul (2 : ℂ)
  unfold mordellMomentC mordellPeeledC mordellHalfE
  rw [← integral_const_mul, ← integral_add h2 h3]
  refine integral_congr_ae (ae_of_all _ fun y => ?_)
  exact mordellIntegrandC_eq_peeled_add σ u y

/-- **Evenness of the moment**: `M₀(σ,-u) = M₀(σ,u)` (substitute `y ↦ -y`), so the edge `u → +1/2`
reduces to `u → -1/2`. -/
theorem mordellMomentC_neg (σ : ℝ) (u : ℂ) : mordellMomentC σ (-u) = mordellMomentC σ u := by
  unfold mordellMomentC
  rw [← integral_neg_eq_self (fun y : ℝ => mordellNumC σ u y /
    Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))) volume]
  refine integral_congr_ae (ae_of_all _ fun y => ?_)
  simp only [mordellNumC, Complex.ofReal_neg, Complex.cosh_neg, mul_neg, neg_mul, neg_neg]
  ring_nf

end ThreeTen
end DirichletDivisor
