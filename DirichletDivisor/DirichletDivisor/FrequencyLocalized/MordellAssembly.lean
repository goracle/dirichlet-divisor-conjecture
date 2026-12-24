module

public import DirichletDivisor.FrequencyLocalized.MordellPolyApprox
public import DirichletDivisor.FrequencyLocalized.MordellQuadApprox

@[expose] public section

set_option linter.style.whitespace false

/-!
# Assembly: the x-integral of `M₀(a + αx) · quadPhase` against an explicit quadrature polynomial

Combines `mordell_quadTaylor_uniform` (uniform complex-Taylor error of the Riemann-sum polynomial)
with `quadPoly_approx_err_on` (polynomial weights against `quadPhase`).  The polynomial has explicit
coefficients `p_k = (k!)⁻¹ α^k P^{(k)}(a)`, each a finite sum of integrand values.
-/

open MeasureTheory Set Finset

namespace DirichletDivisor
namespace ThreeTen

/-- **Integrated error of the quadrature polynomial.** -/
theorem mordellMomentC_quadPoly_error (σ Y a r w α aa β : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y)
    (hr : 0 < r) (hα : 0 ≤ α) (hw : 0 ≤ w) (hs : α * w < r) (N : ℕ) (hN : 0 < N) (n : ℕ) :
    ‖(∫ x in (0 : ℝ)..w, mordellMomentC σ ((a + α * x : ℝ) : ℂ) * quadPhase aa β (x : ℂ)) -
        quadPolyInner aa β w
          (fun k => ((k.factorial : ℂ))⁻¹ * (α : ℂ) ^ k *
            iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ)) n‖ ≤
      (((∫ y : ℝ, mordellDom 0 σ (|a| + r) y) * (α * w / r) ^ n +
        ((∫ y : ℝ, tailMajor σ (|a| + r) Y y) +
          ((2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2) *
            Real.exp ((Real.pi * (|a| + r)) ^ 2 / (Real.pi * σ / 2))) * (Y - -Y) ^ 2 / (2 * N))) /
        (1 - α * w / r)) * w := by
  have hM : Differentiable ℂ (mordellMomentC σ) :=
    fun z => differentiableAt_mordellMomentC σ hσ z
  have hcont : Continuous (fun x : ℝ => mordellMomentC σ ((a + α * x : ℝ) : ℂ)) :=
    hM.continuous.comp (by fun_prop)
  refine quadPoly_approx_err_on aa β w _ hw _ n (fun x : ℝ => mordellMomentC σ ((a + α * x : ℝ) : ℂ))
    hcont.continuousOn ?_
  intro x hx
  have hαx : 0 ≤ α * x := mul_nonneg hα hx.1
  have hαxw : α * x ≤ α * w := mul_le_mul_of_nonneg_left hx.2 hα
  have hz : ‖((a + α * x : ℝ) : ℂ) - (a : ℂ)‖ ≤ α * w := by
    have : ((a + α * x : ℝ) : ℂ) - (a : ℂ) = ((α * x : ℝ) : ℂ) := by push_cast; ring
    rw [this, Complex.norm_real, Real.norm_of_nonneg hαx]
    exact hαxw
  have h := mordell_quadTaylor_uniform σ Y a r (α * w) hσ hY hr (mul_nonneg hα hw) hs N hN
    ((a + α * x : ℝ) : ℂ) hz n
  have hsum : ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (((a + α * x : ℝ) : ℂ) - (a : ℂ)) ^ k •
      iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ) =
      ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ * (α : ℂ) ^ k *
        iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ) * (x : ℂ) ^ k := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    have : ((a + α * x : ℝ) : ℂ) - (a : ℂ) = (α : ℂ) * (x : ℂ) := by push_cast; ring
    rw [this, smul_eq_mul, smul_eq_mul, mul_pow]
    ring
  rw [hsum] at h
  exact h

end ThreeTen
end DirichletDivisor
