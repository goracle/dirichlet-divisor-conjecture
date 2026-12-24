module

public import DirichletDivisor.ChebCoeff
public import DirichletDivisor.FrequencyLocalized.MordellAssemblyUnif

@[expose] public section

set_option linter.style.whitespace false

/-!
# Chebyshev (Bernstein-ellipse) polynomial for the Mordell moment

Reuses the repository's `chebyshev_poly_approx`: the entire function `t ↦ M₀(a + s t)` is bounded by
`8/c` on the Bernstein ellipse around `[0,1]` (where `|t| ≤ 9/8`), so a degree-`D` Chebyshev truncation
approximates it within `2M·2^{-D}` on `[0,1]` with monomial `ℓ¹` norm `≤ 3M(Λ/2)^D`.  No Taylor
coefficients, no quadrature rule: only values of `M₀`, which `mordellKApprox` supplies at log cost.
-/

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem norm_filledE2_le {t : ℂ} (ht : t ∈ filledE2) : ‖t‖ ≤ 9 / 8 := by
  obtain ⟨z, hz1, hz2, rfl⟩ := ht
  unfold jouk01
  have hz0 : 0 < ‖z‖ := lt_of_lt_of_le (by norm_num) hz1
  have hinv : ‖z⁻¹‖ = ‖z‖⁻¹ := norm_inv z
  have hs : ‖z‖ + ‖z‖⁻¹ ≤ 5 / 2 := by
    have : ‖z‖ * ‖z‖⁻¹ = 1 := mul_inv_cancel₀ hz0.ne'
    have h1 : (‖z‖ - 1 / 2) * (‖z‖ - 2) ≤ 0 := by nlinarith
    have h2 : ‖z‖ ^ 2 + 1 ≤ 5 / 2 * ‖z‖ := by nlinarith
    have : ‖z‖ + ‖z‖⁻¹ = (‖z‖ ^ 2 + 1) / ‖z‖ := by field_simp
    rw [this, div_le_iff₀ hz0]; linarith
  calc ‖(1 / 2 : ℂ) + (z + z⁻¹) / 4‖ ≤ ‖(1 / 2 : ℂ)‖ + ‖(z + z⁻¹) / 4‖ := norm_add_le _ _
    _ ≤ 1 / 2 + (‖z‖ + ‖z⁻¹‖) / 4 := by
        gcongr
        · simp
        · rw [norm_div]
          have h4 : ‖(4 : ℂ)‖ = 4 := by simpa using Complex.norm_natCast 4
          rw [h4]
          gcongr
          exact norm_add_le _ _
    _ ≤ 9 / 8 := by rw [hinv]; linarith

/-- **Chebyshev polynomial for `M₀(a + αx)`, integrated against `quadPhase`.** -/
theorem mordellMomentC_cheb_quadPoly (σ a w α aa β : ℝ) (D : ℕ) (hσ : 0 < σ) (hα : 0 ≤ α)
    (hw : 0 < w) (hU : 2 * (|a| + 9 / 8 * (α * w)) < Real.sqrt 2 / 2) :
    ∃ P : ℂ[X], (∀ n, l1 n P ≤ 3 * (8 / mordellDecayRate (|a| + 9 / 8 * (α * w))) *
        (lam / 2) ^ D) ∧
      ‖(∫ x in (0 : ℝ)..w, mordellMomentC σ ((a + α * x : ℝ) : ℂ) * quadPhase aa β (x : ℂ)) -
          quadPolyInner aa β w (fun r => P.coeff r / (w : ℂ) ^ r) (P.natDegree + 1)‖ ≤
        (2 * (8 / mordellDecayRate (|a| + 9 / 8 * (α * w))) * (1 / 2 : ℝ) ^ D) * w := by
  set U := |a| + 9 / 8 * (α * w) with hUdef
  have hc := mordellDecayRate_pos U hU
  set M := 8 / mordellDecayRate U with hMdef
  have hM0 : 0 ≤ M := by positivity
  set f : ℂ → ℂ := fun z => mordellMomentC σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * z) with hf
  have hfd : DifferentiableOn ℂ f univ := by
    intro z _
    refine ((differentiableAt_mordellMomentC σ hσ _).comp z ?_).differentiableWithinAt
    fun_prop
  have hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M := by
    intro t ht
    have ht' := norm_filledE2_le ht
    refine norm_mordellMomentC_le_unif σ U hσ hU _ ?_
    calc ‖(a : ℂ) + ((α * w : ℝ) : ℂ) * t‖ ≤ ‖(a : ℂ)‖ + ‖((α * w : ℝ) : ℂ) * t‖ := norm_add_le _ _
      _ = |a| + (α * w) * ‖t‖ := by
          rw [Complex.norm_real, Real.norm_eq_abs, norm_mul, Complex.norm_real, Real.norm_of_nonneg
            (mul_nonneg hα hw.le)]
      _ ≤ U := by
          rw [hUdef]
          have := mul_le_mul_of_nonneg_left ht' (mul_nonneg hα hw.le)
          linarith
  obtain ⟨P, hP1, hP2⟩ := chebyshev_poly_approx f univ isOpen_univ hfd (subset_univ _) M hbd hM0 D
  refine ⟨P, hP2, ?_⟩
  have hcont : Continuous (fun x : ℝ => mordellMomentC σ ((a + α * x : ℝ) : ℂ)) := by
    have hM : Differentiable ℂ (mordellMomentC σ) :=
      fun z => differentiableAt_mordellMomentC σ hσ z
    exact hM.continuous.comp (by fun_prop)
  refine quadPoly_approx_err_on aa β w _ hw.le _ (P.natDegree + 1)
    (fun x : ℝ => mordellMomentC σ ((a + α * x : ℝ) : ℂ)) hcont.continuousOn ?_
  intro x hx
  have hxw : 0 ≤ x / w ∧ x / w ≤ 1 :=
    ⟨div_nonneg hx.1 hw.le, (div_le_one hw).mpr hx.2⟩
  have h := hP1 (x / w) hxw.1 hxw.2
  have e1 : f ((x / w : ℝ) : ℂ) = mordellMomentC σ ((a + α * x : ℝ) : ℂ) := by
    rw [hf]
    simp only
    congr 1
    push_cast
    field_simp
  have e2 : P.eval ((x / w : ℝ) : ℂ) =
      ∑ r ∈ range (P.natDegree + 1), P.coeff r / (w : ℂ) ^ r * (x : ℂ) ^ r := by
    rw [Polynomial.eval_eq_sum_range]
    refine Finset.sum_congr rfl fun r _ => ?_
    push_cast
    rw [div_pow]
    ring
  rw [e1, e2] at h
  exact h

end ThreeTen
end DirichletDivisor
