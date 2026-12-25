module

public import DirichletDivisor.FrequencyLocalized.MordellChebOracle
public import DirichletDivisor.FrequencyLocalized.QuadOuterPolyGlue

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 2 outer integral with the Mordell weight

Pointwise approximation of `x ↦ M₀(a+αx)` on `[0,w]` by the oracle polynomial, and the resulting
glue with the Lemma 5.5 `quadPowInt` family.
-/

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- **Pointwise** oracle-polynomial approximation of the Mordell weight on `[0,w]`. -/
theorem mordellMomentC_oracle_pointwise (σ a w α : ℝ) (n : ℕ) (hn : 0 < n) (hσ : 0 < σ)
    (hα : 0 ≤ α) (hw : 0 < w) (hU : 2 * (|a| + 9 / 8 * (α * w)) < Real.sqrt 2 / 2)
    (v : ℕ → ℂ) (δ : ℝ)
    (hv : ∀ j < n, ‖v j - mordellSampleFn σ a (α * w) ((chebNode n j : ℝ) : ℂ)‖ ≤ δ)
    (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) w) :
    ‖mordellMomentC σ ((a + α * x : ℝ) : ℂ) -
        ∑ r ∈ range ((∑ k ∈ range n, C (chebSampleV n v k) * chebP k).natDegree + 1),
          (∑ k ∈ range n, C (chebSampleV n v k) * chebP k).coeff r / (w : ℂ) ^ r * (x : ℂ) ^ r‖ ≤
      12 * (8 / mordellDecayRate (|a| + 9 / 8 * (α * w))) * (1 / 2 : ℝ) ^ n + 2 * n * δ := by
  set U := |a| + 9 / 8 * (α * w) with hUdef
  have hc := mordellDecayRate_pos U hU
  set M := 8 / mordellDecayRate U with hMdef
  have hM0 : 0 ≤ M := by positivity
  set f : ℂ → ℂ := mordellSampleFn σ a (α * w) with hf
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
  obtain ⟨c, hc', happ⟩ := chebyshev_approx_E2 f univ isOpen_univ hfd (subset_univ _) M hbd
  set Q : ℂ[X] := ∑ k ∈ range n, C (chebSampleV n v k) * chebP k with hQ
  have hxw : 0 ≤ x / w ∧ x / w ≤ 1 :=
    ⟨div_nonneg hx.1 hw.le, (div_le_one hw).mpr hx.2⟩
  have h1 := chebInterp_error n hn f c M hM0 hc' happ (x / w) hxw.1 hxw.2
  have h2 := chebInterpV_sub_le n hn f v δ hv (x / w) hxw.1 hxw.2
  have e1 : f ((x / w : ℝ) : ℂ) = mordellMomentC σ ((a + α * x : ℝ) : ℂ) := by
    rw [hf, mordellSampleFn]
    congr 1
    push_cast
    field_simp
  have e2 : chebInterpV n v ((x / w : ℝ) : ℂ) = Q.eval ((x / w : ℝ) : ℂ) := by
    rw [hQ, Polynomial.eval_finsetSum]
    unfold chebInterpV
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Polynomial.eval_mul, Polynomial.eval_C, chebP_eval]
  have e3 : Q.eval ((x / w : ℝ) : ℂ) =
      ∑ r ∈ range (Q.natDegree + 1), Q.coeff r / (w : ℂ) ^ r * (x : ℂ) ^ r := by
    rw [Polynomial.eval_eq_sum_range]
    refine Finset.sum_congr rfl fun r _ => ?_
    push_cast
    rw [div_pow]
    ring
  rw [e1] at h1
  have e4 : mordellMomentC σ ((a + α * x : ℝ) : ℂ) - ∑ r ∈ range (Q.natDegree + 1),
        Q.coeff r / (w : ℂ) ^ r * (x : ℂ) ^ r =
      (mordellMomentC σ ((a + α * x : ℝ) : ℂ) - chebInterp n f ((x / w : ℝ) : ℂ)) +
        (chebInterp n f ((x / w : ℝ) : ℂ) - chebInterpV n v ((x / w : ℝ) : ℂ)) := by
    rw [e2, e3]; ring
  rw [e4]
  refine (norm_add_le _ _).trans ?_
  rw [norm_sub_rev (chebInterp n f _)]
  linarith

/-- **Phase 2 outer integral from oracle node values.** -/
theorem mordell_outer_oracle_glue (σ a w α η β θ c K : ℝ) (n : ℕ) (hn : 0 < n) (hσ : 0 < σ)
    (hα : 0 ≤ α) (hw : 0 < w) (hβ : β ≠ 0) (hK : 0 ≤ K)
    (hU : 2 * (|a| + 9 / 8 * (α * w)) < Real.sqrt 2 / 2)
    (v : ℕ → ℂ) (δ : ℝ)
    (hv : ∀ j < n, ‖v j - mordellSampleFn σ a (α * w) ((chebNode n j : ℝ) : ℂ)‖ ≤ δ) (j : ℕ) :
    ‖(∫ y in (0 : ℝ)..K, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        ∫ x in (0 : ℝ)..w, mordellMomentC σ ((a + α * x : ℝ) : ℂ) *
          quadPhase (α - θ * y) β (x : ℂ)) -
      ∑ r ∈ range ((∑ k ∈ range n, C (chebSampleV n v k) * chebP k).natDegree + 1),
        (∑ k ∈ range n, C (chebSampleV n v k) * chebP k).coeff r / (w : ℂ) ^ r *
          quadPowInt η α β θ c w K r j‖ ≤
      (12 * (8 / mordellDecayRate (|a| + 9 / 8 * (α * w))) * (1 / 2 : ℝ) ^ n + 2 * n * δ) * w *
        K ^ (j + 1) := by
  have hcont : Continuous (fun x : ℝ => mordellMomentC σ ((a + α * x : ℝ) : ℂ)) := by
    have hM : Differentiable ℂ (mordellMomentC σ) :=
      fun z => differentiableAt_mordellMomentC σ hσ z
    exact hM.continuous.comp (by fun_prop)
  exact quadOuter_poly_glue η α β θ c w K _ hβ hw.le hK _ _ _ hcont
    (fun x hx => mordellMomentC_oracle_pointwise σ a w α n hn hσ hα hw hU v δ hv x hx) j

end ThreeTen
end DirichletDivisor
