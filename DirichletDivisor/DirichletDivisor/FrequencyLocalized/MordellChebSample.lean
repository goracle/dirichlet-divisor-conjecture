module

public import DirichletDivisor.ChebInterp
public import DirichletDivisor.FrequencyLocalized.MordellChebApprox

@[expose] public section

set_option linter.style.whitespace false

/-!
# Sample-based Chebyshev polynomial for `M₀(a + αx)`, integrated against `quadPhase`

The polynomial `Q = ∑_{k<n} d_k p_k` is built from the `n` values `M₀(a + αw x_j)` at the Chebyshev
nodes only (`d_k = chebSample`).  Its `quadPolyInner` against `quadPhase` on `[0,w]` is within
`12·(8/c)·2^{-n}·w` of the exact boundary integral.
-/

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- The sampled function `t ↦ M₀(a + αw t)`. -/
noncomputable def mordellSampleFn (σ a s : ℝ) : ℂ → ℂ :=
  fun z => mordellMomentC σ ((a : ℂ) + (s : ℂ) * z)

theorem mordellMomentC_interp_quadPoly (σ a w α aa β : ℝ) (n : ℕ) (hn : 0 < n) (hσ : 0 < σ)
    (hα : 0 ≤ α) (hw : 0 < w) (hU : 2 * (|a| + 9 / 8 * (α * w)) < Real.sqrt 2 / 2) :
    ‖(∫ x in (0 : ℝ)..w, mordellMomentC σ ((a + α * x : ℝ) : ℂ) * quadPhase aa β (x : ℂ)) -
        quadPolyInner aa β w
          (fun r => (∑ k ∈ range n, C (chebSample n (mordellSampleFn σ a (α * w)) k) * chebP k).coeff r /
            (w : ℂ) ^ r)
          ((∑ k ∈ range n, C (chebSample n (mordellSampleFn σ a (α * w)) k) * chebP k).natDegree + 1)‖ ≤
      (12 * (8 / mordellDecayRate (|a| + 9 / 8 * (α * w))) * (1 / 2 : ℝ) ^ n) * w := by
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
  set Q : ℂ[X] := ∑ k ∈ range n, C (chebSample n f k) * chebP k with hQ
  have hcont : Continuous (fun x : ℝ => mordellMomentC σ ((a + α * x : ℝ) : ℂ)) := by
    have hM : Differentiable ℂ (mordellMomentC σ) :=
      fun z => differentiableAt_mordellMomentC σ hσ z
    exact hM.continuous.comp (by fun_prop)
  have hbound : (12 * M * (1 / 2 : ℝ) ^ n) = 12 * (8 / mordellDecayRate U) * (1 / 2 : ℝ) ^ n := by
    rw [hMdef]
  rw [← hbound]
  refine quadPoly_approx_err_on aa β w _ hw.le _ (Q.natDegree + 1)
    (fun x : ℝ => mordellMomentC σ ((a + α * x : ℝ) : ℂ)) hcont.continuousOn ?_
  intro x hx
  have hxw : 0 ≤ x / w ∧ x / w ≤ 1 :=
    ⟨div_nonneg hx.1 hw.le, (div_le_one hw).mpr hx.2⟩
  have h := chebInterp_error n hn f c M hM0 hc' happ (x / w) hxw.1 hxw.2
  have e1 : f ((x / w : ℝ) : ℂ) = mordellMomentC σ ((a + α * x : ℝ) : ℂ) := by
    rw [hf, mordellSampleFn]
    congr 1
    push_cast
    field_simp
  have e2 : chebInterp n f ((x / w : ℝ) : ℂ) = Q.eval ((x / w : ℝ) : ℂ) := by
    rw [hQ, Polynomial.eval_finsetSum]
    unfold chebInterp
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Polynomial.eval_mul, Polynomial.eval_C, chebP_eval]
  have e3 : Q.eval ((x / w : ℝ) : ℂ) =
      ∑ r ∈ range (Q.natDegree + 1), Q.coeff r / (w : ℂ) ^ r * (x : ℂ) ^ r := by
    rw [Polynomial.eval_eq_sum_range]
    refine Finset.sum_congr rfl fun r _ => ?_
    push_cast
    rw [div_pow]
    ring
  rw [e1, e2, e3] at h
  exact h

end ThreeTen
end DirichletDivisor
