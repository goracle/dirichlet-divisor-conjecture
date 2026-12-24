module

public import DirichletDivisor.FrequencyLocalized.MordellChebSample

@[expose] public section

set_option linter.style.whitespace false

/-!
# Inexact node values

The node values `M₀(a + αw x_j)` are supplied by an evaluator (`mordellKApprox`) with error `≤ δ`.
Sampled coefficients change by `≤ γ_k δ ≤ 2δ`, so the interpolant changes by `≤ 2nδ` on `[0,1]`.
-/

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor

/-- Sampled coefficient from an oracle value list `v`. -/
noncomputable def chebSampleV (n : ℕ) (v : ℕ → ℂ) (k : ℕ) : ℂ :=
  ((chebGamma k / n : ℝ) : ℂ) * ∑ j ∈ range n, v j * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ)

theorem chebSampleV_sub_le (n : ℕ) (hn : 0 < n) (f : ℂ → ℂ) (v : ℕ → ℂ) (δ : ℝ)
    (hv : ∀ j < n, ‖v j - f ((chebNode n j : ℝ) : ℂ)‖ ≤ δ) (k : ℕ) :
    ‖chebSampleV n v k - chebSample n f k‖ ≤ 2 * δ := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hδ : 0 ≤ δ := (norm_nonneg _).trans (hv 0 hn)
  unfold chebSampleV chebSample
  rw [← mul_sub, ← Finset.sum_sub_distrib, norm_mul, Complex.norm_real,
    Real.norm_of_nonneg (by have := chebGamma_pos k; positivity)]
  have hs : ‖∑ j ∈ range n, (v j * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ) -
      f ((chebNode n j : ℝ) : ℂ) * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ))‖ ≤ n * δ := by
    refine (norm_sum_le _ _).trans ?_
    calc ∑ j ∈ range n, ‖v j * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ) -
          f ((chebNode n j : ℝ) : ℂ) * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ)‖
        ≤ ∑ j ∈ range n, δ := by
          refine Finset.sum_le_sum fun j hj => ?_
          rw [← sub_mul, norm_mul, Complex.norm_real, Real.norm_eq_abs]
          calc ‖v j - f ((chebNode n j : ℝ) : ℂ)‖ * |Real.cos (k * chebAngle n j)|
              ≤ δ * 1 := mul_le_mul (hv j (Finset.mem_range.mp hj)) (Real.abs_cos_le_one _)
                (abs_nonneg _) hδ
            _ = δ := mul_one _
      _ = n * δ := by simp
  calc chebGamma k / n * ‖∑ j ∈ range n, (v j * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ) -
        f ((chebNode n j : ℝ) : ℂ) * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ))‖
      ≤ chebGamma k / n * (n * δ) :=
        mul_le_mul_of_nonneg_left hs (by have := chebGamma_pos k; positivity)
    _ = chebGamma k * δ := by field_simp
    _ ≤ 2 * δ := mul_le_mul_of_nonneg_right (chebGamma_le k) hδ

/-- Interpolant from oracle values. -/
noncomputable def chebInterpV (n : ℕ) (v : ℕ → ℂ) (x : ℂ) : ℂ :=
  ∑ k ∈ range n, chebSampleV n v k * (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * x - 1)

theorem chebInterpV_sub_le (n : ℕ) (hn : 0 < n) (f : ℂ → ℂ) (v : ℕ → ℂ) (δ : ℝ)
    (hv : ∀ j < n, ‖v j - f ((chebNode n j : ℝ) : ℂ)‖ ≤ δ) (x : ℝ) (h0 : 0 ≤ x) (h1 : x ≤ 1) :
    ‖chebInterpV n v (x : ℂ) - chebInterp n f (x : ℂ)‖ ≤ 2 * n * δ := by
  have hδ : 0 ≤ δ := (norm_nonneg _).trans (hv 0 hn)
  unfold chebInterpV chebInterp
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  calc ∑ k ∈ range n, ‖chebSampleV n v k * (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1) -
        chebSample n f k * (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1)‖
      ≤ ∑ k ∈ range n, 2 * δ := by
        refine Finset.sum_le_sum fun k _ => ?_
        rw [← sub_mul, norm_mul]
        calc ‖chebSampleV n v k - chebSample n f k‖ *
              ‖(Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1)‖
            ≤ (2 * δ) * 1 := mul_le_mul (chebSampleV_sub_le n hn f v δ hv k)
              (norm_cheb_T_le_one x h0 h1 k) (norm_nonneg _) (by positivity)
          _ = 2 * δ := mul_one _
    _ = 2 * n * δ := by simp; ring

end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

/-- **Oracle version of the Phase 2 theorem.** If `v_j` approximates `M₀(a + αw x_j)` within `δ`,
the polynomial `∑ chebSampleV · p_k` is within `(12 (8/c) 2^{-n} + 2nδ) w` against `quadPhase`. -/
theorem mordellMomentC_oracle_quadPoly (σ a w α aa β : ℝ) (n : ℕ) (hn : 0 < n) (hσ : 0 < σ)
    (hα : 0 ≤ α) (hw : 0 < w) (hU : 2 * (|a| + 9 / 8 * (α * w)) < Real.sqrt 2 / 2)
    (v : ℕ → ℂ) (δ : ℝ)
    (hv : ∀ j < n, ‖v j - mordellSampleFn σ a (α * w) ((chebNode n j : ℝ) : ℂ)‖ ≤ δ) :
    ‖(∫ x in (0 : ℝ)..w, mordellMomentC σ ((a + α * x : ℝ) : ℂ) * quadPhase aa β (x : ℂ)) -
        quadPolyInner aa β w
          (fun r => (∑ k ∈ range n, C (chebSampleV n v k) * chebP k).coeff r / (w : ℂ) ^ r)
          ((∑ k ∈ range n, C (chebSampleV n v k) * chebP k).natDegree + 1)‖ ≤
      (12 * (8 / mordellDecayRate (|a| + 9 / 8 * (α * w))) * (1 / 2 : ℝ) ^ n + 2 * n * δ) * w := by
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
  have hcont : Continuous (fun x : ℝ => mordellMomentC σ ((a + α * x : ℝ) : ℂ)) := by
    have hM : Differentiable ℂ (mordellMomentC σ) :=
      fun z => differentiableAt_mordellMomentC σ hσ z
    exact hM.continuous.comp (by fun_prop)
  refine quadPoly_approx_err_on aa β w _ hw.le _ (Q.natDegree + 1)
    (fun x : ℝ => mordellMomentC σ ((a + α * x : ℝ) : ℂ)) hcont.continuousOn ?_
  intro x hx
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
  have htri : ‖f ((x / w : ℝ) : ℂ) - chebInterpV n v ((x / w : ℝ) : ℂ)‖ ≤
      12 * M * (1 / 2 : ℝ) ^ n + 2 * n * δ := by
    calc _ = ‖(f ((x / w : ℝ) : ℂ) - chebInterp n f ((x / w : ℝ) : ℂ)) +
          (chebInterp n f ((x / w : ℝ) : ℂ) - chebInterpV n v ((x / w : ℝ) : ℂ))‖ := by ring_nf
      _ ≤ _ := (norm_add_le _ _).trans (add_le_add h1 (by rw [norm_sub_rev]; exact h2))
  rw [e1, e2, e3] at htri
  exact htri

end ThreeTen
end DirichletDivisor
