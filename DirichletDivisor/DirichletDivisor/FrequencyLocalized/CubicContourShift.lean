module

public import DirichletDivisor.FrequencyLocalized.CubicLemma53

@[expose] public section

set_option linter.style.whitespace false

/-!
# Contour shift for the cubic `y`-integral (Hiary Lemma 5.4, first step; WP C6)

For an entire integrand `g`, the integral over the real segment `[0, K]` equals the integral along
the two-segment path `0 → p → K` for any `p : ℂ` (Cauchy for the triangle `0, p, K`), proved from a
primitive on a large disc and the fundamental theorem of calculus along straight segments.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- An entire function has a primitive on every disc about `0`. -/
theorem entire_primitive_ball (g : ℂ → ℂ) (hg : Differentiable ℂ g) (R : ℝ) :
    ∃ G : ℂ → ℂ, ∀ z ∈ Metric.ball (0 : ℂ) R, HasDerivAt G (g z) z := by
  first
    | exact hg.differentiableOn.isExactOn_ball
    | exact Complex.DifferentiableOn.isExactOn_ball hg.differentiableOn
    | exact (hg.differentiableOn.isConservativeOn).isExactOn_ball hg.continuous.continuousOn
    | exact Complex.IsConservativeOn.isExactOn_ball hg.differentiableOn.isConservativeOn
        hg.continuous.continuousOn

/-- FTC along a straight segment inside a disc carrying a primitive. -/
theorem segment_integral_eq_primitive_sub (g G : ℂ → ℂ) (hgc : Continuous g) (R : ℝ)
    (hG : ∀ z ∈ Metric.ball (0 : ℂ) R, HasDerivAt G (g z) z) (a b : ℂ)
    (ha : ‖a‖ < R) (hb : ‖b‖ < R) :
    ∫ t in (0 : ℝ)..1, g (a + (t : ℂ) * (b - a)) * (b - a) = G b - G a := by
  have hmem : ∀ t ∈ Set.uIcc (0 : ℝ) 1, a + (t : ℂ) * (b - a) ∈ Metric.ball (0 : ℂ) R := by
    intro t ht
    rw [Set.uIcc_of_le zero_le_one] at ht
    obtain ⟨h0, h1⟩ := ht
    rw [mem_ball_zero_iff]
    have : a + (t : ℂ) * (b - a) = (1 - (t : ℂ)) * a + (t : ℂ) * b := by ring
    rw [this]
    calc ‖(1 - (t : ℂ)) * a + (t : ℂ) * b‖ ≤ ‖(1 - (t : ℂ)) * a‖ + ‖(t : ℂ) * b‖ := norm_add_le _ _
      _ = (1 - t) * ‖a‖ + t * ‖b‖ := by
        rw [norm_mul, norm_mul]
        have e1 : ‖(1 - (t : ℂ))‖ = 1 - t := by
          have : (1 - (t : ℂ)) = ((1 - t : ℝ) : ℂ) := by push_cast; ring
          rw [this, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
        have e2 : ‖(t : ℂ)‖ = t := by
          rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg h0]
        rw [e1, e2]
      _ < R := by
        have hm : max ‖a‖ ‖b‖ < R := max_lt ha hb
        have ha' := le_max_left ‖a‖ ‖b‖
        have hb' := le_max_right ‖a‖ ‖b‖
        nlinarith [mul_nonneg (sub_nonneg.2 h1) (sub_nonneg.2 ha'),
          mul_nonneg h0 (sub_nonneg.2 hb')]
  have hder : ∀ t ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt (fun s : ℝ => G (a + (s : ℂ) * (b - a)))
        (g (a + (t : ℂ) * (b - a)) * (b - a)) t := by
    intro t ht
    have h1 : HasDerivAt (fun s : ℝ => a + (s : ℂ) * (b - a)) (b - a) t := by
      have := ((hasDerivAt_id t).ofReal_comp).mul_const (b - a)
      simpa using this.const_add a
    have h2 := (hG _ (hmem t ht)).scomp t h1
    simpa [Function.comp_def, mul_comm] using h2
  have hint : IntervalIntegrable (fun t : ℝ => g (a + (t : ℂ) * (b - a)) * (b - a))
      MeasureTheory.volume 0 1 := by
    apply Continuous.intervalIntegrable
    have := hgc
    fun_prop
  rw [integral_eq_sub_of_hasDerivAt hder hint]
  simp

/-- **Triangle contour shift.**  For entire `g`, `∫_0^K g` equals the integral over the path
`0 → p → K` (both segments parametrised on `[0,1]`). -/
theorem real_segment_integral_eq_two_segments (g : ℂ → ℂ) (hg : Differentiable ℂ g) (K : ℝ)
    (p : ℂ) :
    (∫ y in (0 : ℝ)..K, g y) =
      (∫ t in (0 : ℝ)..1, g (0 + (t : ℂ) * (p - 0)) * (p - 0)) +
        ∫ t in (0 : ℝ)..1, g (p + (t : ℂ) * ((K : ℂ) - p)) * ((K : ℂ) - p) := by
  obtain ⟨G, hG⟩ := entire_primitive_ball g hg (‖p‖ + |K| + 1)
  have hp : ‖p‖ < ‖p‖ + |K| + 1 := by linarith [abs_nonneg K]
  have hK : ‖(K : ℂ)‖ < ‖p‖ + |K| + 1 := by
    rw [Complex.norm_real, Real.norm_eq_abs]; linarith [norm_nonneg p]
  have h0 : ‖(0 : ℂ)‖ < ‖p‖ + |K| + 1 := by
    rw [norm_zero]; linarith [norm_nonneg p, abs_nonneg K]
  rw [segment_integral_eq_primitive_sub g G hg.continuous _ hG 0 p h0 hp,
    segment_integral_eq_primitive_sub g G hg.continuous _ hG p K hp hK]
  have hreal : ∫ y in (0 : ℝ)..K, g y = G K - G 0 := by
    have hder : ∀ y ∈ Set.uIcc (0 : ℝ) K, HasDerivAt (fun s : ℝ => G (s : ℂ)) (g y) y := by
      intro y hy
      have hy' : ‖(y : ℂ)‖ < ‖p‖ + |K| + 1 := by
        rw [Complex.norm_real, Real.norm_eq_abs]
        have : |y| ≤ |K| := by
          rcases Set.mem_uIcc.1 hy with ⟨h1, h2⟩ | ⟨h1, h2⟩
          · exact abs_le.2 ⟨by linarith [abs_nonneg K], by linarith [le_abs_self K]⟩
          · exact abs_le.2 ⟨by linarith [neg_abs_le K], by linarith [abs_nonneg K]⟩
        linarith [norm_nonneg p]
      exact ((hG _ (mem_ball_zero_iff.2 hy')).comp_ofReal)
    have hint : IntervalIntegrable (fun y : ℝ => g y) MeasureTheory.volume 0 K :=
      (hg.continuous.comp Complex.continuous_ofReal).intervalIntegrable _ _
    rw [integral_eq_sub_of_hasDerivAt hder hint]
    simp
  rw [hreal]
  ring

/-- The cubic phase integrand `y ↦ y^j e(c y^3 - x y)` is entire. -/
theorem cubic_integrand_differentiable (j : ℕ) (c x : ℝ) :
    Differentiable ℂ (fun y : ℂ => y ^ j *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * y ^ 3 - (x : ℂ) * y))) := by
  fun_prop

/-- **Cubic contour shift** (Lemma 5.4, step 1). -/
theorem cubic_contour_shift (j : ℕ) (c x K : ℝ) (p : ℂ) :
    (∫ y in (0 : ℝ)..K, (y : ℂ) ^ j *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 - (x : ℂ) * y))) =
      (∫ t in (0 : ℝ)..1,
        ((0 + (t : ℂ) * (p - 0)) ^ j *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (0 + (t : ℂ) * (p - 0)) ^ 3 - (x : ℂ) * (0 + (t : ℂ) * (p - 0))))) *
          (p - 0)) +
        ∫ t in (0 : ℝ)..1,
          ((p + (t : ℂ) * ((K : ℂ) - p)) ^ j *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
              ((c : ℂ) * (p + (t : ℂ) * ((K : ℂ) - p)) ^ 3 -
                (x : ℂ) * (p + (t : ℂ) * ((K : ℂ) - p))))) * ((K : ℂ) - p) :=
  real_segment_integral_eq_two_segments _ (cubic_integrand_differentiable j c x) K p

end ThreeTen
end DirichletDivisor
