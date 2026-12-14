import DirichletDivisor.BandKernelTaylor
import DirichletDivisor.ThreeTen.BoxSplineFourier

set_option linter.style.whitespace false

/-!
# Taylor expansion of the smoothing factor (option 3)

For a probability measure `ψ` supported in `[-L, L]`, `cosM ψ c = ∫ cos(c t) dψ(t)`
(for the box spline this is `sinc(c h)^r`, `L = r h`).  Taylor-expanding the cosine,

  `|cosM ψ c − Σ_{m<n} (Re(i^m)/m!) c^m μ_m| ≤ 2 (2 |c| L)^n / n!`   when `2|c|L/(n+1) ≤ 1/2`,

with `μ_m = ∫ t^m dψ` (`|μ_m| ≤ L^m`).  With `c = 2π n'/a` this writes the column-dependent
factor `σ_a(n')` as a polynomial in the frequency `n'`, with no catastrophic cancellation:
`|terms| ≤ (|c| L)^m/m!`.  This is the analytic core of "Taylor-expand `σ` inside each band".
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory

/-- Pointwise Taylor bound for `cos y`. -/
theorem cos_taylor_pt (y : ℝ) (n : ℕ) (hy : 2 * |y| / ((n : ℝ) + 1) ≤ 1 / 2) :
    |Real.cos y - ∑ m ∈ Finset.range n, ((Complex.I ^ m).re / (m.factorial : ℝ)) * y ^ m|
      ≤ (2 * |y|) ^ n / (n.factorial : ℝ) * 2 := by
  have hpi := Real.pi_pos
  have hpi2 : (0 : ℝ) < 2 * Real.pi := by positivity
  have e : 4 * Real.pi * |y / (2 * Real.pi)| = 2 * |y| := by
    rw [abs_div, abs_of_pos hpi2]
    field_simp
    ring
  have hζ : 4 * Real.pi * |y / (2 * Real.pi)| / ((n : ℝ) + 1) ≤ 1 / 2 := by
    rw [e]; exact hy
  have h := cos_sub_taylor_le n (y / (2 * Real.pi)) 1 le_rfl (by norm_num) hζ
  have e1 : 2 * Real.pi * (y / (2 * Real.pi)) * 1 = y := by
    field_simp
  have hπ : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.2 Real.pi_ne_zero
  have hI : (2 * (Real.pi : ℂ) * Complex.I * ((y / (2 * Real.pi) : ℝ) : ℂ))
      = Complex.I * (y : ℂ) := by
    push_cast
    field_simp
  have e2 : ∀ m : ℕ,
      ((2 * (Real.pi : ℂ) * Complex.I * ((y / (2 * Real.pi) : ℝ) : ℂ)) ^ m
          / (m.factorial : ℂ)).re * (1 : ℝ) ^ m
        = ((Complex.I ^ m).re / (m.factorial : ℝ)) * y ^ m := by
    intro m
    rw [hI, mul_pow, one_pow, mul_one]
    have hc : Complex.I ^ m * (y : ℂ) ^ m / (m.factorial : ℂ)
        = (((y ^ m / (m.factorial : ℝ) : ℝ)) : ℂ) * Complex.I ^ m := by
      push_cast
      ring
    rw [hc, Complex.re_ofReal_mul]
    ring
  rw [e1] at h
  simp_rw [e2] at h
  rw [e] at h
  exact h

theorem integrable_pow_of_supp {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) (m : ℕ) :
    Integrable (fun t : ℝ => t ^ m) ψ := by
  have := h.prob
  refine Integrable.of_bound (continuous_pow m).aestronglyMeasurable (L ^ m) ?_
  filter_upwards [h.supp] with t ht
  rw [Real.norm_eq_abs, abs_pow]
  exact pow_le_pow_left₀ (abs_nonneg t) ht m

/-- **Taylor expansion of the smoothing factor.**  `cosM ψ c = ∫ cos(c t) dψ` is a polynomial in
`c` up to `2 (2|c|L)^n / n!`; the coefficients are the moments `μ_m = ∫ t^m dψ`. -/
theorem cosM_taylor_le {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) (c : ℝ) (n : ℕ)
    (hc : 2 * |c| * L / ((n : ℝ) + 1) ≤ 1 / 2) :
    |cosM ψ c - ∑ m ∈ Finset.range n,
        ((Complex.I ^ m).re / (m.factorial : ℝ)) * c ^ m * ∫ t, t ^ m ∂ψ|
      ≤ (2 * |c| * L) ^ n / (n.factorial : ℝ) * 2 := by
  have hprob := h.prob
  have hL : 0 ≤ L := by
    have := h.supp
    by_contra hneg
    push Not at hneg
    have h2 : ∀ᵐ t ∂ψ, False := by
      filter_upwards [h.supp] with t ht
      have := abs_nonneg t
      linarith
    have h3 : ψ Set.univ = 0 := by
      have := (MeasureTheory.ae_iff.1 h2)
      simpa using this
    simp at h3
  set P : ℝ → ℝ := fun t =>
    ∑ m ∈ Finset.range n, ((Complex.I ^ m).re / (m.factorial : ℝ)) * (c * t) ^ m with hP
  have hi : ∀ m ∈ Finset.range n, Integrable (fun t : ℝ =>
      ((Complex.I ^ m).re / (m.factorial : ℝ)) * (c * t) ^ m) ψ := by
    intro m _
    have h1 : Integrable (fun t : ℝ => t ^ m) ψ := integrable_pow_of_supp h m
    have h2 : (fun t : ℝ => ((Complex.I ^ m).re / (m.factorial : ℝ)) * (c * t) ^ m)
        = fun t : ℝ => (((Complex.I ^ m).re / (m.factorial : ℝ)) * c ^ m) * t ^ m := by
      funext t; rw [mul_pow]; ring
    rw [h2]
    exact h1.const_mul _
  have hPint : Integrable P ψ := by
    first
      | exact integrable_finset_sum _ hi
      | exact integrable_finsetSum _ hi
      | exact MeasureTheory.integrable_finset_sum _ hi
  have hcosint : Integrable (fun t : ℝ => Real.cos (c * t)) ψ := by
    refine Integrable.of_bound (by fun_prop : Continuous fun t : ℝ => Real.cos (c * t)).aestronglyMeasurable
      1 ?_
    exact Filter.Eventually.of_forall (fun t => by
      rw [Real.norm_eq_abs]; exact Real.abs_cos_le_one _)
  have hPint_eq : ∫ t, P t ∂ψ = ∑ m ∈ Finset.range n,
      ((Complex.I ^ m).re / (m.factorial : ℝ)) * c ^ m * ∫ t, t ^ m ∂ψ := by
    rw [hP]
    have hsum : ∫ t, ∑ m ∈ Finset.range n,
        ((Complex.I ^ m).re / (m.factorial : ℝ)) * (c * t) ^ m ∂ψ
        = ∑ m ∈ Finset.range n, ∫ t, ((Complex.I ^ m).re / (m.factorial : ℝ)) * (c * t) ^ m ∂ψ := by
      first
        | exact integral_finset_sum _ hi
        | exact integral_finsetSum _ hi
    rw [hsum]
    refine Finset.sum_congr rfl (fun m _ => ?_)
    have h2 : (fun t : ℝ => ((Complex.I ^ m).re / (m.factorial : ℝ)) * (c * t) ^ m)
        = fun t : ℝ => (((Complex.I ^ m).re / (m.factorial : ℝ)) * c ^ m) * t ^ m := by
      funext t; rw [mul_pow]; ring
    rw [h2, integral_const_mul]
  have hsub : cosM ψ c - ∑ m ∈ Finset.range n,
        ((Complex.I ^ m).re / (m.factorial : ℝ)) * c ^ m * ∫ t, t ^ m ∂ψ
      = ∫ t, (Real.cos (c * t) - P t) ∂ψ := by
    rw [integral_sub hcosint hPint, hPint_eq]
    rfl
  rw [hsub]
  have hae : ∀ᵐ t ∂ψ, ‖Real.cos (c * t) - P t‖ ≤ (2 * |c| * L) ^ n / (n.factorial : ℝ) * 2 := by
    filter_upwards [h.supp] with t ht
    have hct : |c * t| ≤ |c| * L := by
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left ht (abs_nonneg c)
    have hy : 2 * |c * t| / ((n : ℝ) + 1) ≤ 1 / 2 := by
      refine le_trans (div_le_div_of_nonneg_right ?_ (by positivity)) hc
      nlinarith
    have hp := cos_taylor_pt (c * t) n hy
    rw [Real.norm_eq_abs]
    refine hp.trans ?_
    have hfac : (0 : ℝ) < (n.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos n
    have hb : 2 * |c * t| ≤ 2 * |c| * L := by nlinarith
    exact mul_le_mul_of_nonneg_right
      (div_le_div_of_nonneg_right (pow_le_pow_left₀ (by positivity) hb n) hfac.le)
      (by norm_num)
  have h3 := norm_integral_le_of_norm_le_const hae
  rw [Real.norm_eq_abs] at h3
  first
    | simpa using h3
    | simpa [Measure.real] using h3

end ThreeTen
end DirichletDivisor
