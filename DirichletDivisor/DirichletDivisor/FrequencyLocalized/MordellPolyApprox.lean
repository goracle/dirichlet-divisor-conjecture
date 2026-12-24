module

public import DirichletDivisor.FrequencyLocalized.MordellCoeffQuadrature

@[expose] public section

set_option linter.style.whitespace false

/-!
# The quadrature Taylor polynomial approximates the Mordell moment uniformly

With `q = s/r < 1`:
`‖M₀(z) - T_n[P](z)‖ ≤ C_M qⁿ/(1-q) + E/(1-q)` for `‖z - a‖ ≤ s`, where `T_n[P]` is the degree-`n`
Taylor polynomial at `a` of the Riemann sum `P` (explicit coefficients), `C_M` bounds `M₀` on the
disc of radius `|a|+r`, and `E` is the quadrature-plus-tail error.
-/

open MeasureTheory Set Metric Filter Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Generic Cauchy–Taylor remainder for an entire function, with a sphere bound `C`. -/
theorem taylor_remainder_cauchy (f : ℂ → ℂ) (hf : Differentiable ℂ f) (a : ℂ) (r s C : ℝ)
    (hr : 0 < r) (hs : 0 ≤ s) (hsr : s < r) (hC : ∀ z ∈ sphere a r, ‖f z‖ ≤ C)
    (z : ℂ) (hz : ‖z - a‖ ≤ s) (n : ℕ) :
    ‖f z - ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - a) ^ k • iteratedDeriv k f a‖ ≤
      C * (s / r) ^ n / (1 - s / r) := by
  have hC0 : 0 ≤ C := by
    have hmem : a + (r : ℂ) ∈ sphere a r := by
      rw [mem_sphere_iff_norm]; simp [abs_of_pos hr]
    exact (norm_nonneg _).trans (hC _ hmem)
  have hdiff : DifferentiableOn ℂ f (ball a r) := hf.differentiableOn
  have hzball : z ∈ ball a r := by
    rw [mem_ball, dist_eq_norm]; linarith
  have hsum := Complex.hasSum_taylorSeries_on_ball hdiff hzball
  have hshift := (hasSum_nat_add_iff' n).mpr hsum
  set q := s / r with hq
  have hq0 : 0 ≤ q := div_nonneg hs hr.le
  have hq1 : q < 1 := (div_lt_one hr).mpr hsr
  have hg : HasSum (fun k : ℕ => C * (q ^ n) * q ^ k) (C * (q ^ n) * (1 - q)⁻¹) :=
    (hasSum_geometric_of_lt_one hq0 hq1).mul_left (C * q ^ n)
  have key := HasSum.norm_le_of_bounded hshift hg (fun k => ?_)
  · rw [div_eq_mul_inv]; exact key
  · have hD := Complex.norm_iteratedDeriv_le_of_forall_mem_sphere_norm_le (c := a) (R := r)
      (C := C) (f := f) (k + n) hr (hf.diffContOnCl) hC
    have hfac : (0 : ℝ) < ((k + n).factorial : ℝ) := by exact_mod_cast Nat.factorial_pos _
    have hzk : ‖z - a‖ ^ (k + n) ≤ s ^ (k + n) := pow_le_pow_left₀ (norm_nonneg _) hz _
    rw [norm_smul, norm_smul, norm_inv, Complex.norm_natCast, norm_pow]
    calc ((k + n).factorial : ℝ)⁻¹ * (‖z - a‖ ^ (k + n) * ‖iteratedDeriv (k + n) f a‖)
        ≤ ((k + n).factorial : ℝ)⁻¹ *
            (s ^ (k + n) * (((k + n).factorial : ℝ) * C / r ^ (k + n))) := by gcongr
      _ = C * q ^ (k + n) := by rw [hq, div_pow]; field_simp
      _ = C * (q ^ n) * q ^ k := by ring

/-- Sum of the coefficient errors is geometric. -/
theorem norm_taylor_coeff_err_sum (f g : ℂ → ℂ) (a : ℂ) (r s E : ℝ) (hr : 0 < r) (hs : 0 ≤ s)
    (hsr : s < r) (hE : 0 ≤ E)
    (hcoef : ∀ k : ℕ, ‖iteratedDeriv k f a - iteratedDeriv k g a‖ ≤ k.factorial * E / r ^ k)
    (z : ℂ) (hz : ‖z - a‖ ≤ s) (n : ℕ) :
    ‖∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - a) ^ k •
        (iteratedDeriv k f a - iteratedDeriv k g a)‖ ≤ E / (1 - s / r) := by
  set q := s / r with hq
  have hq0 : 0 ≤ q := div_nonneg hs hr.le
  have hq1 : q < 1 := (div_lt_one hr).mpr hsr
  refine (norm_sum_le _ _).trans ?_
  have hterm : ∀ k ∈ range n, ‖((k.factorial : ℂ))⁻¹ • (z - a) ^ k •
      (iteratedDeriv k f a - iteratedDeriv k g a)‖ ≤ E * q ^ k := by
    intro k _
    have hfac : (0 : ℝ) < (k.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos _
    have hzk : ‖z - a‖ ^ k ≤ s ^ k := pow_le_pow_left₀ (norm_nonneg _) hz _
    rw [norm_smul, norm_smul, norm_inv, Complex.norm_natCast, norm_pow]
    calc (k.factorial : ℝ)⁻¹ * (‖z - a‖ ^ k * ‖iteratedDeriv k f a - iteratedDeriv k g a‖)
        ≤ (k.factorial : ℝ)⁻¹ * (s ^ k * (k.factorial * E / r ^ k)) := by
          gcongr; exact hcoef k
      _ = E * q ^ k := by rw [hq, div_pow]; field_simp
  refine (Finset.sum_le_sum hterm).trans ?_
  rw [← Finset.mul_sum]
  have hgeom : ∑ k ∈ range n, q ^ k ≤ (1 - q)⁻¹ := by
    exact sum_le_hasSum (range n) (fun i _ => pow_nonneg hq0 i)
      (hasSum_geometric_of_lt_one hq0 hq1)
  calc E * ∑ k ∈ range n, q ^ k ≤ E * (1 - q)⁻¹ := mul_le_mul_of_nonneg_left hgeom hE
    _ = E / (1 - q) := by rw [div_eq_mul_inv]

/-- **Uniform approximation of the Mordell moment by the quadrature Taylor polynomial.**
Here `E` is the tail-plus-quadrature error at radius `|a| + r`. -/
theorem mordell_quadTaylor_uniform (σ Y a r s : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (hr : 0 < r)
    (hs : 0 ≤ s) (hsr : s < r) (N : ℕ) (hN : 0 < N) (z : ℂ) (hz : ‖z - (a : ℂ)‖ ≤ s) (n : ℕ) :
    ‖mordellMomentC σ z -
        ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
          iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ)‖ ≤
      ((∫ y : ℝ, mordellDom 0 σ (|a| + r) y) * (s / r) ^ n +
        ((∫ y : ℝ, tailMajor σ (|a| + r) Y y) +
          ((2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2) *
            Real.exp ((Real.pi * (|a| + r)) ^ 2 / (Real.pi * σ / 2))) * (Y - -Y) ^ 2 / (2 * N))) /
        (1 - s / r) := by
  set E := (∫ y : ℝ, tailMajor σ (|a| + r) Y y) +
          ((2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2) *
            Real.exp ((Real.pi * (|a| + r)) ^ 2 / (Real.pi * σ / 2))) * (Y - -Y) ^ 2 / (2 * N)
    with hEdef
  have hcoef : ∀ k : ℕ, ‖iteratedDeriv k (mordellMomentC σ) (a : ℂ) -
      iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ)‖ ≤ k.factorial * E / r ^ k :=
    fun k => norm_iteratedDeriv_moment_sub_riemann_le σ Y a r hσ hY hr N hN k
  have hE0 : 0 ≤ E := by
    have := (norm_nonneg _).trans (hcoef 0)
    simpa using this
  have hM : Differentiable ℂ (mordellMomentC σ) :=
    fun w => differentiableAt_mordellMomentC σ hσ w
  have h1 := taylor_remainder_cauchy (mordellMomentC σ) hM (a : ℂ) r s
    (∫ y : ℝ, mordellDom 0 σ (|a| + r) y) hr hs hsr
    (fun w hw => norm_mordellMomentC_disc σ a r hσ w (by
      rw [mem_sphere_iff_norm] at hw; exact hw.le)) z hz n
  have h2 := norm_taylor_coeff_err_sum (mordellMomentC σ) (mordellRiemannSum σ Y N) (a : ℂ) r s E
    hr hs hsr hE0 hcoef z hz n
  have e : mordellMomentC σ z -
      ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
        iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ) =
      (mordellMomentC σ z - ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
          iteratedDeriv k (mordellMomentC σ) (a : ℂ)) +
        ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
          (iteratedDeriv k (mordellMomentC σ) (a : ℂ) -
            iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ)) := by
    simp only [smul_sub, Finset.sum_sub_distrib]
    ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  have := add_le_add h1 h2
  calc _ ≤ _ := this
    _ = _ := by rw [← add_div]

end ThreeTen
end DirichletDivisor
