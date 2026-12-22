module

public import DirichletDivisor.FrequencyLocalized.QuadI2Cross

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

open scoped BigOperators

/-- I2 bookkeeping: an integral of `x^s e(κx)` over `[0,N]` splits into unit
cells `[n,n+1)`, and on each cell `(x+n)^s` is expanded binomially, so that only
the unit-interval moments `∫₀¹ x^k e(κx) dx` (handled by `cross_term_poly`) remain. -/
theorem integral_pow_exp_split (κ : ℝ) (s N : ℕ) :
    (∫ x in (0 : ℝ)..(N : ℝ), (x : ℂ) ^ s *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) =
      ∑ n ∈ Finset.range N, ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
          ∫ x in (0 : ℝ)..1, (x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) := by
  set f : ℝ → ℂ := fun x => (x : ℂ) ^ s *
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) with hf
  have hfc : Continuous f := by rw [hf]; fun_prop
  have h := intervalIntegral.sum_integral_adjacent_intervals (f := f)
    (μ := MeasureTheory.volume) (a := fun n : ℕ => (n : ℝ)) (n := N)
    (fun k _ => hfc.intervalIntegrable _ _)
  beta_reduce at h
  simp only [Nat.cast_zero] at h
  rw [← h]
  refine Finset.sum_congr rfl (fun n _ => ?_)
  have h1 : (∫ x in (n : ℝ)..((n + 1 : ℕ) : ℝ), f x) = ∫ x in (0 : ℝ)..1, f (x + n) := by
    rw [intervalIntegral.integral_comp_add_right f (n : ℝ)]
    push_cast
    simp [add_comm]
  have hp : ∀ x : ℝ, f (x + n) = ∑ k ∈ Finset.range (s + 1),
      ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
        ((x : ℂ) ^ k *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) := by
    intro x
    simp only [hf]
    have e : ((κ * (x + n) : ℝ) : ℂ) = ((κ * x : ℝ) : ℂ) + ((κ * n : ℝ) : ℂ) := by
      push_cast; ring
    rw [e, mul_add, Complex.exp_add, Complex.ofReal_add, add_pow]
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro k hk
    ac_rfl
  rw [h1, intervalIntegral.integral_congr (fun x _ => hp x),
    intervalIntegral.integral_finsetSum]
  · refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [intervalIntegral.integral_const_mul]
  · intro k _
    apply Continuous.intervalIntegrable
    fun_prop

/-- Pointwise binomial shift expansion with a real shift `d`. -/
theorem pow_exp_shift_expand (κ d x : ℝ) (s : ℕ) :
    ((x + d : ℝ) : ℂ) ^ s *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * (x + d) : ℝ) : ℂ)) =
      ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * (d : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * d : ℝ) : ℂ))) *
          ((x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) := by
  have e : ((κ * (x + d) : ℝ) : ℂ) = ((κ * x : ℝ) : ℂ) + ((κ * d : ℝ) : ℂ) := by
    push_cast; ring
  rw [e, mul_add, Complex.exp_add, Complex.ofReal_add, add_pow, Finset.sum_mul,
    Finset.sum_mul]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  ring

/-- Real upper limit `W ≥ 0`: whole cells plus one fractional cell
`∫₀^{W-⌊W⌋}`, each binomially expanded. -/
theorem integral_pow_exp_split_real (κ W : ℝ) (s : ℕ) (hW : 0 ≤ W) :
    (∫ x in (0 : ℝ)..W, (x : ℂ) ^ s *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) =
      (∑ n ∈ Finset.range ⌊W⌋₊, ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
          ∫ x in (0 : ℝ)..1, (x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) +
      ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * ((⌊W⌋₊ : ℝ) : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * (⌊W⌋₊ : ℝ) : ℝ) : ℂ))) *
          ∫ x in (0 : ℝ)..(W - ⌊W⌋₊), (x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) := by
  set f : ℝ → ℂ := fun x => (x : ℂ) ^ s *
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) with hf
  have hfc : Continuous f := by rw [hf]; fun_prop
  rw [← intervalIntegral.integral_add_adjacent_intervals (b := ((⌊W⌋₊ : ℕ) : ℝ))
    (hfc.intervalIntegrable _ _) (hfc.intervalIntegrable _ _)]
  congr 1
  · exact integral_pow_exp_split κ s ⌊W⌋₊
  · have h := intervalIntegral.integral_comp_add_right f (((⌊W⌋₊ : ℕ) : ℝ))
      (a := 0) (b := W - ⌊W⌋₊)
    rw [zero_add, sub_add_cancel] at h
    rw [← h]
    have hp := fun x : ℝ => pow_exp_shift_expand κ ((⌊W⌋₊ : ℕ) : ℝ) x s
    rw [intervalIntegral.integral_congr (fun x _ => hp x),
      intervalIntegral.integral_finsetSum]
    · refine Finset.sum_congr rfl (fun k _ => ?_)
      rw [intervalIntegral.integral_const_mul]
    · intro k _
      apply Continuous.intervalIntegrable
      fun_prop

/-- Rescaling `x = t u` of a partial-cell moment. -/
theorem integral_pow_exp_scale (κ t : ℝ) (k : ℕ) :
    (∫ x in (0 : ℝ)..t, (x : ℂ) ^ k *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) =
      (t : ℂ) ^ (k + 1) * ∫ u in (0 : ℝ)..1, (u : ℂ) ^ k *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((κ * t : ℝ) : ℂ) * (u : ℂ))) := by
  rcases eq_or_ne t 0 with rfl | ht
  · simp
  set f : ℝ → ℂ := fun x => (x : ℂ) ^ k *
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) with hf
  have h := intervalIntegral.integral_comp_mul_left f (a := 0) (b := 1) ht
  simp only [mul_zero, mul_one] at h
  have htc : (t : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr ht
  have h2 : (∫ x in (0 : ℝ)..t, f x) = (t : ℂ) * ∫ u in (0 : ℝ)..1, f (t * u) := by
    rw [h, Complex.real_smul]
    field_simp
  have h3 : ∀ u : ℝ, f (t * u) = (t : ℂ) ^ k * ((u : ℂ) ^ k *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((κ * t : ℝ) : ℂ) * (u : ℂ)))) := by
    intro u
    have e : 2 * (Real.pi : ℂ) * Complex.I * ((κ * (t * u) : ℝ) : ℂ) =
        2 * (Real.pi : ℂ) * Complex.I * (((κ * t : ℝ) : ℂ) * (u : ℂ)) := by
      push_cast; ring
    simp only [hf]
    rw [e]
    push_cast
    rw [mul_pow]
    ring
  rw [h2, intervalIntegral.integral_congr (fun u _ => h3 u),
    intervalIntegral.integral_const_mul]
  ring

/-- Fractional cell `[0,t]`, `0 ≤ t ≤ 1`: polynomial approximation of the moment. -/
theorem frac_cell_poly (κ ρ t : ℝ) (s N : ℕ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (hκ : |κ| ≤ ρ) (hN : 4 * Real.pi * ρ ≤ (N : ℝ) + 1) :
    ‖(∫ x in (0 : ℝ)..t, (x : ℂ) ^ s *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) -
        (t : ℂ) ^ (s + 1) * ∑ m ∈ Finset.range N,
          (2 * (Real.pi : ℂ) * Complex.I * ((κ * t : ℝ) : ℂ)) ^ m / (m.factorial : ℂ) *
            (1 / ((s : ℂ) + m + 1))‖ ≤
      t ^ (s + 1) * (2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ)) := by
  rw [integral_pow_exp_scale, ← mul_sub, norm_mul, norm_pow, Complex.norm_real,
    Real.norm_eq_abs, abs_of_nonneg ht0]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  apply cross_term_poly (κ * t) ρ s N _ hN
  rw [abs_mul, abs_of_nonneg ht0]
  calc |κ| * t ≤ |κ| * 1 := mul_le_mul_of_nonneg_left ht1 (abs_nonneg κ)
    _ ≤ ρ := by linarith

end ThreeTen
end DirichletDivisor
