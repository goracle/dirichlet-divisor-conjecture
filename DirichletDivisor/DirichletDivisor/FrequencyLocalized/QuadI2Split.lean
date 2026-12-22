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
    rw [e, mul_add, Complex.exp_add, Complex.ofReal_add, add_pow, Finset.sum_mul,
      Finset.sum_mul]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    ring
  rw [h1, intervalIntegral.integral_congr (fun x _ => hp x),
    intervalIntegral.integral_finsetSum]
  · refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [intervalIntegral.integral_const_mul]
  · intro k _
    apply Continuous.intervalIntegrable
    fun_prop

end ThreeTen
end DirichletDivisor
