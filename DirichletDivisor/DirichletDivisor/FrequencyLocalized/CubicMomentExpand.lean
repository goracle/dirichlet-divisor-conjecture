module

public import DirichletDivisor.FrequencyLocalized.CubicNearTaylor

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase-free moments `∫ F x^l (x - x₀)^r` as pure `x`-power moments (WP C5)

Binomial expansion of `(x - x₀)^r` turns each centred moment of `CubicNearTaylor` into a finite
combination of the zero-frequency integrals `∫ F x^{l+i}` handled in `CubicZeroFreq`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Binomial expansion of a centred moment into plain `x`-power moments. -/
theorem moment_shift_expand (n l r : ℕ) (a b w z x₀ : ℝ) :
    ∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * ((x : ℂ) - (x₀ : ℂ)) ^ r) =
      ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i) *
        ∫ x in w..z, quadSumF n a b x * ((x : ℂ) ^ (l + i)) := by
  have hF := quadSumF_continuous n a b
  have hterm : ∀ i : ℕ,
      Continuous fun x : ℝ => quadSumF n a b x * ((x : ℂ) ^ (l + i)) := fun i => by
    have : Continuous fun x : ℝ => ((x : ℂ)) ^ (l + i) := by fun_prop
    exact hF.mul this
  have e : ∀ x : ℝ, quadSumF n a b x * (((x : ℂ)) ^ l * ((x : ℂ) - (x₀ : ℂ)) ^ r) =
      ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i) *
        (quadSumF n a b x * ((x : ℂ) ^ (l + i))) := by
    intro x
    rw [sub_eq_add_neg, add_pow, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  simp only [e]
  first
    | rw [intervalIntegral.integral_finset_sum]
    | rw [intervalIntegral.integral_finsetSum]
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [intervalIntegral.integral_const_mul]
  · intro i _
    exact (continuous_const.mul (hterm i)).intervalIntegrable _ _

/-- The near-part Taylor approximant as a combination of plain `x`-power moments. -/
theorem near_taylor_integral_expand_pow (n l D : ℕ) (a b t w z x₀ : ℝ) :
    (∫ x in w..z, quadSumF n a b x *
          (((x : ℂ)) ^ l * (unitPhase (t * x₀) * unitPhaseTaylor D (t * (x - x₀))))) =
      unitPhase (t * x₀) * ∑ r ∈ range D,
        ((2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)) *
          ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i) *
            ∫ x in w..z, quadSumF n a b x * ((x : ℂ) ^ (l + i)) := by
  rw [near_taylor_integral_expand]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [moment_shift_expand]

end ThreeTen
end DirichletDivisor
