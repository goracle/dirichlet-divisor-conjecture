module

public import DirichletDivisor.FrequencyLocalized.QuadAiryRecentre
public import DirichletDivisor.FrequencyLocalized.CubicSaddleTwoSided

@[expose] public section

set_option linter.style.whitespace false

/-!
# Bridge: the recentred Airy integrand is a finite sum of `saddleIntegrand`s

At the saddle `y0` of the phase (`η₃' = 3c y0² + 2η₄ y0 + η₃ = 0`) with `η₄' = 3c y0 + η₄ = -β < 0`,
the recentred integrand `(y0+u)^j e(c u³ + η₄' u² + η₃' u + η₀')` equals
`e(η₀') · Σ_i C(j,i) y0^{j-i} · saddleIntegrand i c β u`, the form handled by
`saddle_two_sided_error`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airy_saddle_bridge_pt (c β p q η0 y0 : ℝ) (hp : p = -β) (hq : q = 0) (j : ℕ) (u : ℝ) :
    (((y0 + u : ℝ) : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (u : ℂ) ^ 3 + (p : ℂ) * (u : ℂ) ^ 2 + (q : ℂ) * (u : ℂ) + (η0 : ℂ))) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
        ∑ i ∈ Finset.range (j + 1),
          (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) * saddleIntegrand i c β (u : ℂ) := by
  subst hp hq
  have hexp :
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (u : ℂ) ^ 3 + ((-β : ℝ) : ℂ) * (u : ℂ) ^ 2 + ((0 : ℝ) : ℂ) * (u : ℂ) +
            (η0 : ℂ))) =
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (u : ℂ) ^ 3 - (β : ℂ) * (u : ℂ) ^ 2)) := by
    rw [← Complex.exp_add]
    congr 1
    push_cast
    ring
  have hbin : (((y0 + u : ℝ) : ℂ) ^ j) =
      ∑ i ∈ Finset.range (j + 1), (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) * (u : ℂ) ^ i := by
    push_cast
    rw [add_comm, add_pow]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hexp, hbin, Finset.sum_mul, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  unfold saddleIntegrand
  ring

theorem airy_saddle_bridge_integral (c β p q η0 y0 A B : ℝ) (hp : p = -β) (hq : q = 0)
    (j : ℕ) :
    (∫ u in A..B,
        (((y0 + u : ℝ) : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (u : ℂ) ^ 3 + (p : ℂ) * (u : ℂ) ^ 2 + (q : ℂ) * (u : ℂ) + (η0 : ℂ)))) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
        ∑ i ∈ Finset.range (j + 1),
          (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
            ∫ u in A..B, saddleIntegrand i c β (u : ℂ) := by
  have hcont : ∀ i : ℕ, Continuous fun u : ℝ => saddleIntegrand i c β (u : ℂ) := fun i =>
    (saddleIntegrand_differentiable i c β).continuous.comp Complex.continuous_ofReal
  calc
    _ = ∫ u in A..B, Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) * saddleIntegrand i c β (u : ℂ) :=
      intervalIntegral.integral_congr (fun u _ => airy_saddle_bridge_pt c β p q η0 y0 hp hq j u)
    _ = _ := by
      rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_finset_sum]
      · congr 1
        apply Finset.sum_congr rfl
        intro i _
        rw [intervalIntegral.integral_const_mul]
      · intro i _
        exact ((hcont i).const_mul _).intervalIntegrable _ _

end ThreeTen
end DirichletDivisor
