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
      rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_finsetSum]
      · congr 1
        apply Finset.sum_congr rfl
        intro i _
        rw [intervalIntegral.integral_const_mul]
      · intro i _
        exact ((hcont i).const_mul _).intervalIntegrable _ _

/-- Real saddle of the cubic phase when the discriminant is positive: the root with
`3 c y0 + η₄ = -β`, `β = √(η₄² - 3 c η₃) > 0`. -/
theorem airy_saddle_exists (c η4 η3 : ℝ) (hc : c ≠ 0) (hD : 0 < η4 ^ 2 - 3 * c * η3) :
    ∃ y0 β : ℝ, 0 < β ∧ β ^ 2 = η4 ^ 2 - 3 * c * η3 ∧ 3 * c * y0 + η4 = -β ∧
      3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0 := by
  set s := Real.sqrt (η4 ^ 2 - 3 * c * η3) with hsdef
  have hspos : 0 < s := Real.sqrt_pos.2 hD
  have hs : s ^ 2 = η4 ^ 2 - 3 * c * η3 := Real.sq_sqrt hD.le
  have h3c : 3 * c ≠ 0 := mul_ne_zero (by norm_num) hc
  have h : 3 * c * ((-η4 - s) / (3 * c)) = -η4 - s := by
    field_simp
  refine ⟨(-η4 - s) / (3 * c), s, hspos, hs, by linarith, ?_⟩
  have key : 3 * c * (3 * c * ((-η4 - s) / (3 * c)) ^ 2 +
      2 * η4 * ((-η4 - s) / (3 * c)) + η3) = 0 := by
    linear_combination (3 * c * ((-η4 - s) / (3 * c)) + η4 - s) * h + hs
  rcases mul_eq_zero.1 key with h0 | h0
  · exact absurd h0 h3c
  · exact h0

/-- The (5.27) integral at a real saddle, as a finite sum of `saddleIntegrand` integrals. -/
theorem airy_integral_saddle_form (c η4 η3 η0 y0 β : ℝ) (hp : 3 * c * y0 + η4 = -β)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (j : ℕ) (a b : ℝ) :
    (∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
        ∑ i ∈ Finset.range (j + 1),
          (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
            ∫ u in (a - y0)..(b - y0), saddleIntegrand i c β (u : ℂ) := by
  rw [airyPhaseTerm_integral_recentre]
  exact airy_saddle_bridge_integral c β _ _ _ y0 _ _ hp hq j

end ThreeTen
end DirichletDivisor
