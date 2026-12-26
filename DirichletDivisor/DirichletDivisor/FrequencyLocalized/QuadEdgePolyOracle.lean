module

public import DirichletDivisor.FrequencyLocalized.QuadMomentOuter
public import DirichletDivisor.FrequencyLocalized.Lemma55LargeBand

@[expose] public section

set_option linter.style.whitespace false

/-!
# Polynomially weighted Airy integrals at any accuracy (WP2 brick)

`∫₀^K P(y) · airyPhaseTerm c η4 η3 η0 j y dy` with `P` a polynomial of bounded degree is within any `δ > 0`
of an evaluator value: expand `P` in monomials and use the Airy contract (`airyContract_of_bounded`) for each
`j + i`.  This disposes of the edge-phase and constant pieces of the `x`-moment closed form.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airy_monomial_family_approx (c η4 η3 η0 : ℝ) (j n : ℕ) (a : ℕ → ℂ) (K δ : ℝ)
    (hK : 0 ≤ K) (hδ : 0 < δ) :
    ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K,
        (∑ i ∈ Finset.range n, a i * (y : ℂ) ^ i) * airyPhaseTerm c η4 η3 η0 j y) - v‖ ≤ δ := by
  have hint : ∀ i : ℕ, IntervalIntegrable (fun y : ℝ => a i * airyPhaseTerm c η4 η3 η0 (j + i) y)
      volume 0 K := fun i =>
    ((airyPhaseTerm_continuous c η4 η3 η0 (j + i)).const_smul (a i)).intervalIntegrable _ _
  have heq : (fun y : ℝ => (∑ i ∈ Finset.range n, a i * (y : ℂ) ^ i) * airyPhaseTerm c η4 η3 η0 j y) =
      fun y => ∑ i ∈ Finset.range n, a i * airyPhaseTerm c η4 η3 η0 (j + i) y := by
    funext y
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    simp only [airyPhaseTerm]
    ring
  rw [heq, intervalIntegral.integral_finsetSum (fun i _ => hint i)]
  simp only [intervalIntegral.integral_const_mul]
  exact poly_family_approx n a (fun i => ∫ y in (0 : ℝ)..K, airyPhaseTerm c η4 η3 η0 (j + i) y)
    (fun ε hε i => airyContract_of_bounded c η4 η3 η0 ε (j + i) hε 0 K le_rfl hK) δ hδ

end ThreeTen
end DirichletDivisor
