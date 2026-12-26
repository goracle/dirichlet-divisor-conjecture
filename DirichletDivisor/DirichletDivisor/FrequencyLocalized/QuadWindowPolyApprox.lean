module

public import DirichletDivisor.FrequencyLocalized.QuadEdgePolyOracle

@[expose] public section

set_option linter.style.whitespace false

/-!
# Polynomially weighted window outer integral at any accuracy (WP2 brick)

`∫₀^K P(y) · quadOuterTermLin η α β θ c w 0 y dy` (with `P` a polynomial) is within any `δ > 0` of an evaluator
value, for `β > 0`, `w ≥ 0`, `θ < 0`: monomials `y^i` shift the index `j`, and each term is
`lemma55_large_beta_neg_hp`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem window_poly_weight_approx (η α β θ c K w δ : ℝ) (j n : ℕ) (a : ℕ → ℂ)
    (hβ : 0 < β) (hK : 0 ≤ K) (hw : 0 ≤ w) (hθ : θ < 0) (hδ : 0 < δ) :
    ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K,
        (∑ i ∈ Finset.range n, a i * (y : ℂ) ^ i) * quadOuterTermLin η α β θ c w j y) - v‖ ≤ δ := by
  have hint : ∀ i : ℕ, IntervalIntegrable
      (fun y : ℝ => a i * quadOuterTermLin η α β θ c w (j + i) y) volume 0 K := fun i =>
    ((quadOuterTerm_continuousLin η α β θ c w (j + i)).const_smul (a i)).intervalIntegrable _ _
  have heq : (fun y : ℝ => (∑ i ∈ Finset.range n, a i * (y : ℂ) ^ i) *
        quadOuterTermLin η α β θ c w j y) =
      fun y => ∑ i ∈ Finset.range n, a i * quadOuterTermLin η α β θ c w (j + i) y := by
    funext y
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    simp only [quadOuterTermLin]
    ring
  rw [heq, intervalIntegral.integral_finsetSum (fun i _ => hint i)]
  simp only [intervalIntegral.integral_const_mul]
  exact poly_family_approx n a
    (fun i => ∫ y in (0 : ℝ)..K, quadOuterTermLin η α β θ c w (j + i) y)
    (fun ε hε i => lemma55_large_beta_neg_hp η α β θ c K w ε (j + i) hβ hK hw hθ hε) δ hδ

end ThreeTen
end DirichletDivisor
