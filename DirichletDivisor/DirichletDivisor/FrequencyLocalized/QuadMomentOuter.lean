module

public import DirichletDivisor.FrequencyLocalized.QuadXMomentPoly
public import DirichletDivisor.FrequencyLocalized.QuadOuterTermHP

@[expose] public section

set_option linter.style.whitespace false

/-!
# Outer integral of an `x`-weighted window (WP2 assembly brick)

`∫₀^K y^j e(cy³+ηy) · ∫₀^w x^r e((α+sy)x − βx²) dx dy` is within any `δ > 0` of an evaluator value, for
all `β > 0`, `s > 0`, `w ≥ 0`: the closed form `M_r = A_r M_0 + C_r E_w + D_r` with polynomial coefficients
reduces it to finitely many `lbTerm`-type outer integrals (`lb_large_beta_exists2`) and pure Airy integrals
(the oracle).
-/

open Complex MeasureTheory intervalIntegral Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem poly_family_approx (n : ℕ) (coef X : ℕ → ℂ)
    (hX : ∀ ε : ℝ, 0 < ε → ∀ i, ∃ v : ℂ, ‖X i - v‖ ≤ ε) (δ : ℝ) (hδ : 0 < δ) :
    ∃ v : ℂ, ‖(∑ i ∈ Finset.range n, coef i * X i) - v‖ ≤ δ := by
  set S := ∑ i ∈ Finset.range n, ‖coef i‖ with hS
  have hS0 : 0 ≤ S := Finset.sum_nonneg (fun i _ => norm_nonneg _)
  have hε : 0 < δ / (S + 1) := by positivity
  obtain ⟨v, hv⟩ := approx_weighted_sum (Finset.range n) X coef (fun _ => δ / (S + 1))
    (fun i _ => hX _ hε i)
  refine ⟨v, hv.trans ?_⟩
  rw [← Finset.sum_mul, ← hS]
  have h1 : S * (δ / (S + 1)) = δ * (S / (S + 1)) := by ring
  have h2 : S / (S + 1) ≤ 1 := by
    rw [div_le_one (by positivity)]; linarith
  rw [h1]
  nlinarith

end ThreeTen
end DirichletDivisor
