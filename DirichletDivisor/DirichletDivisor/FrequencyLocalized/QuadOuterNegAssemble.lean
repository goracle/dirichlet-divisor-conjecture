module

public import DirichletDivisor.FrequencyLocalized.QuadOuterPosAssemble

@[expose] public section

set_option linter.style.whitespace false

/-!
# Outer piece with `α - θy ≤ -g < 0`: the whole piece is small

On such a piece `V(α-θy,β)` has no Airy main term, so the piece integral is bounded by the
leading-term replacement error plus the trivial bound `K^j (b-a)/(2π g)`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadOuter_neg_piece_small (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg : 0 < g)
    (hgap : ∀ y ∈ Set.uIcc a b, α - θ * y ≤ -g) :
    ‖∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) * (b - a) +
        K ^ j * (1 / (2 * Real.pi * g)) * (b - a) := by
  set f : ℝ → ℂ := fun y =>
    ((y : ℂ) ^ j) *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3)) with hf
  set S : ℝ → ℂ := fun y =>
    1 / (2 * (Real.pi : ℂ) * Complex.I * (((α - θ * y : ℝ)) : ℂ)) with hS
  have hrep := quadOuter_leading_replace α β θ c K j hβ hK a b g ha hab hbK hg hgap
  have hsm := quadOuter_smooth_integral_le α θ g (K ^ j) f a b hab hg (by positivity)
    (fun y hy => le_abs.mpr (Or.inr (by have := hgap y hy; linarith)))
    (fun y hy => by
      have hy0 : 0 ≤ y := by
        rw [Set.uIcc_of_le hab] at hy; exact ha.trans hy.1
      have hyK : y ≤ K := by
        rw [Set.uIcc_of_le hab] at hy; exact hy.2.trans hbK
      rw [hf]
      show ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))‖ ≤ K ^ j
      rw [norm_mul, quadOuter_cubic_phase_norm, mul_one, norm_pow, Complex.norm_real,
        Real.norm_eq_abs, abs_of_nonneg hy0]
      exact pow_le_pow_left₀ hy0 hyK j)
  have hL : (∫ y in a..b, f y * quadLeadingTerm α θ y) = -∫ y in a..b, f y * S y := by
    rw [← intervalIntegral.integral_neg]
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    simp only [quadLeadingTerm, hS, Complex.ofReal_neg, mul_neg, div_neg]
  have hL' : ‖∫ y in a..b, f y * quadLeadingTerm α θ y‖ ≤
      K ^ j * (1 / (2 * Real.pi * g)) * (b - a) := by
    rw [hL, norm_neg]; exact hsm
  show ‖∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β‖ ≤ _
  calc
    _ = ‖((∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          ∫ y in a..b, f y * quadLeadingTerm α θ y) +
        ∫ y in a..b, f y * quadLeadingTerm α θ y‖ := by rw [sub_add_cancel]
    _ ≤ ‖(∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          ∫ y in a..b, f y * quadLeadingTerm α θ y‖ +
        ‖∫ y in a..b, f y * quadLeadingTerm α θ y‖ := norm_add_le _ _
    _ ≤ _ := add_le_add hrep hL'

end ThreeTen
end DirichletDivisor
