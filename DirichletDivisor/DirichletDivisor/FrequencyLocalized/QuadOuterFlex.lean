module

public import DirichletDivisor.FrequencyLocalized.QuadOuterLin

@[expose] public section

set_option linter.style.whitespace false

/-!
# One outer term, three pieces, pieces allowed to be empty

`quadOuter_three_pieceLin` asks the beneath/far hypotheses on *closed* intervals, so it cannot be
used when a transition point lies outside `[0, K]` and the corresponding piece is empty.  Here the
hypotheses only apply to non-degenerate pieces.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory

theorem quadOuter_three_piece_flexLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b b' d g₁ g₂ : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbb' : b ≤ b') (hb'd : b' ≤ d)
    (hdK : d ≤ K) (hg₁ : 0 < g₁) (hg₂ : 0 < g₂)
    (hneg : a < b → ∀ y ∈ Set.uIcc a b, α - θ * y ≤ -g₁)
    (hpos : b' < d → ∀ y ∈ Set.uIcc b' d, g₂ ≤ α - θ * y) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in b'..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₁ / (2 * β)) ^ 3) * (b - a) +
        K ^ j * (1 / (2 * Real.pi * g₁)) * (b - a)) +
      K ^ j * (4 / Real.sqrt β) * (b' - b) +
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₂ / (2 * β)) ^ 3) * (d - b') +
        K ^ j * (1 / (2 * Real.pi * g₂)) * (d - b')) := by
  have hsplit := outer_three_piece_splitLin η
    (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β)
    (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β))
    a b b' d hab hbb' hb'd
    (quadOuterExact_intervalIntegrableLin η α β θ c j a b)
    (quadOuterExact_intervalIntegrableLin η α β θ c j b b')
    (quadOuterExact_intervalIntegrableLin η α β θ c j b' d)
  have hn : ‖∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₁ / (2 * β)) ^ 3) * (b - a) +
        K ^ j * (1 / (2 * Real.pi * g₁)) * (b - a) := by
    rcases hab.lt_or_eq with h | h
    · exact quadOuter_neg_piece_smallLin η α β θ c K j hβ hK a b g₁ ha hab
        (hbb'.trans (hb'd.trans hdK)) hg₁ (hneg h)
    · subst h; simp
  have ht := quadOuter_trivial_piece_leLin η α β θ c K j hβ hK b b' (ha.trans hab) hbb'
    (hb'd.trans hdK)
  have hp : ‖(∫ y in b'..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in b'..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₂ / (2 * β)) ^ 3) * (d - b') +
        K ^ j * (1 / (2 * Real.pi * g₂)) * (d - b') := by
    rcases hb'd.lt_or_eq with h | h
    · exact quadOuter_pos_reduce_to_airyLin η α β θ c K j hβ hK b' d g₂
        ((ha.trans hab).trans hbb') hb'd hdK hg₂ (hpos h)
    · subst h; simp
  refine hsplit.trans ?_
  linarith

end ThreeTen
end DirichletDivisor
