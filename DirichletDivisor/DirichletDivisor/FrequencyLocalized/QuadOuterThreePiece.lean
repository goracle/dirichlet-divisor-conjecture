module

public import DirichletDivisor.FrequencyLocalized.QuadOuterTrivialBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# Three-piece assembly of the outer `y`-integral

Splitting `[a,d]` as `[a,b] ∪ [b,c] ∪ [c,d]` with
* `α - θy ≤ -g₁` on `[a,b]` (the whole piece is small),
* an arbitrary short middle piece `[b,c]` (trivial bound `K^j (4/√β)(c-b)`),
* `α - θy ≥ g₂` on `[c,d]` (`V` is replaced by `2 e((α-θy)²/4β) F∞`),
the full outer integral equals the Airy-type main term on `[c,d]` up to the sum of the three
piece errors.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Abstract additivity step. -/
theorem outer_three_piece_split (F G : ℝ → ℂ) (a b c d : ℝ)
    (hab : a ≤ b) (hbc : b ≤ c) (hcd : c ≤ d)
    (h1 : IntervalIntegrable F volume a b) (h2 : IntervalIntegrable F volume b c)
    (h3 : IntervalIntegrable F volume c d) :
    ‖(∫ y in a..d, F y) - ∫ y in c..d, G y‖ ≤
      ‖∫ y in a..b, F y‖ + ‖∫ y in b..c, F y‖ +
        ‖(∫ y in c..d, F y) - ∫ y in c..d, G y‖ := by
  have e1 : (∫ y in a..c, F y) = (∫ y in a..b, F y) + ∫ y in b..c, F y :=
    (intervalIntegral.integral_add_adjacent_intervals h1 h2).symm
  have h12 : IntervalIntegrable F volume a c := h1.trans h2
  have e2 : (∫ y in a..d, F y) = (∫ y in a..c, F y) + ∫ y in c..d, F y :=
    (intervalIntegral.integral_add_adjacent_intervals h12 h3).symm
  have e3 : (∫ y in a..d, F y) - ∫ y in c..d, G y =
      ((∫ y in a..b, F y) + ∫ y in b..c, F y) +
        ((∫ y in c..d, F y) - ∫ y in c..d, G y) := by
    rw [e2, e1]; ring
  rw [e3]
  refine (norm_add_le _ _).trans ?_
  have := norm_add_le (∫ y in a..b, F y) (∫ y in b..c, F y)
  linarith [norm_nonneg ((∫ y in c..d, F y) - ∫ y in c..d, G y)]

theorem quadOuter_three_piece (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b b' d g₁ g₂ : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbb' : b ≤ b') (hb'd : b' ≤ d)
    (hdK : d ≤ K) (hg₁ : 0 < g₁) (hg₂ : 0 < g₂)
    (hneg : ∀ y ∈ Set.uIcc a b, α - θ * y ≤ -g₁)
    (hpos : ∀ y ∈ Set.uIcc b' d, g₂ ≤ α - θ * y) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in b'..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₁ / (2 * β)) ^ 3) * (b - a) +
        K ^ j * (1 / (2 * Real.pi * g₁)) * (b - a)) +
      K ^ j * (4 / Real.sqrt β) * (b' - b) +
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₂ / (2 * β)) ^ 3) * (d - b') +
        K ^ j * (1 / (2 * Real.pi * g₂)) * (d - b')) := by
  have hsplit := outer_three_piece_split
    (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        quadHalfLineValue (α - θ * y) β)
    (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β))
    a b b' d hab hbb' hb'd
    (quadOuterExact_intervalIntegrable α β θ c j a b)
    (quadOuterExact_intervalIntegrable α β θ c j b b')
    (quadOuterExact_intervalIntegrable α β θ c j b' d)
  have hn := quadOuter_neg_piece_small α β θ c K j hβ hK a b g₁ ha hab (hbb'.trans (hb'd.trans hdK))
    hg₁ hneg
  have ht := quadOuter_trivial_piece_le α β θ c K j hβ hK b b' (ha.trans hab) hbb'
    (hb'd.trans hdK)
  have hp := quadOuter_pos_reduce_to_airy α β θ c K j hβ hK b' d g₂
    ((ha.trans hab).trans hbb') hb'd hdK hg₂ hpos
  refine hsplit.trans ?_
  linarith

/-- Mirror of `outer_three_piece_split`: the main term lives on the first piece. -/
theorem outer_three_piece_split_rev (F G : ℝ → ℂ) (a b c d : ℝ)
    (h1 : IntervalIntegrable F volume a b) (h2 : IntervalIntegrable F volume b c)
    (h3 : IntervalIntegrable F volume c d) :
    ‖(∫ y in a..d, F y) - ∫ y in a..b, G y‖ ≤
      ‖(∫ y in a..b, F y) - ∫ y in a..b, G y‖ + ‖∫ y in b..c, F y‖ +
        ‖∫ y in c..d, F y‖ := by
  have h23 : IntervalIntegrable F volume b d := h2.trans h3
  have e1 : (∫ y in a..d, F y) = (∫ y in a..b, F y) + ∫ y in b..d, F y :=
    (intervalIntegral.integral_add_adjacent_intervals h1 h23).symm
  have e2 : (∫ y in b..d, F y) = (∫ y in b..c, F y) + ∫ y in c..d, F y :=
    (intervalIntegral.integral_add_adjacent_intervals h2 h3).symm
  have e3 : (∫ y in a..d, F y) - ∫ y in a..b, G y =
      ((∫ y in a..b, F y) - ∫ y in a..b, G y) +
        ((∫ y in b..c, F y) + ∫ y in c..d, F y) := by
    rw [e1, e2]; ring
  rw [e3]
  refine (norm_add_le _ _).trans ?_
  have := norm_add_le (∫ y in b..c, F y) (∫ y in c..d, F y)
  linarith [norm_nonneg ((∫ y in a..b, F y) - ∫ y in a..b, G y)]

/-- Orientation `θ > 0`: the `α-θy ≥ g₂` piece comes first, the negative piece last. -/
theorem quadOuter_three_piece_rev (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b b' d g₁ g₂ : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbb' : b ≤ b') (hb'd : b' ≤ d)
    (hdK : d ≤ K) (hg₁ : 0 < g₁) (hg₂ : 0 < g₂)
    (hpos : ∀ y ∈ Set.uIcc a b, g₂ ≤ α - θ * y)
    (hneg : ∀ y ∈ Set.uIcc b' d, α - θ * y ≤ -g₁) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₂ / (2 * β)) ^ 3) * (b - a) +
        K ^ j * (1 / (2 * Real.pi * g₂)) * (b - a)) +
      K ^ j * (4 / Real.sqrt β) * (b' - b) +
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₁ / (2 * β)) ^ 3) * (d - b') +
        K ^ j * (1 / (2 * Real.pi * g₁)) * (d - b')) := by
  have hsplit := outer_three_piece_split_rev
    (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        quadHalfLineValue (α - θ * y) β)
    (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β))
    a b b' d
    (quadOuterExact_intervalIntegrable α β θ c j a b)
    (quadOuterExact_intervalIntegrable α β θ c j b b')
    (quadOuterExact_intervalIntegrable α β θ c j b' d)
  have hp := quadOuter_pos_reduce_to_airy α β θ c K j hβ hK a b g₂ ha hab
    (hbb'.trans (hb'd.trans hdK)) hg₂ hpos
  have ht := quadOuter_trivial_piece_le α β θ c K j hβ hK b b' (ha.trans hab) hbb'
    (hb'd.trans hdK)
  have hn := quadOuter_neg_piece_small α β θ c K j hβ hK b' d g₁
    (((ha.trans hab).trans hbb')) hb'd hdK hg₁ hneg
  refine hsplit.trans ?_
  linarith

end ThreeTen
end DirichletDivisor
