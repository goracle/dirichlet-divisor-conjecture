module

public import DirichletDivisor.FrequencyLocalized.AiryI2MassBound
public import DirichletDivisor.FrequencyLocalized.QuadI2Final

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `I₂` region

`quad_I2_assemble` replaces the `I₂` integral by `i2AiryP`, a finite combination of (5.27)
integrals; `i2AiryP_approx` then evaluates that combination.  `quad_I2_region` is the composition,
and `quad_I2_region_closed` states it with the closed-form mass bound.

No window partition is needed: `quad_I2_assemble` already holds on an arbitrary `[a, b]`, since the
`I₂` route expands the inner `x`-integral rather than an inverse power of `α₁ - θy`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem i2Wt_eq (c η4 η3 η0 : ℝ) (j : ℕ) (y : ℝ) :
    i2Wt c η4 η3 η0 j y = (y : ℂ) ^ j * airyPhase c η4 η3 η0 y := rfl

/-- **The `I₂` region, evaluated.** -/
theorem quad_I2_region (c η4 η3 η0 β w p q a b Y ρ ε : ℝ) (j T N : ℕ) (hab : a ≤ b)
    (hw : 0 ≤ w) (hY : ∀ y ∈ Set.Icc a b, |y| ≤ Y)
    (hρ : ∀ y ∈ Set.Icc a b, |p + q * y| ≤ ρ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * ρ ≤ (N : ℝ) + 1) (hε : 0 ≤ ε)
    (hA : ∀ (r : ℝ) (i : ℕ), AiryApprox c η4 (η3 + r * q) (η0 + r * p) (j + i) a b ε) :
    ∃ v : ℂ, ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ)) - v‖ ≤
      (Y ^ j * i2XErr β w ρ T N) * (b - a) + i2AiryMass β w p q T N ε := by
  obtain ⟨v, hv⟩ := i2AiryP_approx c η4 η3 η0 a b j β w p q T N ε hε hA
  refine ⟨v, ?_⟩
  have hassemble := quad_I2_assemble c η4 η3 η0 β w p q a b Y ρ j T N hab hw hY hρ hT hN
  have hsplit : ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ)) - v‖ ≤
      ‖(∫ y in a..b, i2Wt c η4 η3 η0 j y *
          ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ)) -
        i2AiryP c η4 η3 η0 a b j β w p q T N‖ +
        ‖i2AiryP c η4 η3 η0 a b j β w p q T N - v‖ := by
    simpa [i2Wt] using norm_sub_le_norm_sub_add_norm_sub
      (∫ y in a..b, i2Wt c η4 η3 η0 j y *
        ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ))
      (i2AiryP c η4 η3 η0 a b j β w p q T N) v
  exact hsplit.trans (add_le_add hassemble hv)

/-- The same with the closed-form mass bound. -/
theorem quad_I2_region_closed (c η4 η3 η0 β w p q a b Y ρ ε : ℝ) (j T N : ℕ) (hab : a ≤ b)
    (hw : 0 ≤ w) (hY : ∀ y ∈ Set.Icc a b, |y| ≤ Y)
    (hρ : ∀ y ∈ Set.Icc a b, |p + q * y| ≤ ρ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * ρ ≤ (N : ℝ) + 1) (hε : 0 ≤ ε)
    (hA : ∀ (r : ℝ) (i : ℕ), AiryApprox c η4 (η3 + r * q) (η0 + r * p) (j + i) a b ε) :
    ∃ v : ℂ, ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ)) - v‖ ≤
      (Y ^ j * i2XErr β w ρ T N) * (b - a) +
        ((⌊w⌋₊ : ℝ) + 1) * Real.exp (2 * Real.pi * |β| * (1 + w) ^ 2) *
          (ε * Real.exp (2 * Real.pi * (|q| + |p|))) := by
  obtain ⟨v, hv⟩ := quad_I2_region c η4 η3 η0 β w p q a b Y ρ ε j T N hab hw hY hρ hT hN hε hA
  refine ⟨v, hv.trans ?_⟩
  have hmass := i2AiryMass_le β w p q T N ε hε hw
  linarith

end ThreeTen
end DirichletDivisor
