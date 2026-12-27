module

public import DirichletDivisor.FrequencyLocalized.QuadWindowCut
public import DirichletDivisor.FrequencyLocalized.Lemma55LargeSharp

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5 for `β ≥ L` on the whole range, `θ > 0`, with the value explicit
The value is piecewise (`0` on the small branches, `winVal` on the stationary/far/high branches),
with the cut `g = quadCut β θ K`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The window value `2F·z₁ − X·(2F·z₂)`. -/
noncomputable def winVal (β α w : ℝ) (z1 z2 : ℂ) : ℂ :=
  2 * fresnelInf β * z1 -
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
      (2 * fresnelInf β * z2)

theorem winVal_err (β α w : ℝ) (I A1 A2 V1 V2 : ℂ) (e εA : ℝ)
    (hE : ‖I - winVal β α w A1 A2‖ ≤ e) (h1 : ‖A1 - V1‖ ≤ εA) (h2 : ‖A2 - V2‖ ≤ εA) :
    ‖I - winVal β α w V1 V2‖ ≤ e + 4 * ‖fresnelInf β‖ * εA := by
  set F : ℂ := fresnelInf β with hF
  set X : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ))
    with hXdef
  have hX : ‖X‖ = 1 := by rw [hXdef]; exact phase_norm_one (α * w - β * w ^ 2)
  have hb1 : ‖2 * F * (A1 - V1)‖ ≤ 2 * ‖F‖ * εA := by
    calc ‖2 * F * (A1 - V1)‖ = 2 * ‖F‖ * ‖A1 - V1‖ := by
          rw [norm_mul, norm_mul]; norm_num
      _ ≤ 2 * ‖F‖ * εA := mul_le_mul_of_nonneg_left h1 (by positivity)
  have hb2 : ‖X * (2 * F * (A2 - V2))‖ ≤ 2 * ‖F‖ * εA := by
    calc ‖X * (2 * F * (A2 - V2))‖ = 2 * ‖F‖ * ‖A2 - V2‖ := by
          rw [norm_mul, norm_mul, norm_mul, hX]; norm_num
      _ ≤ 2 * ‖F‖ * εA := mul_le_mul_of_nonneg_left h2 (by positivity)
  unfold winVal at hE ⊢
  rw [← hF, ← hXdef] at hE ⊢
  have hdiff : I - (2 * F * V1 - X * (2 * F * V2)) =
      (I - (2 * F * A1 - X * (2 * F * A2))) +
        (2 * F * (A1 - V1) - X * (2 * F * (A2 - V2))) := by ring
  rw [hdiff]
  have hsum : ‖2 * F * (A1 - V1) - X * (2 * F * (A2 - V2))‖ ≤ 2 * ‖F‖ * εA + 2 * ‖F‖ * εA :=
    le_trans (norm_sub_le _ _) (add_le_add hb1 hb2)
  have htri := norm_add_le (I - (2 * F * A1 - X * (2 * F * A2)))
    (2 * F * (A1 - V1) - X * (2 * F * (A2 - V2)))
  linarith

/-- The far window `[a,d]`, value explicit. -/
theorem quadWindow_far_value (η α β θ c K w εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (g1 g2 a d : ℝ) (hg1 : 0 < g1) (hg2 : 0 < g2) (ha : 0 ≤ a) (had : a ≤ d) (hdK : d ≤ K)
    (hfar1 : ∀ y ∈ Set.uIcc a d, g1 ≤ α - θ * y)
    (hfar2 : ∀ y ∈ Set.uIcc a d, g2 ≤ (α - 2 * β * w) - θ * y) (V1 V2 : ℝ → ℝ → ℂ)
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → ‖(∫ y in p..q,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y) - V1 p q‖ ≤ εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → ‖(∫ y in p..q,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
        ((α - 2 * β * w) ^ 2 / (4 * β)) j y) - V2 p q‖ ≤ εA) :
    ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) - winVal β α w (V1 a d) (V2 a d)‖ ≤
      (quadFarErr β g1 K j (d - a) + quadFarErr β g2 K j (d - a)) + 4 * ‖fresnelInf β‖ * εA :=
  winVal_err β α w _ _ _ _ _ _ εA
    (quadWindow_far_reduce η α β θ c K w j hβ hK g1 g2 a d hg1 hg2 ha had hdK hfar1 hfar2)
    (hA1 a d ha had hdK) (hA2 a d ha had hdK)

end ThreeTen
end DirichletDivisor
