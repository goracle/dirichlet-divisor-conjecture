module

public import DirichletDivisor.FrequencyLocalized.QuadWindowReduce
public import DirichletDivisor.FrequencyLocalized.AiryBoundedSel
public import DirichletDivisor.FrequencyLocalized.AiryLinApproxSel

@[expose] public section

set_option linter.style.whitespace false

/-!
# From the `β ≥ L` window reduction to an evaluation

`quadWindow_pos_eps` and `quadWindow_neg_eps` already do the analytic half of the large-`β` range:
they replace the inner Fresnel integral by its half-line value and leave the outer integral as *two
Airy integrals* of exactly the `airyPhaseTerm c η₄ η₃ η₀ j` shape, with `η₄ = θ²/(4β)`, up to an
error `2(ε/K²)`.

What was missing is the last link: those two Airy integrals are what `airyApprox_bounded_sel`
evaluates, so composing the two turns the window reduction from a *reduction* into an
*approximation* — an explicit `∃ v` with a computable error.  That is all this file does.  Note
that the window reduction fixes `η₃` and `η₀` but not the endpoints (the cut `g` is produced by the
reduction itself), so the Airy contract has to be quantified over the endpoints and instantiated at
the two parameter pairs the reduction actually produces.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `‖F∞‖`, needed to convert the Airy error into an error on the window. -/
theorem fresnelInf_norm (β : ℝ) :
    ‖fresnelInf β‖ = Real.sqrt (Real.pi / (2 * Real.pi * β)) / 2 := by
  unfold fresnelInf
  rw [norm_mul, uRot_norm, one_mul, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg (by positivity)]

theorem fresnelInf_norm_nonneg (β : ℝ) : 0 ≤ ‖fresnelInf β‖ := norm_nonneg _

/-- **The `β ≥ L` window, evaluated — positive slope.**

`hA1` and `hA2` are the Airy contract at the two parameter pairs the reduction produces; the
endpoints are quantified because the cut `g` comes out of the reduction.  Each is supplied by
`airyApprox_bounded_sel`, which has no root or location hypotheses. -/
theorem quadWindow_pos_approx (η : ℝ) (α β θ c K w ε εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hε : 0 < ε) (hθ : 0 < θ) (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|))
    (_hεA : 0 ≤ εA)
    (hA1 : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j a b εA)
    (hA2 : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j a b εA) :
    ∃ g : ℝ, 0 < g ∧ quadBudgetOK β θ K g j ε ∧ ∀ a d : ℝ,
      0 ≤ a → a ≤ (α - g) / θ → (α + g) / θ ≤ d →
      a ≤ ((α - 2 * β * w) - g) / θ → ((α - 2 * β * w) + g) / θ ≤ d → d ≤ K →
      ∃ v : ℂ, ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA := by
  obtain ⟨g, hg, hbud, hmain⟩ := quadWindow_pos_eps η α β θ c K w ε j hβ hK hε hθ h4 hcond
  refine ⟨g, hg, hbud, ?_⟩
  intro a d ha hleft hright hleft' hright' hd
  have hE := hmain a d ha hleft hright hleft' hright' hd
  have hgk1 : (α - g) / θ ≤ K := by
    have h1 : (α - g) / θ ≤ (α + g) / θ := by
      first
      | (gcongr <;> linarith)
      | (rw [div_le_div_iff hθ hθ]; nlinarith)
    linarith
  have hgk2 : ((α - 2 * β * w) - g) / θ ≤ K := by
    have h1 : ((α - 2 * β * w) - g) / θ ≤ ((α - 2 * β * w) + g) / θ := by
      first
      | (gcongr <;> linarith)
      | (rw [div_le_div_iff hθ hθ]; nlinarith)
    linarith
  obtain ⟨v1, hv1⟩ := hA1 a ((α - g) / θ) ha hleft hgk1
  obtain ⟨v2, hv2⟩ := hA2 a (((α - 2 * β * w) - g) / θ) ha hleft' hgk2
  set F : ℂ := fresnelInf β with hFdef
  set X : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ))
    with hXdef
  set A1 : ℂ := ∫ y in a..(α - g) / θ,
    airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y with hA1def
  set A2 : ℂ := ∫ y in a..((α - 2 * β * w) - g) / θ,
    airyPhaseTerm c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j y with hA2def
  set I : ℂ := ∫ y in a..d, quadOuterTermLin η α β θ c w j y with hIdef
  refine ⟨2 * F * v1 - X * (2 * F * v2), ?_⟩
  have hX : ‖X‖ = 1 := by
    rw [hXdef]
    exact phase_norm_one (α * w - β * w ^ 2)
  have hb1 : ‖2 * F * (A1 - v1)‖ ≤ 2 * ‖F‖ * εA := by
    calc ‖2 * F * (A1 - v1)‖ = ‖(2 : ℂ)‖ * ‖F‖ * ‖A1 - v1‖ := by rw [norm_mul, norm_mul]
      _ = 2 * ‖F‖ * ‖A1 - v1‖ := by norm_num
      _ ≤ 2 * ‖F‖ * εA := by
          refine mul_le_mul_of_nonneg_left hv1 ?_
          positivity
  have hb2 : ‖X * (2 * F * (A2 - v2))‖ ≤ 2 * ‖F‖ * εA := by
    calc ‖X * (2 * F * (A2 - v2))‖ = ‖X‖ * (‖(2 : ℂ)‖ * ‖F‖ * ‖A2 - v2‖) := by
          rw [norm_mul, norm_mul, norm_mul]
      _ = 2 * ‖F‖ * ‖A2 - v2‖ := by rw [hX]; norm_num
      _ ≤ 2 * ‖F‖ * εA := by
          refine mul_le_mul_of_nonneg_left hv2 ?_
          positivity
  have hdiff : I - (2 * F * v1 - X * (2 * F * v2)) =
      (I - (2 * F * A1 - X * (2 * F * A2))) +
        (2 * F * (A1 - v1) - X * (2 * F * (A2 - v2))) := by ring
  rw [hdiff]
  have hsum : ‖2 * F * (A1 - v1) - X * (2 * F * (A2 - v2))‖ ≤ 2 * ‖F‖ * εA + 2 * ‖F‖ * εA :=
    le_trans (norm_sub_le _ _) (add_le_add hb1 hb2)
  have htri := norm_add_le (I - (2 * F * A1 - X * (2 * F * A2)))
    (2 * F * (A1 - v1) - X * (2 * F * (A2 - v2)))
  linarith

/-- **The `β ≥ L` window, evaluated — negative slope.**  Same statement; the reduction puts the
Airy windows on the other side of the cut. -/
theorem quadWindow_neg_approx (η : ℝ) (α β θ c K w ε εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hε : 0 < ε) (hθ : θ < 0) (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|))
    (_hεA : 0 ≤ εA)
    (hA1 : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j a b εA)
    (hA2 : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j a b εA) :
    ∃ g : ℝ, 0 < g ∧ quadBudgetOK β θ K g j ε ∧ ∀ a d : ℝ,
      0 ≤ a → a ≤ (α + g) / θ → (α - g) / θ ≤ d →
      a ≤ ((α - 2 * β * w) + g) / θ → ((α - 2 * β * w) - g) / θ ≤ d → d ≤ K →
      ∃ v : ℂ, ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA := by
  obtain ⟨g, hg, hbud, hmain⟩ := quadWindow_neg_eps η α β θ c K w ε j hβ hK hε hθ h4 hcond
  refine ⟨g, hg, hbud, ?_⟩
  intro a d ha hleft hright hleft' hright' hd
  have hE := hmain a d ha hleft hright hleft' hright' hd
  have hnegθ : (0:ℝ) < -θ := by linarith
  have h0a : (0:ℝ) ≤ (α - g) / θ := by
    have e1 : (α + g) / θ = -((α + g) / (-θ)) := by field_simp
    have e2 : (α - g) / θ = -((α - g) / (-θ)) := by field_simp
    have h2 : (α - g) / (-θ) ≤ (α + g) / (-θ) := by
      first
      | (gcongr <;> linarith)
      | (rw [div_le_div_iff hnegθ hnegθ]; nlinarith)
    rw [e2]
    rw [e1] at hleft
    linarith
  have h0b : (0:ℝ) ≤ ((α - 2 * β * w) - g) / θ := by
    have e1 : ((α - 2 * β * w) + g) / θ = -(((α - 2 * β * w) + g) / (-θ)) := by field_simp
    have e2 : ((α - 2 * β * w) - g) / θ = -(((α - 2 * β * w) - g) / (-θ)) := by field_simp
    have h2 : ((α - 2 * β * w) - g) / (-θ) ≤ ((α - 2 * β * w) + g) / (-θ) := by
      first
      | (gcongr <;> linarith)
      | (rw [div_le_div_iff hnegθ hnegθ]; nlinarith)
    rw [e2]
    rw [e1] at hleft'
    linarith
  obtain ⟨v1, hv1⟩ := hA1 ((α - g) / θ) d h0a hright hd
  obtain ⟨v2, hv2⟩ := hA2 (((α - 2 * β * w) - g) / θ) d h0b hright' hd
  set F : ℂ := fresnelInf β with hFdef
  set X : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ))
    with hXdef
  set A1 : ℂ := ∫ y in (α - g) / θ..d,
    airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y with hA1def
  set A2 : ℂ := ∫ y in ((α - 2 * β * w) - g) / θ..d,
    airyPhaseTerm c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j y with hA2def
  set I : ℂ := ∫ y in a..d, quadOuterTermLin η α β θ c w j y with hIdef
  refine ⟨2 * F * v1 - X * (2 * F * v2), ?_⟩
  have hX : ‖X‖ = 1 := by
    rw [hXdef]
    exact phase_norm_one (α * w - β * w ^ 2)
  have hb1 : ‖2 * F * (A1 - v1)‖ ≤ 2 * ‖F‖ * εA := by
    calc ‖2 * F * (A1 - v1)‖ = ‖(2 : ℂ)‖ * ‖F‖ * ‖A1 - v1‖ := by rw [norm_mul, norm_mul]
      _ = 2 * ‖F‖ * ‖A1 - v1‖ := by norm_num
      _ ≤ 2 * ‖F‖ * εA := by
          refine mul_le_mul_of_nonneg_left hv1 ?_
          positivity
  have hb2 : ‖X * (2 * F * (A2 - v2))‖ ≤ 2 * ‖F‖ * εA := by
    calc ‖X * (2 * F * (A2 - v2))‖ = ‖X‖ * (‖(2 : ℂ)‖ * ‖F‖ * ‖A2 - v2‖) := by
          rw [norm_mul, norm_mul, norm_mul]
      _ = 2 * ‖F‖ * ‖A2 - v2‖ := by rw [hX]; norm_num
      _ ≤ 2 * ‖F‖ * εA := by
          refine mul_le_mul_of_nonneg_left hv2 ?_
          positivity
  have hdiff : I - (2 * F * v1 - X * (2 * F * v2)) =
      (I - (2 * F * A1 - X * (2 * F * A2))) +
        (2 * F * (A1 - v1) - X * (2 * F * (A2 - v2))) := by ring
  rw [hdiff]
  have hsum : ‖2 * F * (A1 - v1) - X * (2 * F * (A2 - v2))‖ ≤ 2 * ‖F‖ * εA + 2 * ‖F‖ * εA :=
    le_trans (norm_sub_le _ _) (add_le_add hb1 hb2)
  have htri := norm_add_le (I - (2 * F * A1 - X * (2 * F * A2)))
    (2 * F * (A1 - v1) - X * (2 * F * (A2 - v2)))
  linarith

end ThreeTen
end DirichletDivisor
