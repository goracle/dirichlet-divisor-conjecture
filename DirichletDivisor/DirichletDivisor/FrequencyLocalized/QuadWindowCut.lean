module

public import DirichletDivisor.FrequencyLocalized.QuadCutExplicit

@[expose] public section

set_option linter.style.whitespace false

/-!
# The explicit window with the cut `g = quadCut` pinned
-/

namespace DirichletDivisor
namespace ThreeTen

theorem quadWindow_pos_cut (η : ℝ) (α β θ c K w ε εA g : ℝ) (hgdef : g = quadCut β θ K) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hε : 0 < ε) (hθ : 0 < θ) (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|))
    (_hεA : 0 ≤ εA)
    (V1 V2 : ℝ → ℝ → ℂ)
    (hA1 : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K → ‖(∫ y in a..b,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y) - V1 a b‖ ≤ εA)
    (hA2 : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K → ‖(∫ y in a..b,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
        ((α - 2 * β * w) ^ 2 / (4 * β)) j y) - V2 a b‖ ≤ εA) :
    0 < g ∧ quadBudgetOK β θ K g j ε ∧ ∀ a d : ℝ,
      0 ≤ a → a ≤ (α - g) / θ → (α + g) / θ ≤ d →
      a ≤ ((α - 2 * β * w) - g) / θ → ((α - 2 * β * w) + g) / θ ≤ d → d ≤ K →
      ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) -
        (2 * fresnelInf β * V1 a ((α - g) / θ) - Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
          (2 * fresnelInf β * V2 a (((α - 2 * β * w) - g) / θ)))‖ ≤
        2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA := by
  obtain ⟨hg, hgβ, hb⟩ := quadCut_budget β θ K ε j hβ hK hε hθ.ne' h4 hcond
  rw [← hgdef] at hg hgβ hb
  have hB : (2 * (K ^ j * quadOuterSideRate β g) * K + K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|)) ≤
      ε / K ^ 2 := (quadOuter_budget_le_simple β θ K g j hβ hK.le hg hgβ).trans hb
  have hmain : ∀ a d : ℝ, 0 ≤ a → a ≤ (α - g) / θ → (α + g) / θ ≤ d →
      a ≤ ((α - 2 * β * w) - g) / θ → ((α - 2 * β * w) + g) / θ ≤ d → d ≤ K →
      ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) -
        ((2 * fresnelInf β *
            (∫ y in a..(α - g) / θ,
              airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y)) -
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
            (2 * fresnelInf β *
              (∫ y in a..((α - 2 * β * w) - g) / θ,
                airyPhaseTerm c (θ ^ 2 / (4 * β))
                  (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
                  ((α - 2 * β * w) ^ 2 / (4 * β)) j y)))‖ ≤ 2 * (ε / K ^ 2) := by
    intro a d ha hab1 hbd1 hab2 hbd2 hdK
    have hm := quadWindow_pos_reduce η α β θ c K w j hβ hK.le hθ g g a d hg hg ha hab1 hbd1 hab2 hbd2 hdK
    linarith [hm, hB]
  refine ⟨hg, hB, ?_⟩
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
  have hv1 := hA1 a ((α - g) / θ) ha hleft hgk1
  have hv2 := hA2 a (((α - 2 * β * w) - g) / θ) ha hleft' hgk2
  set F : ℂ := fresnelInf β with hFdef
  set X : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ))
    with hXdef
  set A1 : ℂ := ∫ y in a..(α - g) / θ,
    airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y with hA1def
  set A2 : ℂ := ∫ y in a..((α - 2 * β * w) - g) / θ,
    airyPhaseTerm c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j y with hA2def
  set I : ℂ := ∫ y in a..d, quadOuterTermLin η α β θ c w j y with hIdef
  set v1 := V1 a ((α - g) / θ) with hv1def
  set v2 := V2 a (((α - 2 * β * w) - g) / θ) with hv2def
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
theorem quadWindow_neg_cut (η : ℝ) (α β θ c K w ε εA g : ℝ) (hgdef : g = quadCut β θ K) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hε : 0 < ε) (hθ : θ < 0) (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|))
    (_hεA : 0 ≤ εA)
    (V1 V2 : ℝ → ℝ → ℂ)
    (hA1 : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K → ‖(∫ y in a..b,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y) - V1 a b‖ ≤ εA)
    (hA2 : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K → ‖(∫ y in a..b,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
        ((α - 2 * β * w) ^ 2 / (4 * β)) j y) - V2 a b‖ ≤ εA) :
    0 < g ∧ quadBudgetOK β θ K g j ε ∧ ∀ a d : ℝ,
      0 ≤ a → a ≤ (α + g) / θ → (α - g) / θ ≤ d →
      a ≤ ((α - 2 * β * w) + g) / θ → ((α - 2 * β * w) - g) / θ ≤ d → d ≤ K →
      ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) -
        (2 * fresnelInf β * V1 ((α - g) / θ) d - Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
          (2 * fresnelInf β * V2 (((α - 2 * β * w) - g) / θ) d))‖ ≤
        2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA := by
  obtain ⟨hg, hgβ, hb⟩ := quadCut_budget β θ K ε j hβ hK hε hθ.ne h4 hcond
  rw [← hgdef] at hg hgβ hb
  have hB : (2 * (K ^ j * quadOuterSideRate β g) * K + K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|)) ≤
      ε / K ^ 2 := (quadOuter_budget_le_simple β θ K g j hβ hK.le hg hgβ).trans hb
  have hmain : ∀ a d : ℝ, 0 ≤ a → a ≤ (α + g) / θ → (α - g) / θ ≤ d →
      a ≤ ((α - 2 * β * w) + g) / θ → ((α - 2 * β * w) - g) / θ ≤ d → d ≤ K →
      ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) -
        ((2 * fresnelInf β *
            (∫ y in (α - g) / θ..d,
              airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y)) -
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
            (2 * fresnelInf β *
              (∫ y in ((α - 2 * β * w) - g) / θ..d,
                airyPhaseTerm c (θ ^ 2 / (4 * β))
                  (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
                  ((α - 2 * β * w) ^ 2 / (4 * β)) j y)))‖ ≤ 2 * (ε / K ^ 2) := by
    intro a d ha hab1 hbd1 hab2 hbd2 hdK
    have hm := quadWindow_neg_reduce η α β θ c K w j hβ hK.le hθ g g a d hg hg ha hab1 hbd1 hab2 hbd2 hdK
    linarith [hm, hB]
  refine ⟨hg, hB, ?_⟩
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
  have hv1 := hA1 ((α - g) / θ) d h0a hright hd
  have hv2 := hA2 (((α - 2 * β * w) - g) / θ) d h0b hright' hd
  set F : ℂ := fresnelInf β with hFdef
  set X : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ))
    with hXdef
  set A1 : ℂ := ∫ y in (α - g) / θ..d,
    airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y with hA1def
  set A2 : ℂ := ∫ y in ((α - 2 * β * w) - g) / θ..d,
    airyPhaseTerm c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j y with hA2def
  set I : ℂ := ∫ y in a..d, quadOuterTermLin η α β θ c w j y with hIdef
  set v1 := V1 ((α - g) / θ) d with hv1def
  set v2 := V2 (((α - 2 * β * w) - g) / θ) d with hv2def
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
