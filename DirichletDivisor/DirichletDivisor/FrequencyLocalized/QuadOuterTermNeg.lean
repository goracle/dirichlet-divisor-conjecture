module

public import DirichletDivisor.FrequencyLocalized.QuadOuterFlex
public import DirichletDivisor.FrequencyLocalized.QuadWindowFar
public import DirichletDivisor.FrequencyLocalized.Lemma55LargeBand

@[expose] public section

set_option linter.style.whitespace false

/-!
# One outer term over `[0, K]`, negative slope, any `α`

`T(η, α) = ∫_0^K y^j e(cy³ + ηy) V(α - θy) dy` (`V` the half-line Fresnel value) for `θ < 0`, with
no hypothesis on where the transition points `(α ± g)/θ` sit relative to `[0, K]`.  The
transition strip is clipped to `[0, K]`, so the uniform piece has length `≤ 2g/|θ|` — never the
`2βw` of the two-term window decomposition.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory

theorem quadOuter_term_neg_approx (η : ℝ) (α β θ c K εA : ℝ) (j : ℕ) (hβ : 0 < β)
    (hK : 0 ≤ K) (hθ : θ < 0) (g : ℝ) (hg : 0 < g)
    (hA : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K →
      AiryApprox c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j p q εA) :
    ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
              ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) - v‖ ≤
      2 * (K ^ j * quadOuterSideRate β g) * K +
        K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) + 2 * ‖fresnelInf β‖ * εA := by
  set t : ℝ := (α + g) / θ with ht
  set s : ℝ := (α - g) / θ with hs
  have hts : t ≤ s := div_le_div_of_nonpos_of_le hθ.le (by linarith)
  have hst : s - t = 2 * g / |θ| := by
    rw [hs, ht, abs_of_neg hθ]; field_simp; ring
  set b : ℝ := max 0 (min t K) with hb
  set b' : ℝ := max b (min s K) with hb'
  have hb0 : 0 ≤ b := le_max_left _ _
  have hbK : b ≤ K := max_le hK (min_le_right _ _)
  have hbb' : b ≤ b' := le_max_left _ _
  have hb'K : b' ≤ K := max_le hbK (min_le_right _ _)
  have hneg : 0 < b → ∀ y ∈ Set.uIcc (0:ℝ) b, α - θ * y ≤ -g := by
    intro hpos y hy
    rw [Set.uIcc_of_le hb0] at hy
    have hbt : b ≤ t := by
      rcases max_cases 0 (min t K) with ⟨h, _⟩ | ⟨h, _⟩
      · rw [hb, h] at hpos; exact absurd hpos (lt_irrefl _)
      · rw [hb, h]; exact min_le_left _ _
    have hyt : y ≤ t := hy.2.trans hbt
    have : y ≤ (α + g) / θ := hyt
    rw [le_div_iff_of_neg hθ] at this
    linarith
  have hpos : b' < K → ∀ y ∈ Set.uIcc b' K, g ≤ α - θ * y := by
    intro hlt y hy
    rw [Set.uIcc_of_le hb'K] at hy
    have hsb : s ≤ b' := by
      have h1 : min s K ≤ b' := le_max_right _ _
      rcases min_cases s K with ⟨h, _⟩ | ⟨h, h2⟩
      · rw [h] at h1; exact h1
      · rw [h] at h1; exact absurd hlt (not_lt.2 h1)
    have hys : s ≤ y := hsb.trans hy.1
    have : (α - g) / θ ≤ y := hys
    rw [div_le_iff_of_neg hθ] at this
    linarith
  have h3 := quadOuter_three_piece_flexLin η α β θ c K j hβ hK 0 b b' K g g le_rfl hb0 hbb' hb'K
    le_rfl hg hg hneg hpos
  -- main term on `[b', K]`
  rw [quadOuter_mainTerm_integralLin η α β θ c hβ.ne' j b' K] at h3
  obtain ⟨v1, hv1⟩ := hA b' K (hb0.trans hbb') hb'K le_rfl
  refine ⟨2 * fresnelInf β * v1, ?_⟩
  set F : ℂ := fresnelInf β
  set A1 : ℂ := ∫ y in b'..K,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y
  set I : ℂ := ∫ y in (0:ℝ)..K,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
              ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β
  have hdiff : I - 2 * F * v1 = (I - 2 * F * A1) + 2 * F * (A1 - v1) := by ring
  have hF : ‖2 * F * (A1 - v1)‖ ≤ 2 * ‖F‖ * εA := by
    calc ‖2 * F * (A1 - v1)‖ = 2 * ‖F‖ * ‖A1 - v1‖ := by
          rw [norm_mul, norm_mul]; norm_num
      _ ≤ 2 * ‖F‖ * εA := mul_le_mul_of_nonneg_left hv1 (by positivity)
  -- length bookkeeping
  have hR : 0 ≤ K ^ j * quadOuterSideRate β g :=
    mul_nonneg (pow_nonneg hK j) (quadOuterSideRate_nonneg β g hβ hg)
  have hlen1 : b - 0 ≤ K := by linarith
  have hlen3 : K - b' ≤ K := by linarith
  have hmid : b' - b ≤ s - t := by
    have h1 : b ≤ b' := hbb'
    have h2 : min t K ≤ b := le_max_right _ _
    have h3' : b' ≤ max b (min s K) := le_rfl
    rcases max_cases b (min s K) with ⟨h, _⟩ | ⟨h, _⟩
    · rw [hb'] at *; rw [h]; have := sub_nonneg.2 hts; linarith
    · rw [hb', h]
      have : min s K - min t K ≤ s - t := by
        rcases min_cases s K with ⟨e1, _⟩ | ⟨e1, e1'⟩ <;>
        rcases min_cases t K with ⟨e2, _⟩ | ⟨e2, e2'⟩ <;> linarith
      linarith
  have hunif : 0 ≤ K ^ j * (4 / Real.sqrt β) := by positivity
  have hm := mul_le_mul_of_nonneg_left hmid hunif
  have e1 := mul_le_mul_of_nonneg_left hlen1 hR
  have e3 := mul_le_mul_of_nonneg_left hlen3 hR
  rw [hdiff]
  refine (norm_add_le _ _).trans ?_
  unfold quadOuterSideRate at e1 e3 hR ⊢
  rw [hst] at hm
  simp only [sub_zero] at h3
  nlinarith [h3, hF, hm, e1, e3]

end ThreeTen
end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

/-- **Lemma 5.5, `β ≥ L`, `θ < 0`, every `α`**, with error `2ε/K² + 4‖F_∞‖ εA` and no `βw` term.
(The Airy evaluator is supplied by `airyContract_window`.) -/
theorem lemma55_large_beta_neg_all (η α β θ c K w ε εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hε : 0 < ε) (hεA : 0 < εA) (hθ : θ < 0) (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|)) :
    ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA := by
  obtain ⟨g, hg, hgβ, hb⟩ := quadOuter_budget_final β θ K ε j hβ hK hε hθ.ne h4 hcond
  have hB : (2 * (K ^ j * quadOuterSideRate β g) * K + K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|)) ≤
      ε / K ^ 2 := (quadOuter_budget_le_simple β θ K g j hβ hK.le hg hgβ).trans hb
  obtain ⟨v1, hv1⟩ := quadOuter_term_neg_approx η α β θ c K εA j hβ hK.le hθ g hg
    (fun p q hp hpq _ => airyContract_of_bounded c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) εA j hεA p q hp hpq)
  obtain ⟨v2, hv2⟩ := quadOuter_term_neg_approx (η - θ * w) (α - 2 * β * w) β θ c K εA j hβ hK.le
    hθ g hg
    (fun p q hp hpq _ => airyContract_of_bounded c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β))) ((α - 2 * β * w) ^ 2 / (4 * β)) εA j
      hεA p q hp hpq)
  set X : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ))
  have hX : ‖X‖ = 1 := phase_norm_one (α * w - β * w ^ 2)
  refine ⟨v1 - X * v2, ?_⟩
  rw [quadWindow_integral_split η α β θ c w hβ j 0 K]
  set T1 := ∫ y in (0:ℝ)..K, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ)))) * quadHalfLineValue (α - θ * y) β
  set T2 := ∫ y in (0:ℝ)..K, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * (y : ℂ) ^ 3 + (((η - θ * w) : ℝ) : ℂ) * (y : ℂ)))) *
        quadHalfLineValue ((α - 2 * β * w) - θ * y) β
  have hd : T1 - X * T2 - (v1 - X * v2) = (T1 - v1) - X * (T2 - v2) := by ring
  rw [hd]
  refine (norm_sub_le _ _).trans ?_
  rw [norm_mul, hX, one_mul]
  have hfa : 0 ≤ 2 * ‖fresnelInf β‖ * εA := by positivity
  push_cast at hv1 hv2 ⊢
  linarith [hv1, hv2]

end ThreeTen
end DirichletDivisor
