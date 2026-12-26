module

public import DirichletDivisor.FrequencyLocalized.QuadWindowEvaluate
public import DirichletDivisor.FrequencyLocalized.Lemma55LargeBeta

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `β ≥ L` window when no transition point is inside it

`quadWindow_pos_eps` needs the window to *contain* both transition points `α/θ` and
`(α - 2βw)/θ` with margin `g`, and it pays `K^j(4/√β)(2g/|θ|)` for the gap around them.  When a
transition point lies outside the window the reduction cannot be used at all — its hypotheses fail
— yet that case is *easier*, not harder: with the pole bounded away from zero throughout, the
one-piece lemmas already in `QuadOuterLin` apply directly and there is no gap to pay for.

Two ranges:

* **far** (`g ≤ α - θy` throughout, i.e. the transition is above the window):
  `quadOuter_pos_reduce_to_airyLin` replaces the inner integral by its half-line value on the
  *whole* window, so the main term is an Airy integral over `[a, d]` with no excision;
* **below** (`α - θy ≤ -g` throughout, i.e. the transition is beneath the window):
  `quadOuter_neg_piece_smallLin` shows the integral itself is small, so `v = 0` serves.

Both are stated for a general window `[a, d] ⊆ [0, K]`, so they also cover the endpoint-adjacent
pieces left over when a transition point sits too close to `0` or `K` for the main reduction.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Error of one side of a far window: the Fresnel tail rate at distance `g`, times the length. -/
noncomputable def quadFarErr (β g K : ℝ) (j : ℕ) (len : ℝ) : ℝ :=
  K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) * len +
    K ^ j * (1 / (2 * Real.pi * g)) * len

theorem quadFarErr_nonneg (β g K : ℝ) (j : ℕ) (len : ℝ) (hβ : 0 < β) (hg : 0 < g)
    (hK : 0 ≤ K) (hlen : 0 ≤ len) : 0 ≤ quadFarErr β g K j len := by
  unfold quadFarErr
  have h1 : (0:ℝ) ≤ K ^ j := pow_nonneg hK j
  have hgb : (0:ℝ) < g / (2 * β) := div_pos hg (by linarith)
  have h2 : (0:ℝ) ≤ 2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 :=
    div_nonneg (by positivity) (pow_pos hgb 3).le
  have hpg : (0:ℝ) < 2 * Real.pi * g := mul_pos (by positivity) hg
  have h3 : (0:ℝ) ≤ 1 / (2 * Real.pi * g) := div_nonneg zero_le_one hpg.le
  exact add_nonneg (mul_nonneg (mul_nonneg h1 h2) hlen) (mul_nonneg (mul_nonneg h1 h3) hlen)

/-! ## The far range -/

/-- **The window reduction when both transition points are above the window.**

Same main term as `quadWindow_pos_reduce`, but the Airy integrals run over the whole of `[a, d]`
— there is no excised gap, and correspondingly no `4/√β` term in the error. -/
theorem quadWindow_far_reduce (η : ℝ) (α β θ c K w : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (g1 g2 a d : ℝ) (hg1 : 0 < g1) (hg2 : 0 < g2) (ha : 0 ≤ a) (had : a ≤ d) (hdK : d ≤ K)
    (hfar1 : ∀ y ∈ Set.uIcc a d, g1 ≤ α - θ * y)
    (hfar2 : ∀ y ∈ Set.uIcc a d, g2 ≤ (α - 2 * β * w) - θ * y) :
    ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) -
        ((2 * fresnelInf β *
            (∫ y in a..d,
              airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y)) -
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
            (2 * fresnelInf β *
              (∫ y in a..d,
                airyPhaseTerm c (θ ^ 2 / (4 * β))
                  (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
                  ((α - 2 * β * w) ^ 2 / (4 * β)) j y)))‖ ≤
      quadFarErr β g1 K j (d - a) + quadFarErr β g2 K j (d - a) := by
  have h1 := quadOuter_pos_reduce_to_airyLin η α β θ c K j hβ hK a d g1 ha had hdK hg1 hfar1
  have h2 := quadOuter_pos_reduce_to_airyLin ((η - θ * w)) (α - 2 * β * w) β θ c K j hβ hK a d g2
    ha had hdK hg2 hfar2
  rw [quadOuter_mainTerm_integralLin η α β θ c hβ.ne' j a d] at h1
  rw [quadOuter_mainTerm_integralLin ((η - θ * w)) (α - 2 * β * w) β θ c hβ.ne' j a d] at h2
  rw [quadWindow_integral_split η α β θ c w hβ j a d]
  set E := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) with hE
  have hEn : ‖E‖ = 1 := by
    rw [hE]
    exact phase_norm_one (α * w - β * w ^ 2)
  set I1 := ∫ y in a..d, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β with hI1
  set I2 := ∫ y in a..d, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (y : ℂ) ^ 3 + (((η - θ * w) : ℝ) : ℂ) * (y : ℂ)))) *
          quadHalfLineValue ((α - 2 * β * w) - θ * y) β with hI2
  set M1 := 2 * fresnelInf β *
            ∫ y in a..d,
              airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y
    with hM1
  set M2 := 2 * fresnelInf β *
              ∫ y in a..d,
                airyPhaseTerm c (θ ^ 2 / (4 * β))
                  (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
                  ((α - 2 * β * w) ^ 2 / (4 * β)) j y with hM2
  have hsplit : (I1 - E * I2) - (M1 - E * M2) = (I1 - M1) - E * (I2 - M2) := by ring
  rw [hsplit]
  refine (norm_sub_le _ _).trans ?_
  rw [norm_mul, hEn, one_mul]
  exact add_le_add h1 h2

/-- **The far window, evaluated.**  The Airy contract is instantiated at the two parameter pairs
the reduction produces; unlike the stationary case the endpoints are already known, but the
contract is still stated for arbitrary endpoints so one hypothesis serves every window. -/
theorem quadWindow_far_approx (η : ℝ) (α β θ c K w εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (g1 g2 a d : ℝ) (hg1 : 0 < g1) (hg2 : 0 < g2) (ha : 0 ≤ a) (had : a ≤ d) (hdK : d ≤ K)
    (hfar1 : ∀ y ∈ Set.uIcc a d, g1 ≤ α - θ * y)
    (hfar2 : ∀ y ∈ Set.uIcc a d, g2 ≤ (α - 2 * β * w) - θ * y)
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j p q εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j p q εA) :
    ∃ v : ℂ, ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      (quadFarErr β g1 K j (d - a) + quadFarErr β g2 K j (d - a)) +
        4 * ‖fresnelInf β‖ * εA := by
  have hE := quadWindow_far_reduce η α β θ c K w j hβ hK g1 g2 a d hg1 hg2 ha had hdK hfar1 hfar2
  obtain ⟨v1, hv1⟩ := hA1 a d ha had hdK
  obtain ⟨v2, hv2⟩ := hA2 a d ha had hdK
  set F : ℂ := fresnelInf β with hFdef
  set X : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ))
    with hXdef
  set A1 : ℂ := ∫ y in a..d,
    airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y with hA1def
  set A2 : ℂ := ∫ y in a..d,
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

/-! ## The range beneath the transition -/

/-- **The window beneath both transition points.**  Here the integral is itself small: no main
term, no Airy evaluation, `v = 0`. -/
theorem quadWindow_below_small (η : ℝ) (α β θ c K w : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (g1 g2 a d : ℝ) (hg1 : 0 < g1) (hg2 : 0 < g2) (ha : 0 ≤ a) (had : a ≤ d) (hdK : d ≤ K)
    (hneg1 : ∀ y ∈ Set.uIcc a d, α - θ * y ≤ -g1)
    (hneg2 : ∀ y ∈ Set.uIcc a d, (α - 2 * β * w) - θ * y ≤ -g2) :
    ‖∫ y in a..d, quadOuterTermLin η α β θ c w j y‖ ≤
      quadFarErr β g1 K j (d - a) + quadFarErr β g2 K j (d - a) := by
  have h1 := quadOuter_neg_piece_smallLin η α β θ c K j hβ hK a d g1 ha had hdK hg1 hneg1
  have h2 := quadOuter_neg_piece_smallLin ((η - θ * w)) (α - 2 * β * w) β θ c K j hβ hK a d g2
    ha had hdK hg2 hneg2
  rw [quadWindow_integral_split η α β θ c w hβ j a d]
  have hEn : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ))‖ = 1 :=
    phase_norm_one (α * w - β * w ^ 2)
  refine (norm_sub_le _ _).trans ?_
  rw [norm_mul, hEn, one_mul]
  exact add_le_add h1 h2

/-- Approximation form of the beneath-range bound. -/
theorem quadWindow_below_approx (η : ℝ) (α β θ c K w : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (g1 g2 a d : ℝ) (hg1 : 0 < g1) (hg2 : 0 < g2) (ha : 0 ≤ a) (had : a ≤ d) (hdK : d ≤ K)
    (hneg1 : ∀ y ∈ Set.uIcc a d, α - θ * y ≤ -g1)
    (hneg2 : ∀ y ∈ Set.uIcc a d, (α - 2 * β * w) - θ * y ≤ -g2) :
    ∃ v : ℂ, ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      quadFarErr β g1 K j (d - a) + quadFarErr β g2 K j (d - a) :=
  approx_of_norm_le _ a d _
    (quadWindow_below_small η α β θ c K w j hβ hK g1 g2 a d hg1 hg2 ha had hdK hneg1 hneg2)

end ThreeTen
end DirichletDivisor
