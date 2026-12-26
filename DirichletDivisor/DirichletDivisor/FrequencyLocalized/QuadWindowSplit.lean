module

public import DirichletDivisor.FrequencyLocalized.QuadWindowFar

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `β ≥ L` range analysis: splitting `[0, K]` at a transition point

Three evaluators now cover the window `[a, d] ⊆ [0, K]` according to where the transition points
`α/θ` and `(α - 2βw)/θ` sit relative to it: `quadWindow_pos_approx` when both are interior with
margin `g`, `quadWindow_far_approx` when both are above, `quadWindow_below_approx` when both are
beneath.  Between those ranges — a transition point within `g/θ` of an endpoint of `[0, K]` — no
single evaluator applies to the whole range, but a *two-piece* split does, and the leftover piece
is short.

* `lemma55_large_beta_low` — transition near `0`: uniform bound on `[0, t]`, beneath on `[t, K]`,
  cut at `t = (α + g)/θ`, where the beneath condition holds with equality.
* `lemma55_large_beta_high` — transition near `K`: far on `[0, s]`, uniform on `[s, K]`, cut at
  `s = ((α - 2βw) - g)/θ`, where the far condition holds with equality.

Cutting exactly at the transition point is what makes the two conditions hold *as equalities*, so
the second parameter `α - 2βw` needs only `2βw ≥ 0` to come along: at `t` the smaller transition
point is already beneath, and at `s` the larger one is already far.

In both cases the uniform piece has length `≤ (2βw + 2g)/θ`, which is the whole point — the uniform
bound carries a factor of the window length, so it is only affordable on a short piece.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- **Two adjacent windows.**  The `n = 2` companion of `approx_three_adjacent`, for a range cut
once rather than twice. -/
theorem approx_two_adjacent (f : ℝ → ℂ) (A M B : ℝ) (e1 e2 : ℝ)
    (hint1 : IntervalIntegrable f MeasureTheory.volume A M)
    (hint2 : IntervalIntegrable f MeasureTheory.volume M B)
    (h1 : ∃ v : ℂ, ‖(∫ y in A..M, f y) - v‖ ≤ e1)
    (h2 : ∃ v : ℂ, ‖(∫ y in M..B, f y) - v‖ ≤ e2) :
    ∃ v : ℂ, ‖(∫ y in A..B, f y) - v‖ ≤ e1 + e2 := by
  obtain ⟨v1, hv1⟩ := h1
  obtain ⟨v2, hv2⟩ := h2
  refine ⟨v1 + v2, ?_⟩
  have hadd := intervalIntegral.integral_add_adjacent_intervals
    (μ := MeasureTheory.volume) hint1 hint2
  rw [← hadd]
  have e : (∫ y in A..M, f y) + (∫ y in M..B, f y) - (v1 + v2) =
      ((∫ y in A..M, f y) - v1) + ((∫ y in M..B, f y) - v2) := by ring
  rw [e]
  set X : ℂ := (∫ y in A..M, f y) - v1 with hX
  set Y : ℂ := (∫ y in M..B, f y) - v2 with hY
  have t1 : ‖X + Y‖ ≤ ‖X‖ + ‖Y‖ := norm_add_le X Y
  linarith

/-! ## Pointwise conditions from endpoint inequalities

The window lemmas want the pole condition at *every* `y` in the window; for `θ > 0` the pole
`α - θy` is decreasing, so each condition is decided by one endpoint. -/

/-- Far throughout `[a, d]`, from the right endpoint. -/
theorem far_cond_of_right (α θ g a d : ℝ) (hθ : 0 < θ) (had : a ≤ d) (h : θ * d + g ≤ α) :
    ∀ y ∈ Set.uIcc a d, g ≤ α - θ * y := by
  intro y hy
  rw [Set.uIcc_of_le had] at hy
  have h2 : y ≤ d := hy.2
  have hmul : θ * y ≤ θ * d := mul_le_mul_of_nonneg_left h2 hθ.le
  linarith

/-- Beneath throughout `[a, d]`, from the left endpoint. -/
theorem below_cond_of_left (α θ g a d : ℝ) (hθ : 0 < θ) (had : a ≤ d) (h : α + g ≤ θ * a) :
    ∀ y ∈ Set.uIcc a d, α - θ * y ≤ -g := by
  intro y hy
  rw [Set.uIcc_of_le had] at hy
  have h1 : a ≤ y := hy.1
  have hmul : θ * a ≤ θ * y := mul_le_mul_of_nonneg_left h1 hθ.le
  linarith

/-! ## The two boundary ranges -/

/-- **Transition point near `0`.**  Cut at `t = (α + g)/θ`: beyond it both poles are beneath by
`g`, and `[0, t]` is short enough for the uniform bound.  No Airy evaluation is needed — the
beneath range has no main term. -/
theorem lemma55_large_beta_low (η : ℝ) (α β θ c K w g : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : 0 < θ) (hw : 0 ≤ w) (hg : 0 < g)
    (ht0 : 0 ≤ (α + g) / θ) (htK : (α + g) / θ ≤ K) :
    ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      ((α + g) / θ) ^ j * (4 / Real.sqrt β) * ((α + g) / θ) +
        (quadFarErr β g K j (K - (α + g) / θ) + quadFarErr β g K j (K - (α + g) / θ)) := by
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hθ0 : θ ≠ 0 := ne_of_gt hθ
  have hθt : θ * ((α + g) / θ) = α + g := by field_simp
  have hunif : ∃ v : ℂ, ‖(∫ y in (0:ℝ)..(α + g) / θ, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      ((α + g) / θ) ^ j * (4 / Real.sqrt β) * ((α + g) / θ - 0) :=
    quadOuterLin_window_approx η α β θ c w 0 ((α + g) / θ) j hβ le_rfl ht0
  have hbelow : ∃ v : ℂ, ‖(∫ y in (α + g) / θ..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      quadFarErr β g K j (K - (α + g) / θ) + quadFarErr β g K j (K - (α + g) / θ) :=
    quadWindow_below_approx η α β θ c K w j hβ hK g g ((α + g) / θ) K hg hg ht0 htK le_rfl
      (below_cond_of_left α θ g ((α + g) / θ) K hθ htK (by linarith))
      (below_cond_of_left (α - 2 * β * w) θ g ((α + g) / θ) K hθ htK (by linarith))
  have hint1 : IntervalIntegrable (quadOuterTermLin η α β θ c w j) MeasureTheory.volume
      0 ((α + g) / θ) :=
    (quadOuterTerm_continuousLin η α β θ c w j).intervalIntegrable 0 ((α + g) / θ)
  have hint2 : IntervalIntegrable (quadOuterTermLin η α β θ c w j) MeasureTheory.volume
      ((α + g) / θ) K :=
    (quadOuterTerm_continuousLin η α β θ c w j).intervalIntegrable ((α + g) / θ) K
  have hcomb := approx_two_adjacent (quadOuterTermLin η α β θ c w j) 0 ((α + g) / θ) K
    _ _ hint1 hint2 hunif hbelow
  rw [sub_zero] at hcomb
  exact hcomb

/-- **Transition point near `K`.**  Cut at `s = ((α - 2βw) - g)/θ`: below it both poles are far by
`g`, and `[s, K]` is short enough for the uniform bound. -/
theorem lemma55_large_beta_high (η : ℝ) (α β θ c K w g εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : 0 < θ) (hw : 0 ≤ w) (hg : 0 < g)
    (hs0 : 0 ≤ ((α - 2 * β * w) - g) / θ) (hsK : ((α - 2 * β * w) - g) / θ ≤ K)
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j p q εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j p q εA) :
    ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      ((quadFarErr β g K j (((α - 2 * β * w) - g) / θ) +
          quadFarErr β g K j (((α - 2 * β * w) - g) / θ)) + 4 * ‖fresnelInf β‖ * εA) +
        K ^ j * (4 / Real.sqrt β) * (K - ((α - 2 * β * w) - g) / θ) := by
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hθ0 : θ ≠ 0 := ne_of_gt hθ
  have hθs : θ * (((α - 2 * β * w) - g) / θ) = (α - 2 * β * w) - g := by field_simp
  have hfar : ∃ v : ℂ,
      ‖(∫ y in (0:ℝ)..((α - 2 * β * w) - g) / θ, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        (quadFarErr β g K j (((α - 2 * β * w) - g) / θ - 0) +
          quadFarErr β g K j (((α - 2 * β * w) - g) / θ - 0)) + 4 * ‖fresnelInf β‖ * εA :=
    quadWindow_far_approx η α β θ c K w εA j hβ hK g g 0 (((α - 2 * β * w) - g) / θ) hg hg
      le_rfl hs0 hsK
      (far_cond_of_right α θ g 0 (((α - 2 * β * w) - g) / θ) hθ hs0 (by linarith))
      (far_cond_of_right (α - 2 * β * w) θ g 0 (((α - 2 * β * w) - g) / θ) hθ hs0 (by linarith))
      hA1 hA2
  have hunif : ∃ v : ℂ,
      ‖(∫ y in ((α - 2 * β * w) - g) / θ..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        K ^ j * (4 / Real.sqrt β) * (K - ((α - 2 * β * w) - g) / θ) :=
    quadOuterLin_window_approx η α β θ c w (((α - 2 * β * w) - g) / θ) K j hβ hs0 hsK
  have hint1 : IntervalIntegrable (quadOuterTermLin η α β θ c w j) MeasureTheory.volume
      0 (((α - 2 * β * w) - g) / θ) :=
    (quadOuterTerm_continuousLin η α β θ c w j).intervalIntegrable 0
      (((α - 2 * β * w) - g) / θ)
  have hint2 : IntervalIntegrable (quadOuterTermLin η α β θ c w j) MeasureTheory.volume
      (((α - 2 * β * w) - g) / θ) K :=
    (quadOuterTerm_continuousLin η α β θ c w j).intervalIntegrable
      (((α - 2 * β * w) - g) / θ) K
  have hcomb := approx_two_adjacent (quadOuterTermLin η α β θ c w j) 0
    (((α - 2 * β * w) - g) / θ) K _ _ hint1 hint2 hfar hunif
  rw [sub_zero] at hcomb
  exact hcomb

end ThreeTen
end DirichletDivisor
