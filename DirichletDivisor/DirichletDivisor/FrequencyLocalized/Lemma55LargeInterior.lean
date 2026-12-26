module

public import DirichletDivisor.FrequencyLocalized.Lemma55LargeBand

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5, `β ≥ L`, negative slope: the interior case has no gap term

When both transition points `α/θ`, `(α-2βw)/θ` lie inside `[0, K]` (here `α + g ≤ 0` and
`θK ≤ α - 2βw - g` for `θ < 0`), the error is just `2ε/K² + 4‖F_∞‖ εA`: the window term
`K^j (4/√β)(2βw/|θ|)` of `lemma55LargeErrAbs` only arises for the boundary `k`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem lemma55_large_beta_interior_neg (η : ℝ) (α β θ c K w ε εA : ℝ) (j : ℕ) (hβ : 0 < β)
    (hK : 0 < K) (hw : 0 ≤ w) (hε : 0 < ε) (hεA : 0 < εA) (hθ : θ < 0)
    (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|)) :
    ∃ g : ℝ, 0 < g ∧ quadBudgetOK β θ K g j ε ∧
      (α + g ≤ 0 → θ * K ≤ α - 2 * β * w - g →
        ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
          2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA) := by
  obtain ⟨g, hg, hbud, hmain⟩ := quadWindow_neg_approx η α β θ c K w ε εA j hβ hK hε hθ h4 hcond
    hεA.le
    (airyContract_window c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β)))
      (α ^ 2 / (4 * β)) K εA j hεA)
    (airyContract_window c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) K εA j hεA)
  refine ⟨g, hg, hbud, fun hag hsK => ?_⟩
  have hnegθ : (0:ℝ) < -θ := by linarith
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hcomm : θ * K = K * θ := mul_comm θ K
  have h2 : (0:ℝ) ≤ (α + g) / θ := by
    have heq : (α + g) / θ = (-(α + g)) / (-θ) := by field_simp
    rw [heq]; exact div_nonneg (by linarith) hnegθ.le
  have h3 : (α - g) / θ ≤ K := by
    first
    | rw [div_le_iff_of_neg hθ]
    | rw [div_le_iff_of_neg' hθ]
    linarith
  have h4' : (0:ℝ) ≤ ((α - 2 * β * w) + g) / θ := by
    have heq : ((α - 2 * β * w) + g) / θ = (-((α - 2 * β * w) + g)) / (-θ) := by
      field_simp
    rw [heq]
    exact div_nonneg (by linarith) hnegθ.le
  have h5 : ((α - 2 * β * w) - g) / θ ≤ K := by
    first
    | rw [div_le_iff_of_neg hθ]
    | rw [div_le_iff_of_neg' hθ]
    linarith
  exact hmain 0 K le_rfl h2 h3 h4' h5 le_rfl

/-- Budget gives the two far/beneath errors: `2·quadFarErr ≤ ε/K²`. -/
theorem quadFarErr_two_le_of_budget (β θ K g ε : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K) (hg : 0 < g)
    (hbud : quadBudgetOK β θ K g j ε) :
    quadFarErr β g K j K + quadFarErr β g K j K ≤ ε / K ^ 2 := by
  unfold quadBudgetOK at hbud
  have h1 : quadFarErr β g K j K = K ^ j * quadOuterSideRate β g * K := by
    unfold quadFarErr quadOuterSideRate; ring
  have h2 : 0 ≤ K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) := by positivity
  rw [h1]; linarith

/-- **Cheap cases, negative slope**: far throughout, beneath throughout, or both transition points
interior.  The error is `2ε/K² + 4‖F_∞‖ εA`, with no `β w` term. -/
theorem lemma55_large_beta_cheap_neg (η : ℝ) (α β θ c K w ε εA : ℝ) (j : ℕ) (hβ : 0 < β)
    (hK : 0 < K) (hw : 0 ≤ w) (hε : 0 < ε) (hεA : 0 < εA) (hθ : θ < 0)
    (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|)) :
    ∃ g : ℝ, 0 < g ∧ quadBudgetOK β θ K g j ε ∧
      ((2 * β * w + g ≤ α ∨ α + g ≤ θ * K ∨ (α + g ≤ 0 ∧ θ * K ≤ α - 2 * β * w - g)) →
        ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
          2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA) := by
  obtain ⟨g, hg, hbud, hint⟩ := lemma55_large_beta_interior_neg η α β θ c K w ε εA j hβ hK hw hε
    hεA hθ h4 hcond
  refine ⟨g, hg, hbud, fun hc => ?_⟩
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hFA : 0 ≤ 4 * ‖fresnelInf β‖ * εA :=
    mul_nonneg (mul_nonneg (by norm_num) (norm_nonneg _)) hεA.le
  have hfe := quadFarErr_two_le_of_budget β θ K g ε j hβ hK hg hbud
  have hpos : 0 ≤ ε / K ^ 2 := by positivity
  rcases hc with hfar | hbel | hin
  · obtain ⟨v, hv⟩ := quadWindow_far_approx η α β θ c K w εA j hβ hK.le g g 0 K hg hg le_rfl hK.le
      le_rfl (far_cond_of_left α θ g 0 K hθ hK.le (by linarith))
      (far_cond_of_left (α - 2 * β * w) θ g 0 K hθ hK.le (by linarith))
      (airyContract_window c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β)))
        (α ^ 2 / (4 * β)) K εA j hεA)
      (airyContract_window c (θ ^ 2 / (4 * β))
        (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
        ((α - 2 * β * w) ^ 2 / (4 * β)) K εA j hεA)
    refine ⟨v, hv.trans ?_⟩
    simp only [sub_zero]
    linarith
  · obtain ⟨v, hv⟩ := quadWindow_below_approx η α β θ c K w j hβ hK.le g g 0 K hg hg le_rfl hK.le
      le_rfl (below_cond_of_right α θ g 0 K hθ hK.le hbel)
      (below_cond_of_right (α - 2 * β * w) θ g 0 K hθ hK.le (by linarith))
    refine ⟨v, hv.trans ?_⟩
    simp only [sub_zero]
    linarith
  · exact hint hin.1 hin.2

end ThreeTen
end DirichletDivisor
