module

public import DirichletDivisor.FrequencyLocalized.Lemma55LargeInterior
public import DirichletDivisor.FrequencyLocalized.Lemma55FamilySum

@[expose] public section

set_option linter.style.whitespace false

/-!
# The negative-slope family with the cheap/expensive split

For each member the transition points are either safely away from the ends of `[0, K]` (cheap:
error `2ε/K² + 4‖F_∞‖εA`) or near an end (expensive: additionally the window term
`K^j (4/√β)(2βw/|θ|)`).  "Safely" is decided with the explicit bound `gmax` on the cut, so the
split does not depend on the cut chosen inside the lemmas.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- The cut is at most `ε √β |θ| / (8 K^{j+2})`. -/
theorem g_le_gmax_of_budget (β θ K g ε : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K) (hg : 0 < g)
    (hθ : θ ≠ 0) (hbud : quadBudgetOK β θ K g j ε) :
    g ≤ ε * Real.sqrt β * |θ| / (8 * K ^ (j + 2)) := by
  unfold quadBudgetOK at hbud
  have hs : 0 < Real.sqrt β := Real.sqrt_pos.2 hβ
  have hθa : 0 < |θ| := abs_pos.2 hθ
  have h0 : 0 ≤ 2 * (K ^ j * quadOuterSideRate β g) * K := by
    have := quadOuterSideRate_nonneg β g hβ hg
    positivity
  have h1 : K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) ≤ ε / K ^ 2 := by linarith
  have hKj : 0 < K ^ j := by positivity
  have hK2 : 0 < K ^ 2 := by positivity
  rw [le_div_iff₀ (by positivity)]
  have : K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) = 8 * K ^ j * g / (Real.sqrt β * |θ|) := by
    field_simp; ring
  rw [this, div_le_div_iff₀ (by positivity) hK2] at h1
  have e : K ^ (j + 2) = K ^ j * K ^ 2 := pow_add K j 2
  rw [e]
  nlinarith [h1]

theorem lemma55_large_family_neg {ι : Type*} (s : Finset ι)
    (ηf αf βf θf cf Kf wf εf εAf : ι → ℝ) (jf : ι → ℕ) (wt : ι → ℂ)
    (hβ : ∀ i ∈ s, 0 < βf i) (hK : ∀ i ∈ s, 0 < Kf i) (hθ : ∀ i ∈ s, θf i < 0)
    (hw : ∀ i ∈ s, 0 ≤ wf i) (hε : ∀ i ∈ s, 0 < εf i) (hεA : ∀ i ∈ s, 0 < εAf i)
    (h4 : ∀ i ∈ s, 4 * Real.sqrt (βf i) ≤ Kf i * |θf i|)
    (hcond : ∀ i ∈ s, 64 * (Kf i) ^ (2 * jf i + 6) ≤
      (εf i) ^ 2 * (Kf i * Real.sqrt (βf i) * |θf i|)) :
    ∃ v : ℂ,
      ‖(∑ i ∈ s, wt i * ∫ y in (0:ℝ)..(Kf i),
            quadOuterTermLin (ηf i) (αf i) (βf i) (θf i) (cf i) (wf i) (jf i) y) - v‖ ≤
        ∑ i ∈ s, ‖wt i‖ *
          (if (2 * βf i * wf i + εf i * Real.sqrt (βf i) * |θf i| / (8 * Kf i ^ (jf i + 2)) ≤ αf i ∨
              αf i + εf i * Real.sqrt (βf i) * |θf i| / (8 * Kf i ^ (jf i + 2)) ≤ θf i * Kf i ∨
              (αf i + εf i * Real.sqrt (βf i) * |θf i| / (8 * Kf i ^ (jf i + 2)) ≤ 0 ∧
                θf i * Kf i ≤ αf i - 2 * βf i * wf i -
                  εf i * Real.sqrt (βf i) * |θf i| / (8 * Kf i ^ (jf i + 2))))
            then 2 * (εf i / Kf i ^ 2) + 4 * ‖fresnelInf (βf i)‖ * εAf i
            else εf i / Kf i ^ 2 + Kf i ^ jf i * (4 / Real.sqrt (βf i)) *
                  (2 * βf i * wf i / |θf i|) +
                (2 * (εf i / Kf i ^ 2) + 4 * ‖fresnelInf (βf i)‖ * εAf i)) := by
  classical
  refine approx_weighted_sum s _ wt _ (fun i hi => ?_)
  by_cases hc : (2 * βf i * wf i + εf i * Real.sqrt (βf i) * |θf i| / (8 * Kf i ^ (jf i + 2)) ≤ αf i ∨
              αf i + εf i * Real.sqrt (βf i) * |θf i| / (8 * Kf i ^ (jf i + 2)) ≤ θf i * Kf i ∨
              (αf i + εf i * Real.sqrt (βf i) * |θf i| / (8 * Kf i ^ (jf i + 2)) ≤ 0 ∧
                θf i * Kf i ≤ αf i - 2 * βf i * wf i -
                  εf i * Real.sqrt (βf i) * |θf i| / (8 * Kf i ^ (jf i + 2))))
  · obtain ⟨g, hg, hbud, hch⟩ := lemma55_large_beta_cheap_neg (ηf i) (αf i) (βf i) (θf i) (cf i)
      (Kf i) (wf i) (εf i) (εAf i) (jf i) (hβ i hi) (hK i hi) (hw i hi) (hε i hi) (hεA i hi)
      (hθ i hi) (h4 i hi) (hcond i hi)
    have hgm := g_le_gmax_of_budget (βf i) (θf i) (Kf i) g (εf i) (jf i) (hβ i hi) (hK i hi) hg
      (hθ i hi).ne hbud
    obtain ⟨v, hv⟩ := hch (by
      rcases hc with h | h | ⟨h1, h2⟩
      · exact Or.inl (by linarith)
      · exact Or.inr (Or.inl (by linarith))
      · exact Or.inr (Or.inr ⟨by linarith, by linarith⟩))
    exact ⟨v, by rw [if_pos hc]; exact hv⟩
  · obtain ⟨g, hg, hbud, v, hv⟩ := lemma55_large_beta_band_closed (ηf i) (αf i) (βf i) (θf i)
      (cf i) (Kf i) (wf i) (εf i) (εAf i) (jf i) (hβ i hi) (hK i hi) (hθ i hi).ne (hw i hi)
      (hε i hi) (hεA i hi) (h4 i hi) (hcond i hi)
    refine ⟨v, ?_⟩
    rw [if_neg hc]
    exact hv.trans (lemma55LargeErrAbs_le_of_budget _ _ _ _ _ _ _ _ (hβ i hi) (hK i hi) hbud)

end ThreeTen
end DirichletDivisor
