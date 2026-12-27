module

public import DirichletDivisor.FrequencyLocalized.Lemma55LargeValue
public import DirichletDivisor.FrequencyLocalized.AiryBoundedSelExplicit
public import DirichletDivisor.FrequencyLocalized.Lemma55FamilySum

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5, `β ≥ L`: band and family with explicit value
The Airy windows are evaluated by `airyEvalSel`, so the value is an explicit finite expression.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The explicit Airy window evaluator on `[p, q]` (`H = |η4|`, `Δ = q`). -/
noncomputable def airyWinV (c η4 η3 η0 εA : ℝ) (j : ℕ) (p q : ℝ) : ℂ :=
  airyEvalSel c η4 η3 η0 |η4| q p q εA j

theorem airyWinV_spec (c η4 η3 η0 εA : ℝ) (j : ℕ) (hεA : 0 < εA) (p q : ℝ) (hp : 0 ≤ p)
    (hpq : p ≤ q) :
    ‖(∫ y in p..q, airyPhaseTerm c η4 η3 η0 j y) - airyWinV c η4 η3 η0 εA j p q‖ ≤ εA :=
  airyEvalSel_spec c η4 η3 η0 |η4| q p q εA j hεA le_rfl hp hpq le_rfl

/-- The explicit band value, either slope. -/
noncomputable def lemma55BandVal (η α β θ c K w εA : ℝ) (j : ℕ) : ℂ :=
  if 0 < θ then
    lemma55LargeVal α β θ w K (quadCut β θ K)
      (airyWinV c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) εA j)
      (airyWinV c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
        ((α - 2 * β * w) ^ 2 / (4 * β)) εA j)
  else
    lemma55LargeValNeg α β θ w K (quadCut β θ K)
      (airyWinV c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) εA j)
      (airyWinV c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
        ((α - 2 * β * w) ^ 2 / (4 * β)) εA j)

theorem lemma55_band_value (η α β θ c K w ε εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hθ : θ ≠ 0) (hw : 0 ≤ w) (hε : 0 < ε) (hεA : 0 < εA)
    (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|)) :
    ‖(∫ y in (0 : ℝ)..K, quadOuterTermLin η α β θ c w j y) - lemma55BandVal η α β θ c K w εA j‖ ≤
      lemma55LargeErrAbs β θ K w (quadCut β θ K) ε εA j := by
  have hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → ‖(∫ y in p..q,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y) -
        airyWinV c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) εA j p q‖ ≤ εA :=
    fun p q hp hpq _ => airyWinV_spec _ _ _ _ εA j hεA p q hp hpq
  have hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → ‖(∫ y in p..q,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
        ((α - 2 * β * w) ^ 2 / (4 * β)) j y) -
        airyWinV c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
          ((α - 2 * β * w) ^ 2 / (4 * β)) εA j p q‖ ≤ εA :=
    fun p q hp hpq _ => airyWinV_spec _ _ _ _ εA j hεA p q hp hpq
  unfold lemma55BandVal lemma55LargeErrAbs
  rcases lt_or_gt_of_ne hθ with hneg | hpos
  · rw [if_neg (not_lt.2 hneg.le), abs_of_neg hneg]
    exact lemma55_large_value_neg η α β θ c K w ε εA _ rfl j hβ hK hneg hw hε hεA.le h4 hcond _ _
      hA1 hA2
  · rw [if_pos hpos, abs_of_pos hpos]
    exact lemma55_large_value_pos η α β θ c K w ε εA _ rfl j hβ hK hpos hw hε hεA.le h4 hcond _ _
      hA1 hA2

/-- **A weighted family of `β ≥ L` bands, explicit value.** -/
theorem lemma55_family_value {ι : Type*} (s : Finset ι)
    (ηf αf βf θf cf Kf wf εf εAf : ι → ℝ) (jf : ι → ℕ) (wt : ι → ℂ)
    (hβ : ∀ i ∈ s, 0 < βf i) (hK : ∀ i ∈ s, 0 < Kf i) (hθ : ∀ i ∈ s, θf i ≠ 0)
    (hw : ∀ i ∈ s, 0 ≤ wf i) (hε : ∀ i ∈ s, 0 < εf i) (hεA : ∀ i ∈ s, 0 < εAf i)
    (h4 : ∀ i ∈ s, 4 * Real.sqrt (βf i) ≤ Kf i * |θf i|)
    (hcond : ∀ i ∈ s, 64 * (Kf i) ^ (2 * jf i + 6) ≤
      (εf i) ^ 2 * (Kf i * Real.sqrt (βf i) * |θf i|)) :
    ‖(∑ i ∈ s, wt i * ∫ y in (0:ℝ)..(Kf i),
          quadOuterTermLin (ηf i) (αf i) (βf i) (θf i) (cf i) (wf i) (jf i) y) -
        ∑ i ∈ s, wt i * lemma55BandVal (ηf i) (αf i) (βf i) (θf i) (cf i) (Kf i) (wf i) (εAf i)
          (jf i)‖ ≤
      ∑ i ∈ s, ‖wt i‖ *
        lemma55LargeErrAbs (βf i) (θf i) (Kf i) (wf i) (quadCut (βf i) (θf i) (Kf i)) (εf i)
          (εAf i) (jf i) := by
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  rw [← mul_sub, norm_mul]
  exact mul_le_mul_of_nonneg_left
    (lemma55_band_value _ _ _ _ _ _ _ _ _ _ (hβ i hi) (hK i hi) (hθ i hi) (hw i hi) (hε i hi)
      (hεA i hi) (h4 i hi) (hcond i hi)) (norm_nonneg _)

end ThreeTen
end DirichletDivisor
