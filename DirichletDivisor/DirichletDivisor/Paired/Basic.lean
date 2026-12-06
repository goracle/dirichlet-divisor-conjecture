module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

/-!
# Exact finite identities for paired product regions

This module deliberately does not depend on the Sladkey recursion.  It first
formalizes the finite-set algebra behind comparing two cumulative product
regions.  Farey charts and paired recursion states can then instantiate these
identities without duplicating the inclusion-exclusion argument.
-/

/-- Generic finite-set identity for the difference of two nested filtered sums.

The common points contribute only where the larger predicate holds and the
smaller one fails.  The remaining contributions lie in the two one-sided set
differences. -/
theorem pairedFilterSum_identity {α : Type*} [DecidableEq α]
    (B₀ B₁ : Finset α) (low high : α → Prop) [DecidablePred low]
    [DecidablePred high] (w : α → ℤ)
    (hlow : ∀ z, low z → high z) :
    (∑ z ∈ B₁.filter high, w z) - (∑ z ∈ B₀.filter low, w z) =
      (∑ z ∈ (B₀ ∩ B₁).filter (fun z => high z ∧ ¬ low z), w z) +
      (∑ z ∈ (B₁ \ B₀).filter high, w z) -
      (∑ z ∈ (B₀ \ B₁).filter low, w z) := by
  classical
  have hsplit₁ :
      B₁.filter high =
        (B₀ ∩ B₁).filter high ∪ (B₁ \ B₀).filter high := by
    ext z
    simp only [Finset.mem_filter, Finset.mem_union,
      Finset.mem_inter, Finset.mem_sdiff]
    tauto
  have hsplit₀ :
      B₀.filter low =
        (B₀ ∩ B₁).filter low ∪ (B₀ \ B₁).filter low := by
    ext z
    simp only [Finset.mem_filter, Finset.mem_union,
      Finset.mem_inter, Finset.mem_sdiff]
    tauto
  have hdisj₁ :
      Disjoint ((B₀ ∩ B₁).filter high) ((B₁ \ B₀).filter high) := by
    apply Finset.disjoint_left.mpr
    intro z hz₀ hz₁
    simp only [Finset.mem_filter, Finset.mem_inter,
      Finset.mem_sdiff] at hz₀ hz₁
    exact hz₁.1.2 hz₀.1.1
  have hdisj₀ :
      Disjoint ((B₀ ∩ B₁).filter low) ((B₀ \ B₁).filter low) := by
    apply Finset.disjoint_left.mpr
    intro z hz₀ hz₁
    simp only [Finset.mem_filter, Finset.mem_inter,
      Finset.mem_sdiff] at hz₀ hz₁
    exact hz₁.1.2 hz₀.1.2
  have hcommon :
      (B₀ ∩ B₁).filter high =
        (B₀ ∩ B₁).filter low ∪
          (B₀ ∩ B₁).filter (fun z => high z ∧ ¬ low z) := by
    ext z
    simp only [Finset.mem_filter, Finset.mem_union]
    constructor
    · rintro ⟨hz, hh⟩
      by_cases hl : low z
      · exact Or.inl ⟨hz, hl⟩
      · exact Or.inr ⟨hz, hh, hl⟩
    · rintro (⟨hz, hl⟩ | ⟨hz, hh, hnl⟩)
      · exact ⟨hz, hlow z hl⟩
      · exact ⟨hz, hh⟩
  have hdisjCommon :
      Disjoint ((B₀ ∩ B₁).filter low)
        ((B₀ ∩ B₁).filter (fun z => high z ∧ ¬ low z)) := by
    apply Finset.disjoint_left.mpr
    intro z hzLow hzBand
    simp only [Finset.mem_filter] at hzLow hzBand
    exact hzBand.2.2 hzLow.2
  rw [hsplit₁, Finset.sum_union hdisj₁,
    hsplit₀, Finset.sum_union hdisj₀,
    hcommon, Finset.sum_union hdisjCommon]
  ring

/-- The product-sublevel predicate in an arbitrary integral chart. -/
def inProductSublevel {α : Type*} (coord : α → ℤ × ℤ) (r : ℤ) (z : α) : Prop :=
  1 ≤ (coord z).1 ∧ 1 ≤ (coord z).2 ∧
    (coord z).1 * (coord z).2 ≤ r

/-- The half-open product band a < x*y ≤ b in an arbitrary integral chart. -/
def inProductBand {α : Type*} (coord : α → ℤ × ℤ) (a b : ℤ) (z : α) : Prop :=
  1 ≤ (coord z).1 ∧ 1 ≤ (coord z).2 ∧
    a < (coord z).1 * (coord z).2 ∧
    (coord z).1 * (coord z).2 ≤ b

/-- The exact weighted sum over one chart set below a product threshold. -/
noncomputable def regionSum {α : Type*} (coord : α → ℤ × ℤ) (B : Finset α)
    (r : ℤ) (P : ℤ → ℤ) : ℤ := by
  classical
  exact ∑ z ∈ B.filter (inProductSublevel coord r),
    P ((coord z).1 * (coord z).2)

/-- The exact weighted sum over a product band inside one chart set. -/
noncomputable def bandSum {α : Type*} (coord : α → ℤ × ℤ) (B : Finset α)
    (a b : ℤ) (P : ℤ → ℤ) : ℤ := by
  classical
  exact ∑ z ∈ B.filter (inProductBand coord a b),
    P ((coord z).1 * (coord z).2)

/-- Paired-rectangle identity, in a form that applies to any two finite chart
sets. When B₀ and B₁ are integer rectangles in a common Farey chart, this
is exactly the algebraic identity needed before decomposing their set
differences into at most four rectangular strips. -/
theorem pairedRegionDifference_identity {α : Type*} [DecidableEq α]
    (coord : α → ℤ × ℤ) (B₀ B₁ : Finset α) (a b : ℤ)
    (hab : a ≤ b) (P : ℤ → ℤ) :
    regionSum coord B₁ b P - regionSum coord B₀ a P =
      bandSum coord (B₀ ∩ B₁) a b P +
      regionSum coord (B₁ \ B₀) b P -
      regionSum coord (B₀ \ B₁) a P := by
  classical
  have hmono : ∀ z, inProductSublevel coord a z →
      inProductSublevel coord b z := by
    intro z hz
    exact ⟨hz.1, hz.2.1, hz.2.2.trans hab⟩
  have hgeneric := pairedFilterSum_identity
    B₀ B₁ (inProductSublevel coord a) (inProductSublevel coord b)
    (fun z => P ((coord z).1 * (coord z).2)) hmono
  have hband :
      ∀ z,
        (inProductSublevel coord b z ∧
          ¬ inProductSublevel coord a z) ↔
          inProductBand coord a b z := by
    intro z
    unfold inProductSublevel inProductBand
    constructor
    · rintro ⟨⟨hx, hy, hupper⟩, hnot⟩
      refine ⟨hx, hy, ?_, hupper⟩
      by_contra hnotLower
      exact hnot ⟨hx, hy, le_of_not_gt hnotLower⟩
    · rintro ⟨hx, hy, hlower, hupper⟩
      refine ⟨⟨hx, hy, hupper⟩, ?_⟩
      intro hlow
      omega
  have hfilter :
      (B₀ ∩ B₁).filter
          (fun z => inProductSublevel coord b z ∧
            ¬ inProductSublevel coord a z) =
        (B₀ ∩ B₁).filter (inProductBand coord a b) := by
    ext z
    simp only [Finset.mem_filter]
    constructor
    · rintro ⟨hz, h⟩
      exact ⟨hz, (hband z).1 h⟩
    · rintro ⟨hz, h⟩
      exact ⟨hz, (hband z).2 h⟩
  rw [hfilter] at hgeneric
  simpa [regionSum, bandSum, inProductSublevel,
    inProductBand] using hgeneric

end Paired
end DirichletDivisor
