import DirichletDivisor.Paired.Basic

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

/-!
# Exact finite-set identity for a one-sided branch/leaf mismatch

If the high-threshold region has already been partitioned into a polygon
piece and two child pieces, the lower-threshold region need not have its own
branch decomposition.  It is enough to clip the lower predicate against each
high-side piece.  This file formalizes that exact algebraic step; it makes no
claim that the clipped pieces have constant geometric complexity.
-/

/--
One-sided mismatch identity for a disjoint three-piece partition of the
high-threshold region.  The lower-threshold contribution is split by
intersecting its predicate with each high-side piece.
-/
theorem oneSidedBranchMismatch_identity
    {α : Type*} [DecidableEq α]
    (A P L R : Finset α)
    (low high : α → Prop) [DecidablePred low] [DecidablePred high]
    (w : α → ℤ)
    (hlow : ∀ z, low z → high z)
    (hpartition : A.filter high = (P ∪ L) ∪ R)
    (hPL : Disjoint P L)
    (hPR : Disjoint P R)
    (hLR : Disjoint L R) :
    (∑ z ∈ A.filter high, w z) -
        (∑ z ∈ A.filter low, w z) =
      ((∑ z ∈ P, w z) - (∑ z ∈ P.filter low, w z)) +
        ((∑ z ∈ L, w z) - (∑ z ∈ L.filter low, w z)) +
        ((∑ z ∈ R, w z) - (∑ z ∈ R.filter low, w z)) := by
  classical
  have hpartsSubset : (P ∪ L) ∪ R ⊆ A.filter high := by
    rw [← hpartition]
  have hPLR : Disjoint (P ∪ L) R := by
    apply Finset.disjoint_left.mpr
    intro z hzPL hzR
    rcases Finset.mem_union.mp hzPL with hzP | hzL
    · exact (Finset.disjoint_left.mp hPR) hzP hzR
    · exact (Finset.disjoint_left.mp hLR) hzL hzR
  have hPLlow : Disjoint (P.filter low) (L.filter low) := by
    apply Finset.disjoint_left.mpr
    intro z hzP hzL
    exact (Finset.disjoint_left.mp hPL)
      (Finset.mem_filter.mp hzP).1
      (Finset.mem_filter.mp hzL).1
  have hPLRlow : Disjoint (P.filter low ∪ L.filter low) (R.filter low) := by
    apply Finset.disjoint_left.mpr
    intro z hzPL hzR
    rcases Finset.mem_union.mp hzPL with hzP | hzL
    · exact (Finset.disjoint_left.mp hPR)
        (Finset.mem_filter.mp hzP).1
        (Finset.mem_filter.mp hzR).1
    · exact (Finset.disjoint_left.mp hLR)
        (Finset.mem_filter.mp hzL).1
        (Finset.mem_filter.mp hzR).1
  have hlowPartition :
      A.filter low =
        (P.filter low ∪ L.filter low) ∪ R.filter low := by
    ext z
    simp only [Finset.mem_filter, Finset.mem_union]
    constructor
    · rintro ⟨hzA, hlo⟩
      have hzHigh : z ∈ A.filter high :=
        Finset.mem_filter.mpr ⟨hzA, hlow z hlo⟩
      rw [hpartition] at hzHigh
      rcases Finset.mem_union.mp hzHigh with hzPL | hzR
      · rcases Finset.mem_union.mp hzPL with hzP | hzL
        · exact Or.inl (Or.inl ⟨hzP, hlo⟩)
        · exact Or.inl (Or.inr ⟨hzL, hlo⟩)
      · exact Or.inr ⟨hzR, hlo⟩
    · rintro ((⟨hzP, hlo⟩ | ⟨hzL, hlo⟩) | ⟨hzR, hlo⟩)
      · have hzParts : z ∈ (P ∪ L) ∪ R := by simp [hzP]
        have hzHigh := hpartsSubset hzParts
        exact ⟨(Finset.mem_filter.mp hzHigh).1, hlo⟩
      · have hzParts : z ∈ (P ∪ L) ∪ R := by simp [hzL]
        have hzHigh := hpartsSubset hzParts
        exact ⟨(Finset.mem_filter.mp hzHigh).1, hlo⟩
      · have hzParts : z ∈ (P ∪ L) ∪ R := by simp [hzR]
        have hzHigh := hpartsSubset hzParts
        exact ⟨(Finset.mem_filter.mp hzHigh).1, hlo⟩
  have hhighSum :
      (∑ z ∈ A.filter high, w z) =
        (∑ z ∈ P, w z) + (∑ z ∈ L, w z) + (∑ z ∈ R, w z) := by
    rw [hpartition, Finset.sum_union hPLR, Finset.sum_union hPL]
  have hlowSum :
      (∑ z ∈ A.filter low, w z) =
        (∑ z ∈ P.filter low, w z) +
          (∑ z ∈ L.filter low, w z) +
          (∑ z ∈ R.filter low, w z) := by
    rw [hlowPartition, Finset.sum_union hPLRlow,
      Finset.sum_union hPLlow]
  rw [hhighSum, hlowSum]
  ring

end Paired
end DirichletDivisor
