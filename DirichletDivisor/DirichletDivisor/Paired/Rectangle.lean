import DirichletDivisor.Paired.Basic

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

/-!
# Exact difference of two integer rectangles

The difference is cut first in the horizontal coordinate.  Over the common
horizontal interval, it is then cut in the vertical coordinate.  The
half-open integer endpoints make the four resulting rectangles disjoint,
including when the two original rectangles do not overlap.
-/

/-- The part of an interval strictly to the left of a cut. -/
def intervalLeftPart (lo hi cut : ℤ) : Finset ℤ :=
  Finset.Icc lo (min hi (cut - 1))

/-- The part of an interval strictly to the right of a cut. -/
def intervalRightPart (lo hi cut : ℤ) : Finset ℤ :=
  Finset.Icc (max lo (cut + 1)) hi

/-- The intersection of two integer intervals, written as one interval. -/
def intervalOverlap (lo hi lo' hi' : ℤ) : Finset ℤ :=
  Finset.Icc (max lo lo') (min hi hi')

/-- Exact one-dimensional decomposition of an interval difference. -/
theorem interval_sdiff_eq_two (lo hi lo' hi' : ℤ)
    (hlo : lo ≤ hi) (hlo' : lo' ≤ hi') :
    Finset.Icc lo hi \ Finset.Icc lo' hi' =
      intervalLeftPart lo hi lo' ∪ intervalRightPart lo hi hi' := by
  ext x
  simp only [Finset.mem_sdiff, Finset.mem_Icc, Finset.mem_union,
    intervalLeftPart, intervalRightPart, le_min_iff, max_le_iff]
  omega

/-- An axis-parallel integer rectangle in a common chart. -/
def rectangle (tLo tHi sLo sHi : ℤ) : Finset (ℤ × ℤ) :=
  Finset.Icc tLo tHi ×ˢ Finset.Icc sLo sHi

/-- Left vertical strip in the difference of two rectangles. -/
def leftRectPiece (tLo tHi sLo sHi tLo' : ℤ) :
    Finset (ℤ × ℤ) :=
  intervalLeftPart tLo tHi tLo' ×ˢ Finset.Icc sLo sHi

/-- Right vertical strip in the difference of two rectangles. -/
def rightRectPiece (tLo tHi sLo sHi tHi' : ℤ) :
    Finset (ℤ × ℤ) :=
  intervalRightPart tLo tHi tHi' ×ˢ Finset.Icc sLo sHi

/-- Lower horizontal strip over the common horizontal interval. -/
def bottomRectPiece
    (tLo tHi sLo sHi tLo' tHi' sLo' : ℤ) :
    Finset (ℤ × ℤ) :=
  intervalOverlap tLo tHi tLo' tHi' ×ˢ intervalLeftPart sLo sHi sLo'

/-- Upper horizontal strip over the common horizontal interval. -/
def topRectPiece
    (tLo tHi sLo sHi tLo' tHi' sHi' : ℤ) :
    Finset (ℤ × ℤ) :=
  intervalOverlap tLo tHi tLo' tHi' ×ˢ intervalRightPart sLo sHi sHi'

/--
The difference of two valid integer rectangles is a union of at most four
axis-parallel integer rectangles.  The formula remains valid when the two
rectangles are disjoint or only touch at an excluded endpoint.
-/
theorem rectangle_sdiff_eq_four
    (tLo tHi sLo sHi tLo' tHi' sLo' sHi' : ℤ)
    (ht₀ : tLo ≤ tHi) (hs₀ : sLo ≤ sHi)
    (ht₁ : tLo' ≤ tHi') (hs₁ : sLo' ≤ sHi') :
    rectangle tLo tHi sLo sHi \ rectangle tLo' tHi' sLo' sHi' =
      (((leftRectPiece tLo tHi sLo sHi tLo' ∪
          rightRectPiece tLo tHi sLo sHi tHi') ∪
          bottomRectPiece tLo tHi sLo sHi tLo' tHi' sLo') ∪
          topRectPiece tLo tHi sLo sHi tLo' tHi' sHi') := by
  ext z
  rcases z with ⟨t, s⟩
  simp [rectangle, leftRectPiece, rightRectPiece,
    bottomRectPiece, topRectPiece, intervalLeftPart,
    intervalRightPart, intervalOverlap, Finset.mem_product,
    Finset.mem_Icc, le_min_iff, max_le_iff]
  omega

/-- The four rectangles in the difference decomposition are pairwise disjoint. -/
theorem rectangle_sdiff_four_disjoint
    (tLo tHi sLo sHi tLo' tHi' sLo' sHi' : ℤ)
    (ht₀ : tLo ≤ tHi) (hs₀ : sLo ≤ sHi)
    (ht₁ : tLo' ≤ tHi') (hs₁ : sLo' ≤ sHi') :
    Disjoint (leftRectPiece tLo tHi sLo sHi tLo')
        (rightRectPiece tLo tHi sLo sHi tHi') ∧
    Disjoint (leftRectPiece tLo tHi sLo sHi tLo')
        (bottomRectPiece tLo tHi sLo sHi tLo' tHi' sLo') ∧
    Disjoint (leftRectPiece tLo tHi sLo sHi tLo')
        (topRectPiece tLo tHi sLo sHi tLo' tHi' sHi') ∧
    Disjoint (rightRectPiece tLo tHi sLo sHi tHi')
        (bottomRectPiece tLo tHi sLo sHi tLo' tHi' sLo') ∧
    Disjoint (rightRectPiece tLo tHi sLo sHi tHi')
        (topRectPiece tLo tHi sLo sHi tLo' tHi' sHi') ∧
    Disjoint
        (bottomRectPiece tLo tHi sLo sHi tLo' tHi' sLo')
        (topRectPiece tLo tHi sLo sHi tLo' tHi' sHi') := by
  classical
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals
    apply Finset.disjoint_left.mpr
    intro z hz₁ hz₂
    rcases z with ⟨t, s⟩
    simp [leftRectPiece, rightRectPiece, bottomRectPiece,
      topRectPiece, intervalLeftPart, intervalRightPart,
      intervalOverlap, Finset.mem_product, Finset.mem_Icc,
      le_min_iff, max_le_iff] at hz₁ hz₂
    omega


/-- Exact weighted sum decomposition over the four disjoint difference strips. -/
theorem rectangle_sdiff_sum_eq_four
    (tLo tHi sLo sHi tLo' tHi' sLo' sHi' : ℤ)
    (ht₀ : tLo ≤ tHi) (hs₀ : sLo ≤ sHi)
    (ht₁ : tLo' ≤ tHi') (hs₁ : sLo' ≤ sHi')
    (f : ℤ × ℤ → ℤ) :
    (∑ z ∈ rectangle tLo tHi sLo sHi \ rectangle tLo' tHi' sLo' sHi', f z) =
      (((∑ z ∈ leftRectPiece tLo tHi sLo sHi tLo', f z) +
          (∑ z ∈ rightRectPiece tLo tHi sLo sHi tHi', f z)) +
          (∑ z ∈ bottomRectPiece tLo tHi sLo sHi tLo' tHi' sLo', f z)) +
          (∑ z ∈ topRectPiece tLo tHi sLo sHi tLo' tHi' sHi', f z) := by
  classical
  let L := leftRectPiece tLo tHi sLo sHi tLo'
  let R := rightRectPiece tLo tHi sLo sHi tHi'
  let B := bottomRectPiece tLo tHi sLo sHi tLo' tHi' sLo'
  let T := topRectPiece tLo tHi sLo sHi tLo' tHi' sHi'
  have hparts : rectangle tLo tHi sLo sHi \ rectangle tLo' tHi' sLo' sHi' =
      (((L ∪ R) ∪ B) ∪ T) := by
    simpa [L, R, B, T] using
      rectangle_sdiff_eq_four tLo tHi sLo sHi tLo' tHi' sLo' sHi'
        ht₀ hs₀ ht₁ hs₁
  obtain ⟨hLR, hLB, hLT, hRB, hRT, hBT⟩ :=
    rectangle_sdiff_four_disjoint
      tLo tHi sLo sHi tLo' tHi' sLo' sHi' ht₀ hs₀ ht₁ hs₁
  have hLRB : Disjoint (L ∪ R) B := by
    apply Finset.disjoint_left.mpr
    intro z hz hzb
    rcases Finset.mem_union.mp hz with hzl | hzr
    · exact (Finset.disjoint_left.mp hLB) hzl hzb
    · exact (Finset.disjoint_left.mp hRB) hzr hzb
  have hLRTB : Disjoint ((L ∪ R) ∪ B) T := by
    apply Finset.disjoint_left.mpr
    intro z hz hzt
    rcases Finset.mem_union.mp hz with hzlOrR | hzb
    · rcases Finset.mem_union.mp hzlOrR with hzl | hzr
      · exact (Finset.disjoint_left.mp hLT) hzl hzt
      · exact (Finset.disjoint_left.mp hRT) hzr hzt
    · exact (Finset.disjoint_left.mp hBT) hzb hzt
  rw [hparts, Finset.sum_union hLRTB,
    Finset.sum_union hLRB, Finset.sum_union hLR]
  simp [L, R, B, T]

end Paired
end DirichletDivisor
