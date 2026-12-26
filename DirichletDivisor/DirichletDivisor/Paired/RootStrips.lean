import DirichletDivisor.Paired.Rectangle
import DirichletDivisor.Paired.RootStability

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

/-!
# Thin strips in the root-box symmetric difference

Formalizes §3 of `notes/old_notes/4-15_root_pair_stability.md`.  If the four edges of two
integer rectangles move by at most `d`, then each of the four disjoint pieces
of `rectangle₁ \ rectangle₀` (see `rectangle_sdiff_eq_four`) has a factor
interval with at most `d` elements; this also covers the disjoint-rectangle
case, since the pieces are cut with `min`/`max` against the other rectangle's
edge.  Specializing `d = 13` with `root_edges_displacement` gives that the
correction region in `B₁ \ B₀` is a union of `O(1)` slices of thickness ≤ 13.
-/

theorem intervalLeftPart_card_le (lo hi cut : ℤ) (d : ℕ)
    (h : cut - lo ≤ (d : ℤ)) :
    (intervalLeftPart lo hi cut).card ≤ d := by
  rw [intervalLeftPart, Int.card_Icc]
  omega

theorem intervalRightPart_card_le (lo hi cut : ℤ) (d : ℕ)
    (h : hi - cut ≤ (d : ℤ)) :
    (intervalRightPart lo hi cut).card ≤ d := by
  rw [intervalRightPart, Int.card_Icc]
  omega

/-- The thin factor of each of the four strips has at most `d` elements. -/
theorem rect_sdiff_thin_factors
    (tLo₀ tHi₀ sLo₀ sHi₀ tLo₁ tHi₁ sLo₁ sHi₁ : ℤ) (d : ℕ)
    (hL : tLo₀ - tLo₁ ≤ (d : ℤ)) (hR : tHi₁ - tHi₀ ≤ (d : ℤ))
    (hB : sLo₀ - sLo₁ ≤ (d : ℤ)) (hT : sHi₁ - sHi₀ ≤ (d : ℤ)) :
    (intervalLeftPart tLo₁ tHi₁ tLo₀).card ≤ d ∧
    (intervalRightPart tLo₁ tHi₁ tHi₀).card ≤ d ∧
    (intervalLeftPart sLo₁ sHi₁ sLo₀).card ≤ d ∧
    (intervalRightPart sLo₁ sHi₁ sHi₀).card ≤ d :=
  ⟨intervalLeftPart_card_le _ _ _ d hL, intervalRightPart_card_le _ _ _ d hR,
    intervalLeftPart_card_le _ _ _ d hB, intervalRightPart_card_le _ _ _ d hT⟩

theorem leftRectPiece_card_le (tLo tHi sLo sHi tLo' : ℤ) (d : ℕ)
    (h : tLo' - tLo ≤ (d : ℤ)) :
    (leftRectPiece tLo tHi sLo sHi tLo').card ≤
      d * (Finset.Icc sLo sHi).card := by
  rw [leftRectPiece, Finset.card_product]
  exact Nat.mul_le_mul (intervalLeftPart_card_le _ _ _ d h) le_rfl

theorem rightRectPiece_card_le (tLo tHi sLo sHi tHi' : ℤ) (d : ℕ)
    (h : tHi - tHi' ≤ (d : ℤ)) :
    (rightRectPiece tLo tHi sLo sHi tHi').card ≤
      d * (Finset.Icc sLo sHi).card := by
  rw [rightRectPiece, Finset.card_product]
  exact Nat.mul_le_mul (intervalRightPart_card_le _ _ _ d h) le_rfl

theorem bottomRectPiece_card_le (tLo tHi sLo sHi tLo' tHi' sLo' : ℤ) (d : ℕ)
    (h : sLo' - sLo ≤ (d : ℤ)) :
    (bottomRectPiece tLo tHi sLo sHi tLo' tHi' sLo').card ≤
      (intervalOverlap tLo tHi tLo' tHi').card * d := by
  rw [bottomRectPiece, Finset.card_product]
  exact Nat.mul_le_mul le_rfl (intervalLeftPart_card_le _ _ _ d h)

theorem topRectPiece_card_le (tLo tHi sLo sHi tLo' tHi' sHi' : ℤ) (d : ℕ)
    (h : sHi - sHi' ≤ (d : ℤ)) :
    (topRectPiece tLo tHi sLo sHi tLo' tHi' sHi').card ≤
      (intervalOverlap tLo tHi tLo' tHi').card * d := by
  rw [topRectPiece, Finset.card_product]
  exact Nat.mul_le_mul le_rfl (intervalRightPart_card_le _ _ _ d h)

/-- The root box at threshold `n` in the root Farey chart: `t ∈ [T0, T1]`,
`z ∈ [Z0, Z1]`. -/
def rootRect (a n : ℕ) : Finset (ℤ × ℤ) :=
  rectangle (rootT0 a n) (rootT1 a n) (rootZ0 a n) (rootZ1 a n)

/-- **§3 of the root-pair note.**  The four strips of `B₁ \ B₀` (`B₁` at
`n₀ + Δ`, `B₀` at `n₀`) each have a factor interval of at most `13` elements. -/
theorem rootRect_sdiff_thin (a n0 Δ : ℕ) (ha : 1 ≤ a) (hn0 : 1 ≤ n0)
    (hc0 : a ^ 3 ≤ n0) (hc1 : (a + 1) ^ 3 ≤ n0)
    (hb0 : 4 * Δ ^ 2 * a ≤ 441 * n0)
    (hb1 : 4 * Δ ^ 2 * (a + 1) ≤ 441 * n0)
    (hΔ : Δ ^ 2 ≤ 4 * a * n0) :
    (intervalLeftPart (rootT0 a (n0 + Δ)) (rootT1 a (n0 + Δ))
        (rootT0 a n0)).card ≤ 13 ∧
    (intervalRightPart (rootT0 a (n0 + Δ)) (rootT1 a (n0 + Δ))
        (rootT1 a n0)).card ≤ 13 ∧
    (intervalLeftPart (rootZ0 a (n0 + Δ)) (rootZ1 a (n0 + Δ))
        (rootZ0 a n0)).card ≤ 13 ∧
    (intervalRightPart (rootZ0 a (n0 + Δ)) (rootZ1 a (n0 + Δ))
        (rootZ1 a n0)).card ≤ 13 := by
  obtain ⟨h0, h1, h2, h3⟩ :=
    root_edges_displacement a n0 Δ ha hn0 hc0 hc1 hb0 hb1 hΔ
  obtain ⟨h0a, h0b⟩ := abs_le.mp h0
  obtain ⟨h1a, h1b⟩ := abs_le.mp h1
  obtain ⟨h2a, h2b⟩ := abs_le.mp h2
  obtain ⟨h3a, h3b⟩ := abs_le.mp h3
  exact rect_sdiff_thin_factors _ _ _ _ _ _ _ _ 13
    (by omega) (by omega) (by omega) (by omega)

/-- Exact four-strip decomposition of `B₁ \ B₀` for the root boxes, together
with the thickness bound. -/
theorem rootRect_sdiff_eq_four (a n0 Δ : ℕ)
    (ht₀ : rootT0 a n0 ≤ rootT1 a n0) (hs₀ : rootZ0 a n0 ≤ rootZ1 a n0)
    (ht₁ : rootT0 a (n0 + Δ) ≤ rootT1 a (n0 + Δ))
    (hs₁ : rootZ0 a (n0 + Δ) ≤ rootZ1 a (n0 + Δ)) :
    rootRect a (n0 + Δ) \ rootRect a n0 =
      (((leftRectPiece (rootT0 a (n0 + Δ)) (rootT1 a (n0 + Δ))
            (rootZ0 a (n0 + Δ)) (rootZ1 a (n0 + Δ)) (rootT0 a n0) ∪
          rightRectPiece (rootT0 a (n0 + Δ)) (rootT1 a (n0 + Δ))
            (rootZ0 a (n0 + Δ)) (rootZ1 a (n0 + Δ)) (rootT1 a n0)) ∪
          bottomRectPiece (rootT0 a (n0 + Δ)) (rootT1 a (n0 + Δ))
            (rootZ0 a (n0 + Δ)) (rootZ1 a (n0 + Δ))
            (rootT0 a n0) (rootT1 a n0) (rootZ0 a n0)) ∪
          topRectPiece (rootT0 a (n0 + Δ)) (rootT1 a (n0 + Δ))
            (rootZ0 a (n0 + Δ)) (rootZ1 a (n0 + Δ))
            (rootT0 a n0) (rootT1 a n0) (rootZ1 a n0)) :=
  rectangle_sdiff_eq_four _ _ _ _ _ _ _ _ ht₁ hs₁ ht₀ hs₀

end Paired
end DirichletDivisor
