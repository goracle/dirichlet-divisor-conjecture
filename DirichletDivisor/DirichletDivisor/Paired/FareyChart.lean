import DirichletDivisor.Paired.Rectangle
import DirichletDivisor.Sladkey.WeightedAlgebra

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# Unimodular Farey charts for paired cells

The chart sends an integer point (t,s) to the product coordinates (x,y)
associated to a Farey pair.  This is the global-coordinate version of the
weightedX/weightedY map already used by the Sladkey node algebra.
-/

/-- Farey chart coordinates: x = b₂t - b₁s and y = a₁s - a₂t. -/
def fareyCoord (F : Farey) (z : ℤ × ℤ) : ℤ × ℤ :=
  ((F.b2 : ℤ) * z.1 - (F.b1 : ℤ) * z.2,
    (F.a1 : ℤ) * z.2 - (F.a2 : ℤ) * z.1)

/-- The inverse Farey chart recovers the original integer coordinates. -/
theorem fareyCoord_inverse (F : Farey) (t s : ℤ) :
    (F.a1 : ℤ) * (fareyCoord F (t, s)).1 +
        (F.b1 : ℤ) * (fareyCoord F (t, s)).2 = t ∧
      (F.a2 : ℤ) * (fareyCoord F (t, s)).1 +
        (F.b2 : ℤ) * (fareyCoord F (t, s)).2 = s := by
  have hdet : (F.a1 : ℤ) * (F.b2 : ℤ) =
      (F.a2 : ℤ) * (F.b1 : ℤ) + 1 := by
    exact_mod_cast F.det
  constructor
  · dsimp [fareyCoord]
    linear_combination t * hdet
  · dsimp [fareyCoord]
    linear_combination s * hdet

/-- A Farey chart is injective on the integer lattice. -/
theorem fareyCoord_injective (F : Farey) :
    Function.Injective (fareyCoord F) := by
  intro p q hpq
  obtain ⟨hpt, hps⟩ := fareyCoord_inverse F p.1 p.2
  obtain ⟨hqt, hqs⟩ := fareyCoord_inverse F q.1 q.2
  have hx : (fareyCoord F p).1 = (fareyCoord F q).1 :=
    congrArg Prod.fst hpq
  have hy : (fareyCoord F p).2 = (fareyCoord F q).2 :=
    congrArg Prod.snd hpq
  apply Prod.ext
  · calc
      p.1 = (F.a1 : ℤ) * (fareyCoord F p).1 +
          (F.b1 : ℤ) * (fareyCoord F p).2 := hpt.symm
      _ = (F.a1 : ℤ) * (fareyCoord F q).1 +
          (F.b1 : ℤ) * (fareyCoord F q).2 := by rw [hx, hy]
      _ = q.1 := hqt
  · calc
      p.2 = (F.a2 : ℤ) * (fareyCoord F p).1 +
          (F.b2 : ℤ) * (fareyCoord F p).2 := hps.symm
      _ = (F.a2 : ℤ) * (fareyCoord F q).1 +
          (F.b2 : ℤ) * (fareyCoord F q).2 := by rw [hx, hy]
      _ = q.2 := hqs

/-- The paired product-region identity in a fixed Farey chart. -/
theorem pairedFareyRegionDifference_identity
    (F : Farey) (B₀ B₁ : Finset (ℤ × ℤ)) (a b : ℤ)
    (hab : a ≤ b) (P : ℤ → ℤ) :
    regionSum (fareyCoord F) B₁ b P -
        regionSum (fareyCoord F) B₀ a P =
      bandSum (fareyCoord F) (B₀ ∩ B₁) a b P +
        regionSum (fareyCoord F) (B₁ \ B₀) b P -
        regionSum (fareyCoord F) (B₀ \ B₁) a P :=
  pairedRegionDifference_identity (fareyCoord F) B₀ B₁ a b hab P

/-- The node-local weighted coordinates are the Farey chart of its shifted
integer coordinates. This is definitional, not an additional geometric
assumption. -/
theorem node_weightedCoordinates_eq_fareyCoord
    (N : Sladkey.Node) (u v : ℕ) :
    (N.weightedX u v, N.weightedY u v) =
      fareyCoord N.F (N.tt u, N.ss v) := rfl


/-- The complete paired-rectangle identity in the determinant-one Farey chart. -/
theorem pairedFareyRectangleRegionDifference_identity
    (F : Farey)
    (tLo₀ tHi₀ sLo₀ sHi₀ tLo₁ tHi₁ sLo₁ sHi₁ : ℤ)
    (ht₀ : tLo₀ ≤ tHi₀) (hs₀ : sLo₀ ≤ sHi₀)
    (ht₁ : tLo₁ ≤ tHi₁) (hs₁ : sLo₁ ≤ sHi₁)
    (a b : ℤ) (hab : a ≤ b) (P : ℤ → ℤ) :
    regionSum (fareyCoord F) (rectangle tLo₁ tHi₁ sLo₁ sHi₁) b P -
        regionSum (fareyCoord F) (rectangle tLo₀ tHi₀ sLo₀ sHi₀) a P =
      bandSum (fareyCoord F)
          (rectangle tLo₀ tHi₀ sLo₀ sHi₀ ∩
            rectangle tLo₁ tHi₁ sLo₁ sHi₁) a b P +
        (((regionSum (fareyCoord F)
              (leftRectPiece tLo₁ tHi₁ sLo₁ sHi₁ tLo₀) b P +
            regionSum (fareyCoord F)
              (rightRectPiece tLo₁ tHi₁ sLo₁ sHi₁ tHi₀) b P) +
            regionSum (fareyCoord F)
              (bottomRectPiece tLo₁ tHi₁ sLo₁ sHi₁
                tLo₀ tHi₀ sLo₀) b P) +
            regionSum (fareyCoord F)
              (topRectPiece tLo₁ tHi₁ sLo₁ sHi₁
                tLo₀ tHi₀ sHi₀) b P) -
        (((regionSum (fareyCoord F)
              (leftRectPiece tLo₀ tHi₀ sLo₀ sHi₀ tLo₁) a P +
            regionSum (fareyCoord F)
              (rightRectPiece tLo₀ tHi₀ sLo₀ sHi₀ tHi₁) a P) +
            regionSum (fareyCoord F)
              (bottomRectPiece tLo₀ tHi₀ sLo₀ sHi₀
                tLo₁ tHi₁ sLo₁) a P) +
            regionSum (fareyCoord F)
              (topRectPiece tLo₀ tHi₀ sLo₀ sHi₀
                tLo₁ tHi₁ sHi₁) a P) :=
  pairedRectangleRegionDifference_identity (fareyCoord F)
    tLo₀ tHi₀ sLo₀ sHi₀ tLo₁ tHi₁ sLo₁ sHi₁
    ht₀ hs₀ ht₁ hs₁ a b hab P

end Paired
end DirichletDivisor
