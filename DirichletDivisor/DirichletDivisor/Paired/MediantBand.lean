import DirichletDivisor.Paired.GeneralWeightPartition

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/--
The mediant linear form is the sum of the two Farey coordinates.
This is the exact integral identity behind mediant-line localization.
-/
theorem mediant_sq_sub_four_D_H (N : Node) (u v : ℕ) :
    (N.tt u + N.ss v) ^ 2 - 4 * (N.F.D : ℤ) * N.H u v =
      ((((N.F.a1 + N.F.a2 : ℕ) : ℤ) * N.weightedX u v -
        ((N.F.b1 + N.F.b2 : ℕ) : ℤ) * N.weightedY u v) ^ 2) := by
  have hcoords := N.weightedCoordinates_inverse u v
  have hsum :
      N.tt u + N.ss v =
        ((N.F.a1 + N.F.a2 : ℕ) : ℤ) * N.weightedX u v +
          ((N.F.b1 + N.F.b2 : ℕ) : ℤ) * N.weightedY u v := by
    rcases hcoords with ⟨ht, hs⟩
    calc
      N.tt u + N.ss v =
          ((N.F.a1 : ℤ) * N.weightedX u v +
            (N.F.b1 : ℤ) * N.weightedY u v) +
          ((N.F.a2 : ℤ) * N.weightedX u v +
            (N.F.b2 : ℤ) * N.weightedY u v) := by rw [ht, hs]
      _ = ((N.F.a1 + N.F.a2 : ℕ) : ℤ) * N.weightedX u v +
            ((N.F.b1 + N.F.b2 : ℕ) : ℤ) * N.weightedY u v := by
              push_cast
              ring
  have hD :
      (N.F.D : ℤ) =
        ((N.F.a1 + N.F.a2 : ℕ) : ℤ) *
          ((N.F.b1 + N.F.b2 : ℕ) : ℤ) := by
    simp [Farey.D, Nat.cast_mul, Nat.cast_add]
  calc
    (N.tt u + N.ss v) ^ 2 - 4 * (N.F.D : ℤ) * N.H u v =
        (((N.F.a1 + N.F.a2 : ℕ) : ℤ) * N.weightedX u v +
          ((N.F.b1 + N.F.b2 : ℕ) : ℤ) * N.weightedY u v) ^ 2 -
          4 * (((N.F.a1 + N.F.a2 : ℕ) : ℤ) *
            ((N.F.b1 + N.F.b2 : ℕ) : ℤ)) *
            (N.weightedX u v * N.weightedY u v) := by
              rw [hsum, hD, N.H_eq_weightedX_mul_weightedY]
    _ = (((N.F.a1 + N.F.a2 : ℕ) : ℤ) * N.weightedX u v -
          ((N.F.b1 + N.F.b2 : ℕ) : ℤ) * N.weightedY u v) ^ 2 := by ring

/-- The mediant square dominates four times the node determinant and product. -/
theorem four_D_H_le_mediant_sq (N : Node) (u v : ℕ) :
    4 * (N.F.D : ℤ) * N.H u v ≤ (N.tt u + N.ss v) ^ 2 := by
  have h := mediant_sq_sub_four_D_H N u v
  have hs := sq_nonneg
    (((N.F.a1 + N.F.a2 : ℕ) : ℤ) * N.weightedX u v -
      ((N.F.b1 + N.F.b2 : ℕ) : ℤ) * N.weightedY u v)
  nlinarith

/-- The branch polygon bounds the mediant form by its two diagonal caps. -/
theorem branchPoly_mediant_upper
    (N : Node) (u4 v4 v5 : ℕ) (p : ℕ × ℕ)
    (hp : p ∈ branchPoly N u4 v4 v5) :
    p.1 + p.2 + N.c1 + N.c2 ≤
      max (u4 + v4 + N.c1 + N.c2) (u4 + 1 + v5 + N.c1 + N.c2) := by
  have hp' := hp
  unfold branchPoly at hp'
  simp only [Finset.mem_filter, Finset.mem_product, Finset.mem_Icc, and_assoc] at hp'
  rcases hp' with ⟨_, _, _, _, hpoly⟩
  rcases hpoly with ⟨_, hsum⟩ | ⟨_, _, hsum⟩
  · exact (show p.1 + p.2 + N.c1 + N.c2 ≤
        u4 + v4 + N.c1 + N.c2 by omega).trans (le_max_left _ _)
  · exact (show p.1 + p.2 + N.c1 + N.c2 ≤
        u4 + 1 + v5 + N.c1 + N.c2 by omega).trans (le_max_right _ _)

/--
A branch polygon meeting the product band is confined to an interval of
integer mediant levels.  The lower bound is unconditional; the upper bound
uses only the exact definition of the branch polygon.
-/
theorem branchPoly_band_mediant_strip
    (n0 : ℕ) (N : Node) (u4 v4 v5 : ℕ) (p : ℕ × ℕ)
    (hp : p ∈ branchPoly N u4 v4 v5)
    (hband : (n0 : ℤ) < N.H p.1 p.2) :
    Nat.sqrt (4 * N.F.D * n0) < p.1 + p.2 + N.c1 + N.c2 ∧
      p.1 + p.2 + N.c1 + N.c2 ≤
        max (u4 + v4 + N.c1 + N.c2) (u4 + 1 + v5 + N.c1 + N.c2) := by
  have hDposNat : 0 < N.F.D := by
    rw [N.F.D_eq]
    have hK := N.F.K_pos
    omega
  have hDpos : 0 < (N.F.D : ℤ) := by exact_mod_cast hDposNat
  have hgap : 0 < N.H p.1 p.2 - (n0 : ℤ) := sub_pos.mpr hband
  have hprod :
      0 < 4 * (N.F.D : ℤ) * (N.H p.1 p.2 - (n0 : ℤ)) := by positivity
  have hId := mediant_sq_sub_four_D_H N p.1 p.2
  have hsqZ :
      4 * (N.F.D : ℤ) * (n0 : ℤ) <
        (N.tt p.1 + N.ss p.2) ^ 2 := by
    have hnonneg := sq_nonneg
      (((N.F.a1 + N.F.a2 : ℕ) : ℤ) * N.weightedX p.1 p.2 -
        ((N.F.b1 + N.F.b2 : ℕ) : ℤ) * N.weightedY p.1 p.2)
    nlinarith
  have hsumCast :
      ((p.1 + p.2 + N.c1 + N.c2 : ℕ) : ℤ) =
        N.tt p.1 + N.ss p.2 := by
    simp only [Node.tt, Node.ss, Nat.cast_add]
    ring
  have hsqNat :
      4 * N.F.D * n0 < (p.1 + p.2 + N.c1 + N.c2) ^ 2 := by
    have hsqZ' :
        ((4 * N.F.D * n0 : ℕ) : ℤ) <
          ((p.1 + p.2 + N.c1 + N.c2 : ℕ) : ℤ) ^ 2 := by
      calc
        ((4 * N.F.D * n0 : ℕ) : ℤ) =
            4 * (N.F.D : ℤ) * (n0 : ℤ) := by norm_cast
        _ < (N.tt p.1 + N.ss p.2) ^ 2 := hsqZ
        _ = ((p.1 + p.2 + N.c1 + N.c2 : ℕ) : ℤ) ^ 2 := by
              rw [← hsumCast]
    exact_mod_cast hsqZ'
  refine ⟨(Nat.sqrt_lt').2 hsqNat, ?_⟩
  exact branchPoly_mediant_upper N u4 v4 v5 p hp

end Paired
end DirichletDivisor
