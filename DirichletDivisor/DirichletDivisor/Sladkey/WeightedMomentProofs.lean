import DirichletDivisor.Sladkey.WeightedAlgebra

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The six ordinary moments of a finite set determine the sum of the local
quadratic weights.  This is the algebraic interface used by both the
recursive polygon N and the top-level polygon M.
-/
theorem weightedPolygonN_eq_sum_of_moments
    (n : ℕ) (N : Node) (S : Finset (ℕ × ℕ)) (M : Moment6)
    (h00 : M.m00 = ∑ z ∈ S, (1 : ℤ))
    (h10 : M.m10 = ∑ z ∈ S, (z.1 : ℤ))
    (h01 : M.m01 = ∑ z ∈ S, (z.2 : ℤ))
    (h20 : M.m20 = ∑ z ∈ S, (z.1 : ℤ) ^ 2)
    (h11 : M.m11 = ∑ z ∈ S, (z.1 : ℤ) * (z.2 : ℤ))
    (h02 : M.m02 = ∑ z ∈ S, (z.2 : ℤ) ^ 2) :
    weightedPolygonN n N M =
      ∑ z ∈ S, weightedPoint n N z.1 z.2 := by
  classical
  calc
    weightedPolygonN n N M =
        ∑ z ∈ S,
          ((n : ℤ) + 1
            + (N.F.q : ℤ) *
                ((z.1 : ℤ) ^ 2 + 2 * (N.c1 : ℤ) * (z.1 : ℤ)
                  + (N.c1 : ℤ) ^ 2)
            - (N.F.K : ℤ) *
                ((z.1 : ℤ) * (z.2 : ℤ)
                  + (N.c1 : ℤ) * (z.2 : ℤ)
                  + (N.c2 : ℤ) * (z.1 : ℤ)
                  + (N.c1 : ℤ) * (N.c2 : ℤ))
            + (N.F.p : ℤ) *
                ((z.2 : ℤ) ^ 2 + 2 * (N.c2 : ℤ) * (z.2 : ℤ)
                  + (N.c2 : ℤ) ^ 2)) := by
      have hd :
          (∑ z ∈ S,
            ((n : ℤ) + 1
              + (N.F.q : ℤ) *
                  ((z.1 : ℤ) ^ 2 + 2 * (N.c1 : ℤ) * (z.1 : ℤ)
                    + (N.c1 : ℤ) ^ 2)
              - (N.F.K : ℤ) *
                  ((z.1 : ℤ) * (z.2 : ℤ)
                    + (N.c1 : ℤ) * (z.2 : ℤ)
                    + (N.c2 : ℤ) * (z.1 : ℤ)
                    + (N.c1 : ℤ) * (N.c2 : ℤ))
              + (N.F.p : ℤ) *
                  ((z.2 : ℤ) ^ 2 + 2 * (N.c2 : ℤ) * (z.2 : ℤ)
                    + (N.c2 : ℤ) ^ 2))) =
          ∑ z ∈ S,
            (((n : ℤ) + 1) * 1
              + (N.F.q : ℤ) * (z.1 : ℤ) ^ 2
              + (2 * (N.F.q : ℤ) * (N.c1 : ℤ)) * (z.1 : ℤ)
              + ((N.F.q : ℤ) * (N.c1 : ℤ) ^ 2) * 1
              - (N.F.K : ℤ) * ((z.1 : ℤ) * (z.2 : ℤ))
              - ((N.F.K : ℤ) * (N.c1 : ℤ)) * (z.2 : ℤ)
              - ((N.F.K : ℤ) * (N.c2 : ℤ)) * (z.1 : ℤ)
              - ((N.F.K : ℤ) * (N.c1 : ℤ) * (N.c2 : ℤ)) * 1
              + (N.F.p : ℤ) * (z.2 : ℤ) ^ 2
              + (2 * (N.F.p : ℤ) * (N.c2 : ℤ)) * (z.2 : ℤ)
              + ((N.F.p : ℤ) * (N.c2 : ℤ) ^ 2) * 1) :=
        Finset.sum_congr rfl (fun z _ => by ring)
      refine Eq.trans ?_ hd.symm
      simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.mul_sum]
      simp only [weightedPolygonN]
      rw [h00, h10, h01, h20, h11, h02]
      ring
    _ = ∑ z ∈ S, weightedPoint n N z.1 z.2 := by
      apply Finset.sum_congr rfl
      intro z _
      simp only [weightedPoint]
      ring

end Sladkey
end DirichletDivisor
