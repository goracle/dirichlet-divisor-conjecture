import DirichletDivisor.Sladkey.WeightedHeadCurvature
import DirichletDivisor.Sladkey.RightLineage

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The right-of-right head case: a branching right child whose own right child
is wide. The existing right-block estimate and right-child K-survival bound
combine to give the 5/12 curvature needed by weighted child-entry bounds.
-/
theorem right_head_curvature_five_twelfths (n : ℕ) (P L R : Node) (w : ℕ)
    (hP : step n 10 P = .branch w L R) (hI : OffInv n P)
    (hp : 0 < P.F.p) (hq : 0 < P.F.q)
    (hbox : BoxAt n (postStrip n P)) (hn6 : 1000000 ≤ n)
    (hR11 : 10 + 1 ≤ R.h)
    (hg : gOf n (postStrip n P) < eps1 n (postStrip n P) - 1) :
    (P.F.D : ℝ) ≤ (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) := by
  have hn : 0 < n := by omega
  have hB := right_child_B n P L R w hP hI hp hq hn6 hbox hR11
  have hdim := step_branch_dims n 10 P L R w hP
  have hcore : stepCore n 10 (postStrip n P) = .branch w L R := by
    rw [← step_eq_core n 10 P hdim.1 hdim.2]
    exact hP
  have hq0 : (0 : ℝ) < (P.F.q : ℝ) := by exact_mod_cast hq
  have hDpos : (0 : ℝ) < (P.F.D : ℝ) := by
    have : 0 < P.F.D := lt_of_lt_of_le hp P.F.p_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hcube : (P.F.D : ℝ) ^ 3 ≤ (5 / 12 : ℝ) ^ 2 * (n : ℝ) := by
    by_cases hc : 270 * P.F.q ≤ P.F.D
    · have hblock := right_block_kappa_band n 10 (postStrip n P) L R w
        (postStrip_inv n P hI)
        (by rw [postStrip_F]; exact hp)
        (by rw [postStrip_F]; exact hq)
        hn hg (by rw [postStrip_F]; exact hc) hcore
      rw [postStrip_F] at hblock
      nlinarith [hblock]
    · push_neg at hc
      have hcR : (P.F.D : ℝ) < 270 * (P.F.q : ℝ) := by exact_mod_cast hc
      have h1 : (P.F.D : ℝ) * (P.F.D : ℝ) ^ 2 ≤
          270 * (P.F.q : ℝ) * (P.F.D : ℝ) ^ 2 :=
        mul_le_mul_of_nonneg_right hcR.le (sq_nonneg _)
      nlinarith [h1, hB, mul_pos hq0 (pow_pos hDpos 2)]
  exact hk_of_cube (P.F.D : ℝ) (n : ℝ) (5 / 12)
    hDpos hnpos (by norm_num) hcube

end Sladkey
end DirichletDivisor
