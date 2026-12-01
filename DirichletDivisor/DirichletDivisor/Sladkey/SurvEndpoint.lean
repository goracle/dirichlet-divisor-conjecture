import DirichletDivisor.Sladkey.SurvCross
import DirichletDivisor.Sladkey.Prop6Left
import DirichletDivisor.Sladkey.Prop6RightH
import DirichletDivisor.Sladkey.LeftChainG
import DirichletDivisor.Sladkey.TreeSpan3Root
import DirichletDivisor.Sladkey.RightSpine
import DirichletDivisor.Sladkey.LeftSpine

set_option linter.style.whitespace false

/-!
# Sladkey: the endpoint of a spine is a fallback leaf (step 2 of the `hex` plan, wiring)

* `step_eq_core` : a node whose post-strip is non-terminal (`C < w`, `C < h`) steps as `stepCore`;
* `left_child_fallback`  : the left child `L` of a branch `P`, with `1000 p ≤ D`, `400 ≤ D`,
  `n ≤ (25/4) D³` and non-terminal post-strip, is a fallback leaf of work `1 + min w h`;
* `right_child_fallback` : the same for the right child `R` (needs `OffInv R`).

The `gw ≤ 0` (left) and `g < ε₁ − 1` (right) inputs of `left_fallback_of_big` /
`right_fallback_of_big` are derived here from the branch `P` (`step_branch_gw_left`,
`g_right_child_lt_eps1`) and transferred through the strips.
-/

namespace DirichletDivisor
namespace Sladkey

theorem step_eq_core (n C : ℕ) (N : Node) (hwC : C < (postStrip n N).w)
    (hhC : C < (postStrip n N).h) : step n C N = stepCore n C (postStrip n N) := by
  have hw := postStrip_w_le n N
  have hh := postStrip_h_le n N
  have hh1 : (postStrip n N).h = (strip1 n N).h := by
    unfold postStrip strip2
    split_ifs <;> rfl
  have c1 : ¬ (N.w = 0 ∨ N.h = 0) := by omega
  have c2 : ¬ (strip1 n N).h = 0 := by omega
  have c3 : ¬ ((postStrip n N).w = 0 ∨ (postStrip n N).h = 0) := by omega
  unfold step
  rw [if_neg c1, if_neg c2, if_neg c3]

theorem left_child_fallback (n C : ℕ) (P L R : Node) (w : ℕ)
    (hP : step n C P = .branch w L R) (hp : 0 < P.F.p) (hn : 0 < n)
    (h1000 : 1000 * L.F.p ≤ L.F.D) (h400 : 400 ≤ L.F.D)
    (hbig : (n : ℝ) ≤ 25 / 4 * (L.F.D : ℝ) ^ 3)
    (hwC : C < (postStrip n L).w) (hhC : C < (postStrip n L).h) :
    ∃ r : FallbackReason,
      step n C L = .leaf (.fallback r) (1 + min (postStrip n L).w (postStrip n L).h) := by
  obtain ⟨v4, -, -, hL⟩ := step_branch_L n C P L R w hP
  have hLp : L.F.p = P.F.p := by
    rw [hL]
    simp only [Node.child1, Farey.leftChild_p]
    rw [postStrip_F]
  have hLq : L.F.q = P.F.D := by
    rw [hL]
    simp only [Node.child1, Farey.leftChild_q]
    rw [postStrip_F]
  have hLp0 : 0 < L.F.p := by rw [hLp]; exact hp
  have hLq0 : 0 < L.F.q := by
    rw [hLq]; exact lt_of_lt_of_le hp P.F.p_lt_D.le
  have hw1 : 1 ≤ L.w := by
    have := postStrip_w_le n L
    omega
  have hgw : gwOf n (postStrip n L) ≤ 0 := by
    rw [gwOf_postStrip n L hw1]
    exact (step_branch_gw_left n C P L R w hP hp).2
  obtain ⟨r, w', hr⟩ := left_fallback_of_big n C (postStrip n L) (by rw [postStrip_F]; exact hLp0)
    (by rw [postStrip_F]; exact hLq0) hn hgw (by rw [postStrip_F]; exact h1000)
    (by rw [postStrip_F]; exact h400) (by rw [postStrip_F]; exact hbig) hwC hhC
  have hw' := (stepCore_fallback n C _ r w' hr).1
  refine ⟨r, ?_⟩
  rw [step_eq_core n C L hwC hhC, hr, hw']

theorem right_child_fallback (n C : ℕ) (P L R : Node) (w : ℕ)
    (hP : step n C P = .branch w L R) (hp : 0 < P.F.p) (hq : 0 < P.F.q) (hn : 0 < n)
    (hI : OffInv n R)
    (h1000 : 1000 * R.F.q ≤ R.F.D) (h400 : 400 ≤ R.F.D)
    (hbig : (n : ℝ) ≤ 25 / 4 * (R.F.D : ℝ) ^ 3)
    (hwC : C < (postStrip n R).w) (hhC : C < (postStrip n R).h) :
    ∃ r : FallbackReason,
      step n C R = .leaf (.fallback r) (1 + min (postStrip n R).w (postStrip n R).h) := by
  obtain ⟨v5, -, hu, hR⟩ := step_branch_R n C P L R w hP
  have hpP : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
  have hg0 := g_right_child_lt_eps1 n (postStrip n P) hpP (u4of n (postStrip n P)) v5 hu
  rw [← hR] at hg0
  have hRp : R.F.p = P.F.D := by
    rw [hR]
    show (postStrip n P).F.D = P.F.D
    rw [postStrip_F]
  have hRq : R.F.q = P.F.q := by
    rw [hR]
    simp only [Node.child2, Farey.rightChild_q]
    rw [postStrip_F]
  have hRp0 : 0 < R.F.p := by
    rw [hRp]; exact lt_of_lt_of_le hp P.F.p_lt_D.le
  have hRq0 : 0 < R.F.q := by rw [hRq]; exact hq
  have hh1 : 1 ≤ R.h := by
    have := postStrip_h_le n R
    omega
  have hnn : (0 : ℝ) ≤ (if FireCol n R then (1 : ℝ) else 0) := by
    split_ifs <;> norm_num
  have hg : gOf n (postStrip n R) < eps1 n (postStrip n R) - 1 := by
    rw [gOf_postStrip n R hh1, eps1_post_exact]
    linarith
  obtain ⟨r, w', hr⟩ := right_fallback_of_big n C (postStrip n R) (postStrip_inv n R hI)
    (by rw [postStrip_F]; exact hRp0) (by rw [postStrip_F]; exact hRq0) hn hg
    (by rw [postStrip_F]; exact h1000) (by rw [postStrip_F]; exact h400)
    (by rw [postStrip_F]; exact hbig) hwC hhC
  have hw' := (stepCore_fallback n C _ r w' hr).1
  refine ⟨r, ?_⟩
  rw [step_eq_core n C R hwC hhC, hr, hw']

end Sladkey
end DirichletDivisor
