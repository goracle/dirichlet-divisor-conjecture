import DirichletDivisor.Sladkey.LeftChainGRoot
import DirichletDivisor.Sladkey.RightBox

set_option linter.style.whitespace false

/-!
# Sladkey: `g ≤ 0` along the left lineage of **any** right child, and `g ≤ 0 ⇒ BoxAt'`
(height mirror of `RightLineageBox` / `LeftStartAll`)

Unlike the right-lineage theorems, `left_child_K_small` (hence `rightStart_lineage_g_le`,
`rootStart_lineage_g_le`) needs **no box hypothesis**, so no induction on the run length is needed.

* `boxAt'_of_g`            : `g ≤ 0` ⇒ `p (h + c₂)² ≤ n K²`;
* `boxAt'_post_of_g`       : the same at the post-strip node (`1 ≤ h`);
* `rightStart_g_le_all`    : `g ≤ 0` at every left child `N j`, `1 ≤ j ≤ M`, of the left lineage
  starting at a right child `N 0` of **any** branch.  If the parent has `κ > 1/25`
  (`25 D > √(n/D)`), no `N j` with `j ≥ 1` survives (`11 ≤ w`): `left_chain_count` at `j = 1`
  gives `1560 D³ ≤ n`, while `√(n/D) < 25 D` gives `n < 625 D³`.  (`g` at `N 0` itself is not
  needed: the height box is free at a right child, `boxAt'_right_child`.)
-/

namespace DirichletDivisor
namespace Sladkey

theorem boxAt'_of_g (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hg : gOf n N ≤ 0) : BoxAt' n N := by
  unfold BoxAt'
  have hpR : (0 : ℝ) < N.F.p := by exact_mod_cast hp
  have hnn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  obtain ⟨a, hadef⟩ : ∃ a : ℝ, a = Real.sqrt ((n : ℝ) / (N.F.p : ℝ)) := ⟨_, rfl⟩
  have ha0 : 0 ≤ a := by rw [hadef]; exact Real.sqrt_nonneg _
  have ha2 : a ^ 2 = (n : ℝ) / (N.F.p : ℝ) := by
    rw [hadef]; exact Real.sq_sqrt (by positivity)
  have h1 : (N.h : ℝ) + N.c2 ≤ (N.F.K : ℝ) * a := by
    unfold gOf at hg; rw [← hadef] at hg; linarith
  have h2 : ((N.h : ℝ) + N.c2) ^ 2 ≤ ((N.F.K : ℝ) * a) ^ 2 :=
    pow_le_pow_left₀ (by positivity) h1 2
  have h3 : (N.F.p : ℝ) * ((N.h : ℝ) + N.c2) ^ 2 ≤ (n : ℝ) * (N.F.K : ℝ) ^ 2 := by
    calc (N.F.p : ℝ) * ((N.h : ℝ) + N.c2) ^ 2
        ≤ (N.F.p : ℝ) * (((N.F.K : ℝ) * a) ^ 2) := mul_le_mul_of_nonneg_left h2 hpR.le
      _ = (n : ℝ) * (N.F.K : ℝ) ^ 2 := by
        rw [mul_pow, ha2]; field_simp
  exact_mod_cast h3

theorem boxAt'_post_of_g (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hh : 1 ≤ N.h)
    (hg : gOf n N ≤ 0) : BoxAt' n (postStrip n N) := by
  refine boxAt'_of_g n _ ?_ ?_
  · rw [postStrip_F]; exact hp
  · rw [gOf_postStrip n _ hh]; exact hg

theorem rightStart_g_le_all (n C : ℕ) (hn6 : 1000000 ≤ n) (P L0 R0 : Node) (w0 : ℕ)
    (hP : step n C P = .branch w0 L0 R0) (hI : OffInv n P) (hp : 0 < P.F.p)
    (N R : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = R0)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (N (j + 1)) (R j))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).w) :
    ∀ j, 1 ≤ j → j ≤ M → gOf n (N j) ≤ 0 := by
  intro j hj1 hjM
  by_cases hκ : 25 * (P.F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (P.F.D : ℝ))
  · exact rightStart_lineage_g_le n C hn6 P L0 R0 w0 hP hI hp hκ N R w M h0 hs hh j hjM
  · push Not at hκ
    exfalso
    have hn0 : 0 < n := by omega
    obtain ⟨v5, hv5, hu4, hR, -⟩ := step_branch_R_le n C P L0 R0 w0 hP
    have hN0 : N 0 = (postStrip n P).child2 (u4of n (postStrip n P) + 1 + v5) v5 := h0.trans hR
    have hpN : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
    have hD : 0 < (postStrip n P).F.D := lt_of_lt_of_le hpN (postStrip n P).F.p_lt_D.le
    have hpD : (N 0).F.p = P.F.D := by
      rw [hN0]; simp only [Node.child2, Farey.rightChild_p]; rw [postStrip_F]
    have hDP : 0 < P.F.D := by rw [postStrip_F] at hD; exact hD
    have hp0 : 0 < (N 0).F.p := by rw [hpD]; exact hDP
    have hI0 : OffInv n (N 0) := by
      rw [h0]; exact (step_branch_inv n C P L0 R0 w0 hP hI hp).2
    have hqn : 1000000 ≤ (N 0).F.p * n := by nlinarith [hn6, hp0]
    have hpall : ∀ j, j < M → 0 < (N j).F.p := by
      intro j hj
      rw [(left_chain_qK n C N R w M hs j hj.le).1]; exact hp0
    have cnt := left_chain_count n C hn0 N R w M hs hpall hI0 hh hqn 1 le_rfl (by omega)
    have hpDR : ((N 0).F.p : ℝ) = (P.F.D : ℝ) := by exact_mod_cast hpD
    have cnt' : 1560 * (P.F.D : ℝ) ^ 3 ≤ (n : ℝ) := by
      rw [← hpDR]; norm_num at cnt; linarith
    -- the other side: `n < 625 D³`
    have hDR : (0 : ℝ) < (P.F.D : ℝ) := by exact_mod_cast hDP
    have hσ0 : 0 ≤ Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) := Real.sqrt_nonneg _
    have hσ2 : Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) ^ 2 = (n : ℝ) / (P.F.D : ℝ) :=
      Real.sq_sqrt (by positivity)
    have hlt : (n : ℝ) / (P.F.D : ℝ) < (25 * (P.F.D : ℝ)) ^ 2 := by
      rw [← hσ2]; exact pow_lt_pow_left₀ hκ hσ0 (by norm_num)
    have hlt2 : (n : ℝ) < 625 * (P.F.D : ℝ) ^ 3 := by
      rw [div_lt_iff₀ hDR] at hlt
      have e : (25 * (P.F.D : ℝ)) ^ 2 * (P.F.D : ℝ) = 625 * (P.F.D : ℝ) ^ 3 := by ring
      linarith [hlt, e]
    linarith [pow_pos hDR 3, cnt', hlt2]

end Sladkey
end DirichletDivisor
