import DirichletDivisor.Sladkey.RightLineageBox
import DirichletDivisor.Sladkey.LeftBox
import DirichletDivisor.Sladkey.Prop6Left

set_option linter.style.whitespace false

/-!
# Sladkey: `g_w ≤ 0` along the right lineage of **any** left child  (Theorem 11, width, left start)

`leftStart_gw_le'` needs the parent to have `κ ≤ 1/25` (`25 D ≤ √(n/D)`, i.e. `X ≥ 5`).  If instead
`25 D > √(n/D)` (`X < 5`), no node `N j`, `j ≥ 1`, of the lineage survives (`11 ≤ h`):

`right_child_K_small` at `N 1` gives `390 K₁⁴ ≤ 4 q n` with `K₁ = K₀ + 2q ≥ 2q`, hence `n ≥ 1560 q³`
(`q = D`), whereas `√(n/D) < 25 D` gives `n < 625 D³`.  The only node left is `N 0`, where
`g_w ∈ (−1, 0]` (`step_branch_gw_left`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem leftStart_gw_le_all (n C : ℕ) (hn6 : 1000000 ≤ n) (P L0 R0 : Node) (w0 : ℕ)
    (hP : step n C P = .branch w0 L0 R0) (hI : OffInv n P) (hp : 0 < P.F.p)
    (N L : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = L0)
    (hI0 : OffInv n (N 0)) (hp0 : 0 < (N 0).F.p) (hq0 : 0 < (N 0).F.q) (hw0 : 1 ≤ (N 0).w)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (L j) (N (j + 1)))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).h) :
    ∀ j, j ≤ M → gwOf n (N j) ≤ 0 := by
  by_cases hκ : 25 * (P.F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (P.F.D : ℝ))
  · exact leftStart_gw_le' n C hn6 P L0 R0 w0 hP hI hp hκ N L w M h0 hI0 hp0 hq0 hw0 hs hh
  · push Not at hκ
    intro j hj
    rcases Nat.eq_zero_or_pos j with hj0 | hj1
    · rw [hj0, h0]
      exact (step_branch_gw_left n C P L0 R0 w0 hP hp).2
    · exfalso
      have hn0 : 0 < n := by omega
      obtain ⟨v4, -, -, hL⟩ := step_branch_L n C P L0 R0 w0 hP
      have hqD : (N 0).F.q = P.F.D := by
        rw [h0, hL]
        simp only [Node.child1, Farey.leftChild_q]
        rw [postStrip_F]
      have hqn : 1000000 ≤ (N 0).F.q * n := by nlinarith [hn6, hq0]
      have hbox0 : BoxAt n (postStrip n (N 0)) := by
        rw [h0]; exact (boxAt_left_child n C P L0 R0 w0 hP).2
      obtain ⟨-, hK1⟩ := right_chain_qK n C N L w 1 (fun i hi => hs i (by omega)) 1 le_rfl
      have hh1 : 11 ≤ (N 1).h := hh 1 le_rfl (by omega)
      have key := right_child_K_small n C hn0 (N 0) (L 0) (N 1) (w 0) (hs 0 (by omega)) hp0
        hI0 hbox0 10 (by omega) le_rfl hqn
      push_cast at key
      have hK1R : ((N 0).F.K : ℝ) + 2 * ((N 0).F.q : ℝ) = ((N 1).F.K : ℝ) := by
        have : (N 0).F.K + 2 * (N 0).F.q = (N 1).F.K := by simpa using hK1
        exact_mod_cast this
      have hqR : (0 : ℝ) < ((N 0).F.q : ℝ) := by exact_mod_cast hq0
      have hK0 : (0 : ℝ) ≤ ((N 0).F.K : ℝ) := Nat.cast_nonneg _
      have hge : 2 * ((N 0).F.q : ℝ) ≤ ((N 1).F.K : ℝ) := by linarith
      have h4 : (2 * ((N 0).F.q : ℝ)) ^ 4 ≤ ((N 1).F.K : ℝ) ^ 4 :=
        pow_le_pow_left₀ (by positivity) hge 4
      have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn0
      have h1560 : 1560 * ((N 0).F.q : ℝ) ^ 3 ≤ (n : ℝ) := by
        by_contra hc
        push Not at hc
        nlinarith [mul_lt_mul_of_pos_left hc hqR, h4, key]
      -- the other side: `n < 625 D³`
      have hDR : (0 : ℝ) < (P.F.D : ℝ) := by rw [← hqD]; exact hqR
      have hσ0 : 0 ≤ Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) := Real.sqrt_nonneg _
      have hσ2 : Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) ^ 2 = (n : ℝ) / (P.F.D : ℝ) :=
        Real.sq_sqrt (by positivity)
      have hlt : (n : ℝ) / (P.F.D : ℝ) < (25 * (P.F.D : ℝ)) ^ 2 := by
        rw [← hσ2]; exact pow_lt_pow_left₀ hκ hσ0 (by norm_num)
      have hlt2 : (n : ℝ) < 625 * (P.F.D : ℝ) ^ 3 := by
        rw [div_lt_iff₀ hDR] at hlt
        nlinarith [hlt]
      have hqDR : ((N 0).F.q : ℝ) = (P.F.D : ℝ) := by exact_mod_cast hqD
      rw [hqDR] at h1560
      nlinarith [pow_pos hDR 3]

end Sladkey
end DirichletDivisor
