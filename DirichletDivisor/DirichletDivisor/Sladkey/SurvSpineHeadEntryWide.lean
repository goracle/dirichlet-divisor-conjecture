import DirichletDivisor.Sladkey.SurvSpineHeadCrossWide
import DirichletDivisor.Sladkey.RootBox
import DirichletDivisor.Sladkey.RootEntry

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The first-step left entry constants, derived from a wide root or parent
head. The curvature hypothesis is only needed in the parent-start case. -/
theorem left_head_entry_survival_wide
    (n C : ℕ) (hn6 : 1000000 ≤ n) (A Rr : ℕ → Node) (w : ℕ → ℕ)
    (m : ℕ) (hhead : LeftHeadWideG n C (A 0))
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (A (j + 1)) (Rr j))
    (hcurv : 25 * (A 0).F.D ^ 3 < 4 * n) :
    eps1 n (A 1) ≤ 13 / 2 ∧ -3 < gOf n (A 1) := by
  have hn : 0 < n := by omega
  obtain ⟨hI0, hp0, hh0⟩ :=
    leftHeadWideG_spine_start n C (A 0) hhead
  have hs0 := hst 0 (by omega)
  rcases hhead with hroot | ⟨P, L0, w0, hP, hPI, hpP, hqP, hDP⟩
  · obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, ht', ht3',
      hst', hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hwr, hhr,
      hsn, hN⟩ := hroot
    have hA0 : A 0 = mkRoot s wr h c1 c2 := hN
    have he0 : eps1 n (A 0) ≤ 5 := by
      rw [hA0]
      have hrootE :=
        root_eps1_le_of_rootSizeRootBox n s wr h c1 c2 Y5 hs1 hsn hY5 hC1
      linarith
    have hg0 : -2 < gOf n (A 0) := by
      rw [hA0]
      exact root_g_gt n s wr h c1 c2 Y5 X2 Y2
        hs1 hY5 hH hC2
    obtain ⟨he, hg⟩ :=
      left_spine_entry_of n C (A 0) (A 1) (Rr 0) (w 0)
        hs0 hI0 (by rw [hA0, mkRoot_p]; omega) he0 hg0 hh0
    exact ⟨by linarith, hg⟩
  · have hFA0 := (step_branch_F n C P L0 (A 0) w0 hP).2
    have hDPle : P.F.D ≤ (A 0).F.D := by
      rw [hFA0]
      exact (dl_farey_right_D_lt P.F).le
    have hDP' : 25 * P.F.D ^ 3 < 4 * n := by
      have hpow := Nat.pow_le_pow_left hDPle 3
      have hmul := Nat.mul_le_mul_left 25 hpow
      exact lt_of_le_of_lt hmul hcurv
    have hkP := hk_of_curv n P.F.D (by omega) hn hDP'
    obtain ⟨he, hg⟩ :=
      left_spine_entry n C hn P L0 (A 0) (A 1) (Rr 0)
        w0 (w 0) hP hPI hpP hkP hs0 hh0
    exact ⟨he, hg⟩

/-- The first-step right entry constants, derived from a wide root or parent
head. -/
theorem right_head_entry_survival_wide
    (n C : ℕ) (hn6 : 1000000 ≤ n) (A Ls : ℕ → Node) (w : ℕ → ℕ)
    (m : ℕ) (hhead : RightHeadWideG n C (A 0))
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (Ls j) (A (j + 1)))
    (hcurv : 25 * (A 0).F.D ^ 3 < 4 * n) :
    eps2 n (A 1) ≤ 13 / 2 ∧ -3 < gwOf n (A 1) := by
  have hn : 0 < n := by omega
  obtain ⟨hI0, hp0, hq0, hw0⟩ :=
    rightHeadWideG_spine_start n C (A 0) hhead
  have hs0 := hst 0 (by omega)
  rcases hhead with hroot | ⟨P, R0, w0, hP, hPI, hpP, hqP, hDP⟩
  · obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, ht', ht3',
      hst', hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hwr, hhr,
      hsn, hN⟩ := hroot
    have hA0 : A 0 = mkRoot s wr h c1 c2 := hN
    have he0 : eps2 n (A 0) ≤ 5 := by
      rw [hA0]
      have hrootE :=
        root_eps2_le_of_rootSizeRootBox n s wr h c1 c2 X2 Y2
          hs1 hsn hX2 hX2pos hY2 hC2
      linarith
    have hg0 : -2 < gwOf n (A 0) := by
      rw [hA0]
      exact root_gw_gt n s wr h c1 c2 Y5 X2 Y2
        hs1 hX2 hX2pos hY2 hC1 hW
    obtain ⟨he, hg⟩ :=
      right_spine_entry_of n C (A 0) (Ls 0) (A 1) (w 0)
        hs0 hI0 hq0 he0 hg0 hw0
    exact ⟨by linarith, hg⟩
  · have hFA0 := (step_branch_F n C P (A 0) R0 w0 hP).1
    have hDPle : P.F.D ≤ (A 0).F.D := by
      rw [hFA0]
      exact (dl_farey_left_D_lt P.F).le
    have hDP' : 25 * P.F.D ^ 3 < 4 * n := by
      have hpow := Nat.pow_le_pow_left hDPle 3
      have hmul := Nat.mul_le_mul_left 25 hpow
      exact lt_of_le_of_lt hmul hcurv
    have hkP := hk_of_curv n P.F.D (by omega) hn hDP'
    obtain ⟨he, hg⟩ :=
      right_spine_entry n C hn P (A 0) R0 (A 1) (Ls 0)
        w0 (w 0) hP hPI hpP hkP hs0 hw0
    exact ⟨he, hg⟩

end Sladkey
end DirichletDivisor
