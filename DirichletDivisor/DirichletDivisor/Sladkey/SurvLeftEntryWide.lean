import DirichletDivisor.Sladkey.SurvLeftWireWide
import DirichletDivisor.Sladkey.SurvCtxWideG
import DirichletDivisor.Sladkey.DLSpineWide
import DirichletDivisor.Sladkey.RootBox
import DirichletDivisor.Sladkey.RootEntry

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

theorem left_branch_of_lctxWideG (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n) (M : Node)
    (hctx : LCtxWideG n C 1 M) (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc0 : 0 ≤ c)
    (hc : c ≤ 1 / 10000) (hmEnd : (M.F.m : ℝ) ≤ c * t) (hDEnd : (M.F.D : ℝ) ≤ 9 * c * t) :
    ∃ (w' : ℕ) (L R : Node), step n C M = .branch w' L R := by
  obtain ⟨A, Rr, w, j0, hj0, hAM, hhead, hst, hh⟩ := hctx
  obtain ⟨m, rfl⟩ : ∃ m, j0 = m + 1 := ⟨j0 - 1, by omega⟩
  subst hAM
  have hn : 0 < n := by omega
  obtain ⟨hI0, hp0, hh0⟩ := leftHeadWideG_spine_start n C (A 0) hhead
  have Sf : IsLeftSpine n A (m + 1) := isLeftSpine_of_chain n C (m + 1) A Rr w hI0 hp0 hh0 hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (A 1) (Rr 0) (w 0) hs0).1
  have hI1 : OffInv n (A 1) := (step_branch_inv n C (A 0) (A 1) (Rr 0) (w 0) hs0 hI0 hp0).1
  have hp1 : 0 < (A 1).F.p := by rw [hF0, Farey.leftChild_p]; exact hp0
  have hh1 : 1 ≤ (A 1).h := by
    have := step_branch_pos n C (A 0) (A 1) (Rr 0) (w 0) hs0
    omega
  have S : IsLeftSpine n (fun j => A (j + 1)) m :=
    isLeftSpine_of_chain n C m (fun j => A (j + 1)) (fun j => Rr (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hh1 (fun j hj => hst (j + 1) (by omega))
  have hcurv := dl_left_spine_curvature_of_endpoint n A Sf t c ht ht3 hc0 hc hmEnd hDEnd
  have hpqEnd : (A (m + 1)).F.p ≤ (A (m + 1)).F.q := by
    have hF := (step_branch_F n C (A m) (A (m + 1)) (Rr m) (w m) (hst m (by omega))).1
    rw [hF, Farey.leftChild_p, Farey.leftChild_q]
    exact (A m).F.p_lt_D.le
  obtain ⟨e0, g0, hK, hA⟩ : eps1 n (A 1) ≤ 13 / 2 ∧ -3 < gOf n (A 1) ∧
      (∀ j : ℕ, j ≤ m →
        ((A (j + 1)).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n))) ∧
      (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
        (4 / 5 : ℝ) * (Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) /
          ((A (j + 1)).F.p : ℝ))) := by
    rcases hhead with hR | ⟨P, L0, w0, hP, hPI, hpP, hqP, hDP⟩
    · obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, htLarge, ht3', hst', hX2, hX2pos, hY2, hY5,
        hC1, hC2, hW, hH, hw0, hh0', hsn, hN⟩ := hR
      have htt : t' = t :=
        (pow_left_inj₀ (by linarith) ht.le (by norm_num)).1 (ht3'.symm.trans ht3)
      have ht20000 : 20000 ≤ t := by rw [← htt]; exact htLarge
      have hA0 : A 0 = mkRoot s wr h c1 c2 := hN
      have hF0r : (A 0).F = rootS s := by rw [hA0]; rfl
      have hroot := dl_left_root_spine_hKA_of_endpoint_all_wide_four_fifths n hn s hs1 A Sf hF0r
        t c ht ht3 ht20000 hc0 hc hpqEnd hmEnd hDEnd
      have he0 : eps1 n (A 0) ≤ 5 := by
        rw [hA0]
        have := root_eps1_le_of_rootSizeRootBox n s wr h c1 c2 Y5 hs1 hsn hY5 hC1
        linarith
      have hg0 : -2 < gOf n (A 0) := by
        rw [hA0]
        exact root_g_gt n s wr h c1 c2 Y5 X2 Y2 hs1 hY5 hH hC2
      obtain ⟨he, hg⟩ := left_spine_entry_of n C (A 0) (A 1) (Rr 0) (w 0) hs0 hI0 hp0 he0 hg0 hh0
      refine ⟨he, hg, fun j hj => hroot.1 (j + 1) (by omega), fun j hj => ?_⟩
      have := hroot.2 (j + 1) (by omega)
      push_cast at this
      linarith
    · have hFA0 := (step_branch_F n C P L0 (A 0) w0 hP).2
      have hDPle : P.F.D ≤ (A 0).F.D := by
        rw [hFA0]
        exact (dl_farey_right_D_lt P.F).le
      have hDA0 : ((A 0).F.D : ℝ) ≤ 9 * c * t := (hcurv 0 (by omega)).2.1
      have hkP : (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) :=
        farey_small_D_curvature n t c P.F ht ht3 hc0 hc hpP
          (le_trans (by exact_mod_cast hDPle) hDA0)
      obtain ⟨he, hg⟩ := left_spine_entry n C hn P L0 (A 0) (A 1) (Rr 0) w0 (w 0) hP hPI hpP hkP
        hs0 hh0
      have hKA := dl_left_spine_hKA_of_two_generation_entry_four_fifths
        n hn C P L0 (A 0) (Rr 0) w0 (w 0) (fun j => A (j + 1))
        S hP hs0 hDP hqP t c ht ht3 hc0 hc hpqEnd hmEnd hDEnd
      exact ⟨he, hg, hKA.1, hKA.2⟩
  have hA92 : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) /
          ((A (j + 1)).F.p : ℝ)) := by
    intro j hj
    have h := hA j hj
    have hpPos : 0 < ((A (j + 1)).F.p : ℝ) := by
      exact_mod_cast Sf.hp (j + 1) (by omega)
    have hratio : 0 ≤
        Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) /
          ((A (j + 1)).F.p : ℝ) :=
      div_nonneg (Real.sqrt_nonneg _) (le_of_lt hpPos)
    nlinarith
  exact left_branch_of_chain_wide n C hC hn6 A Rr w m hhead hst hh e0 g0 hK hA92 t c ht ht3 hc0 hc
    hmEnd hDEnd


end Sladkey
end DirichletDivisor
