import DirichletDivisor.Sladkey.SurvRightWire
import DirichletDivisor.Sladkey.SurvCtxG
import DirichletDivisor.Sladkey.SpineEntry
import DirichletDivisor.Sladkey.SpineEntryRoot
import DirichletDivisor.Sladkey.RootEntry
import DirichletDivisor.Sladkey.DLSpine

set_option linter.style.whitespace false

/-!
# Sladkey: a right child in `A` is a branch (both head types)

`right_branch_of_rctxG` : from `RCtxG n C 1 M` (so `M` is a node `A (m+1)` of a right chain whose
head `A 0` is a root or a left child with known parent) and smallness of `M`, `step M` is a branch.
It supplies the entry facts of `right_branch_of_chain`:

* root head       : `right_spine_entry_of` (`root_eps2_le`, `root_gw_gt`) and the root spine
  `hK`/`hA` (`dl_right_root_spine_hKA_of_endpoint_all`), shifted by one index;
* left-child head : `right_spine_entry` and `dl_right_spine_hKA_of_two_generation_entry`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem right_branch_of_rctxG (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n) (M : Node)
    (hctx : RCtxG n C 1 M) (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc0 : 0 ≤ c)
    (hc : c ≤ 1 / 10000) (hmEnd : (M.F.m : ℝ) ≤ c * t) (hDEnd : (M.F.D : ℝ) ≤ 9 * c * t) :
    ∃ (w' : ℕ) (L R : Node), step n C M = .branch w' L R := by
  obtain ⟨A, Ls, w, j0, hj0, hAM, hhead, hst, hh⟩ := hctx
  obtain ⟨m, rfl⟩ : ∃ m, j0 = m + 1 := ⟨j0 - 1, by omega⟩
  subst hAM
  have hn : 0 < n := by omega
  have hhead' := rightHeadG_to n C _ hhead
  obtain ⟨hI0, hp0, hq0, hw0⟩ := rightHead_spine_start n C (A 0) hhead'
  have Sf : IsRightSpine n A (m + 1) := isRightSpine_of_chain n C (m + 1) A Ls w hI0 hp0 hq0 hw0 hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (Ls 0) (A 1) (w 0) hs0).2
  have hI1 : OffInv n (A 1) :=
    (step_branch_inv n C (A 0) (Ls 0) (A 1) (w 0) hs0 hI0 hp0).2
  have hpall : ∀ j, j ≤ m + 1 → 0 < (A j).F.p := by
    intro j hj
    rcases j with _ | k
    · exact hp0
    · have hF := (step_branch_F n C (A k) (Ls k) (A (k + 1)) (w k) (hst k (by omega))).2
      rw [hF, Farey.rightChild_p]
      exact lt_of_lt_of_le (Sf.hq k (by omega)) (A k).F.q_lt_D.le
  have hp1 : 0 < (A 1).F.p := hpall 1 (by omega)
  have hq1 : 0 < (A 1).F.q := Sf.hq 1 (by omega)
  have hw1 : 1 ≤ (A 1).w := by
    have := step_branch_pos n C (A 0) (Ls 0) (A 1) (w 0) hs0
    omega
  have S : IsRightSpine n (fun j => A (j + 1)) m :=
    isRightSpine_of_chain n C m (fun j => A (j + 1)) (fun j => Ls (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hq1 hw1 (fun j hj => hst (j + 1) (by omega))
  have hcurv := dl_right_spine_curvature_of_endpoint n A Sf t c ht ht3 hc0 hc hmEnd hDEnd
  have hqpEnd : (A (m + 1)).F.q ≤ (A (m + 1)).F.p := by
    have hF := (step_branch_F n C (A m) (Ls m) (A (m + 1)) (w m) (hst m (by omega))).2
    rw [hF, Farey.rightChild_p, Farey.rightChild_q]
    exact (A m).F.q_lt_D.le
  obtain ⟨e0, g0, hK, hA⟩ : eps2 n (A 1) ≤ 13 / 2 ∧ -3 < gwOf n (A 1) ∧
      (∀ j : ℕ, j ≤ m →
        ((A (j + 1)).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n))) ∧
      (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
        92 / 100 * (Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)) /
          ((A (j + 1)).F.q : ℝ))) := by
    rcases hhead with hR | ⟨P, R0, w0, hP, hPI, hpP, hqP, hDP⟩
    · obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, ht6, ht3', hst', hX2, hX2pos, hY2, hY5,
        hC1, hC2, hW, hH', hwr, hhr, hsn, hN⟩ := hR
      have htt : t' = t :=
        (pow_left_inj₀ (by linarith) ht.le (by norm_num)).1 (ht3'.symm.trans ht3)
      have hst'' : (s : ℝ) + 1 ≤ t / 10000 := by rw [← htt]; exact hst'
      have hA0 : A 0 = mkRoot s wr h c1 c2 := hN
      have hF0r : (A 0).F = rootS s := by rw [hA0]; rfl
      have hroot := dl_right_root_spine_hKA_of_endpoint_all n hn s hs1 A Sf hF0r t c ht ht3 hst''
        hc0 hc hqpEnd hmEnd hDEnd
      have he0 : eps2 n (A 0) ≤ 5 := by
        rw [hA0]
        have := root_eps2_le n s wr h c1 c2 X2 Y2 t' hs1 (by linarith) ht3' (by linarith) hX2
          hX2pos hY2 hC2
        linarith
      have hg0 : -2 < gwOf n (A 0) := by
        rw [hA0]
        exact root_gw_gt n s wr h c1 c2 Y5 X2 Y2 hs1 hX2 hX2pos hY2 hC1 hW
      obtain ⟨he, hg⟩ := right_spine_entry_of n C (A 0) (Ls 0) (A 1) (w 0) hs0 hI0 hq0 he0 hg0 hw0
      refine ⟨he, hg, fun j hj => hroot.1 (j + 1) (by omega), fun j hj => ?_⟩
      have := hroot.2 (j + 1) (by omega)
      push_cast at this
      linarith
    · have hFA0 := (step_branch_F n C P (A 0) R0 w0 hP).1
      have hDPle : P.F.D ≤ (A 0).F.D := by
        rw [hFA0]
        exact (dl_farey_left_D_lt P.F).le
      have hDA0 : ((A 0).F.D : ℝ) ≤ 9 * c * t := (hcurv 0 (by omega)).2.1
      have hkP : (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) :=
        farey_small_D_curvature n t c P.F ht ht3 hc0 hc hpP
          (le_trans (by exact_mod_cast hDPle) hDA0)
      obtain ⟨he, hg⟩ := right_spine_entry n C hn P (A 0) R0 (A 1) (Ls 0) w0 (w 0) hP hPI hpP hkP
        hs0 hw0
      have hKA := dl_right_spine_hKA_of_two_generation_entry n hn C P (Ls 0) (A 0) R0 w0 (w 0)
        (fun j => A (j + 1)) S hP hs0 hDP hpP t c ht ht3 hc0 hc hqpEnd hmEnd hDEnd
      exact ⟨he, hg, hKA.1, hKA.2⟩
  exact right_branch_of_chain n C hC hn6 A Ls w m hhead' hst hh e0 g0 hK hA t c ht ht3 hc0 hc
    hmEnd hDEnd

end Sladkey
end DirichletDivisor
