import DirichletDivisor.Sladkey.SurvRightWireSurvivalWide
import DirichletDivisor.Sladkey.SurvCtxWideG
import DirichletDivisor.Sladkey.DLSpineRootSurvivalWide
import DirichletDivisor.Sladkey.RootBox
import DirichletDivisor.Sladkey.RootEntry

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

private abbrev RightEntryBoundsSurvivalWide
    (n : ℕ) (A : ℕ → Node) (m : ℕ) : Prop :=
  eps2 n (A 1) ≤ 13 / 2 ∧
  -3 < gwOf n (A 1) ∧
  (∀ j : ℕ, j ≤ m →
    ((A (j + 1)).F.K : ℝ) ≤
      23 / 100 * Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n))) ∧
  (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
    (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)) /
        ((A (j + 1)).F.q : ℝ)))

/-- Root-start entry bounds, isolated from the parent-entry branch so the
root HKA proof is elaborated independently of the rest of the chain. -/
private theorem right_root_entry_bounds_survival_wide
    (n C : ℕ) (hn : 0 < n)
    (A Ls : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hR : RootDataWide n (A 0))
    (Sf : IsRightSpine n A (m + 1))
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (Ls j) (A (j + 1)))
    (t c : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hc0 : 0 ≤ c)
    (hc : c ≤ 1 / 3700)
    (hqpEnd : (A (m + 1)).F.q ≤ (A (m + 1)).F.p)
    (hmEnd : ((A (m + 1)).F.m : ℝ) ≤ c * t)
    (hDEnd : ((A (m + 1)).F.D : ℝ) ≤ 9 * c * t) :
    RightEntryBoundsSurvivalWide n A m := by
  have hStart := rootDataWide_spine_start n (A 0) hR
  obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, _t', hs1, _htLarge,
      _ht3', _hst', hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH,
      _hwr, _hhr, hsn, hN⟩ := hR
  have hA0 : A 0 = mkRoot s wr h c1 c2 := hN
  have hF0r : (A 0).F = rootS s := by rw [hA0]; rfl
  obtain ⟨hI0, _hp0, hq0, hw0, _hh0⟩ := hStart
  have hc3500 : c ≤ 1 / 3500 := le_trans hc (by norm_num)
  have hroot := dl_right_root_spine_hKA_survival_wide
    n hn s hs1 A Sf hF0r t c ht ht4000 ht3 hc0 hc3500
    hqpEnd hmEnd hDEnd
  have he0 : eps2 n (A 0) ≤ 5 := by
    rw [hA0]
    have hrootE := root_eps2_le_of_rootSizeRootBox
      n s wr h c1 c2 X2 Y2 hs1 hsn hX2 hX2pos hY2 hC2
    linarith
  have hg0 : -2 < gwOf n (A 0) := by
    rw [hA0]
    exact root_gw_gt n s wr h c1 c2 Y5 X2 Y2
      hs1 hX2 hX2pos hY2 hC1 hW
  have hs0 := hst 0 (by omega)
  obtain ⟨he, hg⟩ :=
    right_spine_entry_of n C (A 0) (Ls 0) (A 1) (w 0)
      hs0 hI0 hq0 he0 hg0 hw0
  have hK : ∀ j : ℕ, j ≤ m →
      ((A (j + 1)).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)) := by
    intro j hj
    exact hroot.1 (j + 1) (by omega)
  have hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)) /
          ((A (j + 1)).F.q : ℝ)) := by
    intro j hj
    have hbound := hroot.2 (j + 1) (by omega)
    push_cast at hbound
    linarith
  exact ⟨he, hg, hK, hA⟩

/-- Two-generation parent entry bounds. This isolates Farey-D monotonicity,
the cube-to-curvature conversion, and HKA propagation. -/
private theorem right_parent_entry_bounds_survival_wide
    (n C : ℕ) (hn : 0 < n)
    (A Ls : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (P R0 : Node) (w0 : ℕ)
    (hP : step n C P = .branch w0 (A 0) R0)
    (hPI : OffInv n P) (hpP : 0 < P.F.p) (hqP : 0 < P.F.q)
    (hDP : 6 ≤ P.F.D)
    (hw0 : 1 ≤ (A 0).w)
    (Sf : IsRightSpine n A (m + 1))
    (S : IsRightSpine n (fun j => A (j + 1)) m)
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (Ls j) (A (j + 1)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc : c ≤ 1 / 3700)
    (hqpEnd : (A (m + 1)).F.q ≤ (A (m + 1)).F.p)
    (hmEnd : ((A (m + 1)).F.m : ℝ) ≤ c * t)
    (hDEnd : ((A (m + 1)).F.D : ℝ) ≤ 9 * c * t) :
    RightEntryBoundsSurvivalWide n A m := by
  have hc3500 : c ≤ 1 / 3500 := le_trans hc (by norm_num)
  have hcurv := dl_right_spine_curvature_of_endpoint_survival_wide
    n A Sf t c ht ht3 hc0 hc3500 hmEnd hDEnd
  have hFA0 := (step_branch_F n C P (A 0) R0 w0 hP).1
  have hDPle : P.F.D ≤ (A 0).F.D := by
    rw [hFA0]
    exact (dl_farey_left_D_lt P.F).le
  have hDA0 : ((A 0).F.D : ℝ) ≤ 9 * c * t :=
    (hcurv 0 (by omega)).2.1
  have hDPleR : (P.F.D : ℝ) ≤ ((A 0).F.D : ℝ) := by
    exact_mod_cast hDPle
  have hDParent : (P.F.D : ℝ) ≤ 9 * c * t :=
    hDPleR.trans hDA0
  have hDPcube := dl_small_D_cube_strict_survival_wide
    n t c P.F.D ht ht3 hc0 hc3500 hDParent
  have hDPnat : 0 < P.F.D := lt_trans hpP P.F.p_lt_D
  have hDPpos : (0 : ℝ) < P.F.D := by exact_mod_cast hDPnat
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hkP : (P.F.D : ℝ) ≤
      (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) :=
    hk_of_cube (P.F.D : ℝ) (n : ℝ) (2 / 5)
      hDPpos hnR (by norm_num) (by nlinarith [hDPcube])
  have hs0 := hst 0 (by omega)
  obtain ⟨he, hg⟩ :=
    right_spine_entry n C hn P (A 0) R0 (A 1) (Ls 0)
      w0 (w 0) hP hPI hpP hkP hs0 hw0
  have hKA := dl_right_spine_hKA_of_two_generation_entry_survival_wide
    n hn C P (Ls 0) (A 0) R0 w0 (w 0)
    (fun j => A (j + 1)) S hP hs0 hDP hpP t c ht ht3 hc0 hc3500
    hqpEnd hmEnd hDEnd
  exact ⟨he, hg, hKA.1, hKA.2⟩

/-- Right entry from a wide-G path context, with the full t/4000 survival
chain and its root-start / two-generation parent alternatives. -/
theorem right_branch_of_rctxWideG_survival_wide
    (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n) (M : Node)
    (hctx : RCtxWideG n C 1 M)
    (t c : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hc0 : 0 ≤ c)
    (hc : c ≤ 1 / 3700)
    (hmEnd : (M.F.m : ℝ) ≤ c * t)
    (hDEnd : (M.F.D : ℝ) ≤ 9 * c * t) :
    ∃ (w' : ℕ) (L R : Node), step n C M = .branch w' L R := by
  obtain ⟨A, Ls, w, j0, hj0, hAM, hhead, hst, hh⟩ := hctx
  obtain ⟨m, rfl⟩ : ∃ m, j0 = m + 1 := ⟨j0 - 1, by omega⟩
  subst hAM
  have hn : 0 < n := by omega
  obtain ⟨hI0, hp0, hq0, hw0⟩ :=
    rightHeadWideG_spine_start n C (A 0) hhead
  have Sf : IsRightSpine n A (m + 1) :=
    isRightSpine_of_chain n C (m + 1) A Ls w hI0 hp0 hq0 hw0 hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (Ls 0) (A 1) (w 0) hs0).2
  have hI1 : OffInv n (A 1) :=
    (step_branch_inv n C (A 0) (Ls 0) (A 1) (w 0) hs0 hI0 hp0).2
  have hpall : ∀ j, j ≤ m + 1 → 0 < (A j).F.p := by
    intro j hj
    rcases j with _ | k
    · exact hp0
    · have hF := (step_branch_F n C (A k) (Ls k)
        (A (k + 1)) (w k) (hst k (by omega))).2
      rw [hF, Farey.rightChild_p]
      exact lt_of_lt_of_le (Sf.hq k (by omega)) (A k).F.q_lt_D.le
  have hp1 : 0 < (A 1).F.p := hpall 1 (by omega)
  have hq1 : 0 < (A 1).F.q := Sf.hq 1 (by omega)
  have hw1 : 1 ≤ (A 1).w := by
    have := step_branch_pos n C (A 0) (Ls 0) (A 1) (w 0) hs0
    omega
  have S : IsRightSpine n (fun j => A (j + 1)) m :=
    isRightSpine_of_chain n C m (fun j => A (j + 1))
      (fun j => Ls (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hq1 hw1 (fun j hj => hst (j + 1) (by omega))
  have hqpEnd : (A (m + 1)).F.q ≤ (A (m + 1)).F.p := by
    have hF := (step_branch_F n C (A m) (Ls m) (A (m + 1))
      (w m) (hst m (by omega))).2
    rw [hF, Farey.rightChild_p, Farey.rightChild_q]
    exact (A m).F.q_lt_D.le
  have hBounds : RightEntryBoundsSurvivalWide n A m := by
    rcases hhead with hR | ⟨P, R0, w0, hP, hPI, hpP, hqP, hDP⟩
    · exact right_root_entry_bounds_survival_wide
        n C hn A Ls w m hR Sf hst t c ht ht4000 ht3 hc0 hc
        hqpEnd hmEnd hDEnd
    · exact right_parent_entry_bounds_survival_wide
        n C hn A Ls w m P R0 w0 hP hPI hpP hqP hDP hw0
        Sf S hst t c ht ht3 hc0 hc hqpEnd hmEnd hDEnd
  obtain ⟨e0, g0, hK, hA⟩ := hBounds
  exact right_branch_of_chain_survival_wide n C hC hn6
    A Ls w m hhead hst hh e0 g0 hK hA t c ht ht3 hc0 hc
    hmEnd hDEnd

end Sladkey
end DirichletDivisor
