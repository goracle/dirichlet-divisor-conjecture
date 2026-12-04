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

/-- Root-start entry bounds, isolated from the parent-entry branch so that
the root HKA proof is elaborated independently of the rest of the chain. -/
private theorem right_root_entry_bounds_survival_wide
    (n C : ℕ) (hn : 0 < n)
    (A Ls : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hR : RootDataWide n (A 0))
    (Sf : IsRightSpine n A (m + 1))
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (Ls j) (A (j + 1)))
    (t c : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hc0 : 0 ≤ c)
    (hc : c ≤ 1 / 4000)
    (hqpEnd : (A (m + 1)).F.q ≤ (A (m + 1)).F.p)
    (hmEnd : ((A (m + 1)).F.m : ℝ) ≤ c * t)
    (hDEnd : ((A (m + 1)).F.D : ℝ) ≤ 9 * c * t) :
    RightEntryBoundsSurvivalWide n A m := by
  obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, _t', hs1, _htLarge,
      _ht3', _hst', hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH,
      hwr, hhr, hsn, hN⟩ := hR
  have hA0 : A 0 = mkRoot s wr h c1 c2 := hN
  have hF0r : (A 0).F = rootS s := by rw [hA0]; rfl
  obtain ⟨hI0, _hp0, hq0, hw0, _hh0⟩ :=
    rootDataWide_spine_start n (A 0) hR
  have hroot := dl_right_root_spine_hKA_survival_wide
    n hn s hs1 A Sf hF0r t c ht ht4000 ht3 hc0 hc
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

/-- Two-generation parent entry bounds.  This isolates the Farey-D
monotonicity, cube-to-curvature conversion, and HKA propagation. -/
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
    (hc0 : 0 ≤ c) (hc : c ≤ 1 / 4000)
    (hqpEnd : (A (m + 1)).F.q ≤ (A (m + 1)).F.p)
    (hmEnd : ((A (m + 1)).F.m : ℝ) ≤ c * t)
    (hDEnd : ((A (m + 1)).F.D : ℝ) ≤ 9 * c * t) :
    RightEntryBoundsSurvivalWide n A m := by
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
