import DirichletDivisor.Sladkey.TreeSpan3RootWide
import DirichletDivisor.Sladkey.SurvPath
import DirichletDivisor.Sladkey.DL

set_option linter.style.whitespace false

/-!
# Sladkey: chain contexts that remember the head's parent

`LeftHeadWideG` / `RightHeadWideG` are `LeftHead` / `RightHead` with the head's parent `P` additionally
known to satisfy `0 < P.F.q` and `6 ≤ P.F.D` (needed by `dl_left_spine_hKA_of_two_generation_entry`
and the curvature bound).  `LCtxWideG`, `RCtxWideG` are the chain contexts built on them (a verbatim copy of
`LCtx`, `RCtx` and their lemmas), and `path_ctxG_wide` carries them, with `6 ≤ D` and `0 < q`, along any
path from a root.  No smallness is needed here.
-/

namespace DirichletDivisor
namespace Sladkey

def LeftHeadWideG (n C : ℕ) (N0 : Node) : Prop :=
  RootDataWide n N0 ∨ ∃ (P L0 : Node) (w0 : ℕ), step n C P = .branch w0 L0 N0 ∧ OffInv n P ∧
    0 < P.F.p ∧ 0 < P.F.q ∧ 6 ≤ P.F.D

def RightHeadWideG (n C : ℕ) (N0 : Node) : Prop :=
  RootDataWide n N0 ∨ ∃ (P R0 : Node) (w0 : ℕ), step n C P = .branch w0 N0 R0 ∧ OffInv n P ∧
    0 < P.F.p ∧ 0 < P.F.q ∧ 6 ≤ P.F.D

theorem leftHeadWideG_to (n C : ℕ) (N0 : Node) (h : LeftHeadWideG n C N0) : LeftHeadWide n C N0 := by
  rcases h with h | ⟨P, L0, w0, h1, h2, h3, hp, hq, hD⟩
  · exact Or.inl h
  · exact Or.inr ⟨P, L0, w0, h1, h2, hp⟩

theorem rightHeadWideG_to (n C : ℕ) (N0 : Node) (h : RightHeadWideG n C N0) : RightHeadWide n C N0 := by
  rcases h with h | ⟨P, R0, w0, h1, h2, h3, hp, hq, hD⟩
  · exact Or.inl h
  · exact Or.inr ⟨P, R0, w0, h1, h2, hp⟩

/-- The left chain through `N`: the path `A 0, …, A j0 = N` of left-child steps from an admissible
head, with the survival bounds of the earlier nodes; `m ≤ j0` records that `N` is at least the
`m`-th node of its chain. -/
def LCtxWideG (n C m : ℕ) (N : Node) : Prop :=
  ∃ (A Rr : ℕ → Node) (w : ℕ → ℕ) (j0 : ℕ), m ≤ j0 ∧ A j0 = N ∧ LeftHeadWideG n C (A 0) ∧
    (∀ j, j < j0 → step n C (A j) = .branch (w j) (A (j + 1)) (Rr j)) ∧
    (∀ j, 1 ≤ j → j < j0 → 11 ≤ (A j).w)

/-- The right chain through `N`. -/
def RCtxWideG (n C m : ℕ) (N : Node) : Prop :=
  ∃ (A Ls : ℕ → Node) (w : ℕ → ℕ) (j0 : ℕ), m ≤ j0 ∧ A j0 = N ∧ RightHeadWideG n C (A 0) ∧
    (∀ j, j < j0 → step n C (A j) = .branch (w j) (Ls j) (A (j + 1))) ∧
    (∀ j, 1 ≤ j → j < j0 → 11 ≤ (A j).h)

theorem lctxWideG_head (n C : ℕ) (N0 : Node) (h : LeftHeadWideG n C N0) : LCtxWideG n C 0 N0 :=
  ⟨fun _ => N0, fun _ => N0, fun _ => 0, 0, le_rfl, rfl, h,
    fun j hj => absurd hj (Nat.not_lt_zero _), fun j h1 hj => absurd hj (by omega)⟩

theorem rctxWideG_head (n C : ℕ) (N0 : Node) (h : RightHeadWideG n C N0) : RCtxWideG n C 0 N0 :=
  ⟨fun _ => N0, fun _ => N0, fun _ => 0, 0, le_rfl, rfl, h,
    fun j hj => absurd hj (Nat.not_lt_zero _), fun j h1 hj => absurd hj (by omega)⟩

theorem lctxWideG_mono (n C : ℕ) (N : Node) : LCtxWideG n C 1 N → LCtxWideG n C 0 N := by
  rintro ⟨A, Rr, w, j0, h1, h2, h3, h4, h5⟩
  exact ⟨A, Rr, w, j0, Nat.zero_le _, h2, h3, h4, h5⟩

theorem rctxWideG_mono (n C : ℕ) (N : Node) : RCtxWideG n C 1 N → RCtxWideG n C 0 N := by
  rintro ⟨A, Ls, w, j0, h1, h2, h3, h4, h5⟩
  exact ⟨A, Ls, w, j0, Nat.zero_le _, h2, h3, h4, h5⟩

/-- Descending to the left child extends the left chain. -/
theorem lctxWideG_extend (n C : ℕ) (N L Rn : Node) (w : ℕ) (hs : step n C N = .branch w L Rn)
    (hw : 11 ≤ N.w) : LCtxWideG n C 0 N → LCtxWideG n C 1 L := by
  rintro ⟨A, Rr, w', j0, -, hA, hhead, hst, hh⟩
  refine ⟨extLe A j0 L, extLt Rr j0 Rn, extLt w' j0 w, j0 + 1, by omega, ?_, ?_, ?_, ?_⟩
  · exact extLe_gt A j0 L (Nat.lt_succ_self j0)
  · rw [extLe_le A j0 L (Nat.zero_le _)]; exact hhead
  · intro j hj
    by_cases hjl : j < j0
    · rw [extLe_le A j0 L hjl.le, extLe_le A j0 L (by omega : j + 1 ≤ j0),
        extLt_lt w' j0 w hjl, extLt_lt Rr j0 Rn hjl]
      exact hst j hjl
    · have hj0 : j = j0 := by omega
      rw [extLe_le A j0 L (by omega : j ≤ j0), extLe_gt A j0 L (by omega : j0 < j + 1),
        extLt_ge w' j0 w (by omega : j0 ≤ j), extLt_ge Rr j0 Rn (by omega : j0 ≤ j), hj0, hA]
      exact hs
  · intro j hj1 hj
    by_cases hjl : j < j0
    · rw [extLe_le A j0 L hjl.le]; exact hh j hj1 hjl
    · have hj0 : j = j0 := by omega
      rw [extLe_le A j0 L (by omega : j ≤ j0), hj0, hA]
      exact hw

/-- Descending to the right child extends the right chain. -/
theorem rctxWideG_extend (n C : ℕ) (N L Rn : Node) (w : ℕ) (hs : step n C N = .branch w L Rn)
    (hh : 11 ≤ N.h) : RCtxWideG n C 0 N → RCtxWideG n C 1 Rn := by
  rintro ⟨A, Ls, w', j0, -, hA, hhead, hst, hhs⟩
  refine ⟨extLe A j0 Rn, extLt Ls j0 L, extLt w' j0 w, j0 + 1, by omega, ?_, ?_, ?_, ?_⟩
  · exact extLe_gt A j0 Rn (Nat.lt_succ_self j0)
  · rw [extLe_le A j0 Rn (Nat.zero_le _)]; exact hhead
  · intro j hj
    by_cases hjl : j < j0
    · rw [extLe_le A j0 Rn hjl.le, extLe_le A j0 Rn (by omega : j + 1 ≤ j0),
        extLt_lt w' j0 w hjl, extLt_lt Ls j0 L hjl]
      exact hst j hjl
    · have hj0 : j = j0 := by omega
      rw [extLe_le A j0 Rn (by omega : j ≤ j0), extLe_gt A j0 Rn (by omega : j0 < j + 1),
        extLt_ge w' j0 w (by omega : j0 ≤ j), extLt_ge Ls j0 L (by omega : j0 ≤ j), hj0, hA]
      exact hs
  · intro j hj1 hj
    by_cases hjl : j < j0
    · rw [extLe_le A j0 Rn hjl.le]; exact hhs j hj1 hjl
    · have hj0 : j = j0 := by omega
      rw [extLe_le A j0 Rn (by omega : j ≤ j0), hj0, hA]
      exact hh
      


/-- Basic data at a wide left-chain head (a root or a right child). -/
theorem leftHeadWideG_spine_start (n C : ℕ) (N0 : Node)
    (hhead : LeftHeadWideG n C N0) :
    OffInv n N0 ∧ 0 < N0.F.p ∧ 1 ≤ N0.h := by
  rcases hhead with hroot | ⟨P, L0, w0, hP, hI, hp, hq, hD⟩
  · obtain ⟨hI0, hp0, hq0, hw0, hh0⟩ :=
      rootDataWide_spine_start n N0 hroot
    exact ⟨hI0, hp0, hh0⟩
  · have hI0 : OffInv n N0 :=
      (step_branch_inv n C P L0 N0 w0 hP hI hp).2
    have hDpos : 0 < P.F.D :=
      lt_of_lt_of_le hp P.F.p_lt_D.le
    have hp0 : 0 < N0.F.p := by
      have hF := (step_branch_F n C P L0 N0 w0 hP).2
      rw [hF, Farey.rightChild_p]
      exact hDpos
    have hh0 : 1 ≤ N0.h := by
      have hpos := step_branch_pos n C P L0 N0 w0 hP
      omega
    exact ⟨hI0, hp0, hh0⟩

/-- Basic data at a wide right-chain head (a root or a left child). -/
theorem rightHeadWideG_spine_start (n C : ℕ) (N0 : Node)
    (hhead : RightHeadWideG n C N0) :
    OffInv n N0 ∧ 0 < N0.F.p ∧ 0 < N0.F.q ∧ 1 ≤ N0.w := by
  rcases hhead with hroot | ⟨P, R0, w0, hP, hI, hp, hq, hD⟩
  · obtain ⟨hI0, hp0, hq0, hw0, hh0⟩ :=
      rootDataWide_spine_start n N0 hroot
    exact ⟨hI0, hp0, hq0, hw0⟩
  · have hI0 : OffInv n N0 :=
      (step_branch_inv n C P N0 R0 w0 hP hI hp).1
    have hF := (step_branch_F n C P N0 R0 w0 hP).1
    have hp0 : 0 < N0.F.p := by
      rw [hF, Farey.leftChild_p]
      exact hp
    have hDpos : 0 < P.F.D :=
      lt_of_lt_of_le hp P.F.p_lt_D.le
    have hq0 : 0 < N0.F.q := by
      rw [hF, Farey.leftChild_q]
      exact hDpos
    have hw0 : 1 ≤ N0.w := by
      have hpos := step_branch_pos n C P N0 R0 w0 hP
      omega
    exact ⟨hI0, hp0, hq0, hw0⟩

theorem rootDataWide_D (n : ℕ) (N0 : Node) (hR : RootDataWide n N0) : 6 ≤ N0.F.D := by
  obtain ⟨s, w0, h, c1, c2, Y5, X2, Y2, t, hs1, ht, ht3, hst, hX2, hX2pos, hY2, hY5, hC1, hC2,
    hW, hH, hw0, hh0, hsn, hN⟩ := hR
  subst hN
  have hp := mkRoot_p s w0 h c1 c2
  have hq := mkRoot_q s w0 h c1 c2
  have hK0 : (((rootS s).K : ℕ) : ℝ) = 2 * (s : ℝ) + 1 := by
    simp only [rootS, Farey.K]; push_cast; ring
  have hK2 : (rootS s).K = 2 * s + 1 := by exact_mod_cast hK0
  have hK : (mkRoot s w0 h c1 c2).F.K = 2 * s + 1 := hK2
  rw [Farey.D_eq, hp, hq, hK]
  omega

theorem lctxWideG_to (n C m : ℕ) (N : Node) (h : LCtxWideG n C m N) : LCtxWide n C m N := by
  obtain ⟨A, Rr, w, j0, h1, h2, h3, h4, h5⟩ := h
  exact ⟨A, Rr, w, j0, h1, h2, leftHeadWideG_to n C _ h3, h4, h5⟩

theorem rctxWideG_to (n C m : ℕ) (N : Node) (h : RCtxWideG n C m N) : RCtxWide n C m N := by
  obtain ⟨A, Ls, w, j0, h1, h2, h3, h4, h5⟩ := h
  exact ⟨A, Ls, w, j0, h1, h2, rightHeadWideG_to n C _ h3, h4, h5⟩

theorem path_ctxG_wide (n C : ℕ) (hC : C = 10) (N0 : Node) (hR : RootDataWide n N0) :
    ∀ (l : List Bool) (M : Node), pathNode n C N0 l = some M →
      OffInv n M ∧ 0 < M.F.p ∧ 0 < M.F.q ∧ 6 ≤ M.F.D ∧ LCtxWideG n C 0 M ∧ RCtxWideG n C 0 M ∧
      (∀ l', l = l' ++ [false] → LCtxWideG n C 1 M) ∧ (∀ l', l = l' ++ [true] → RCtxWideG n C 1 M) := by
  intro l
  induction l using List.reverseRecOn with
  | nil =>
    intro M hM
    rw [pathNode_nil] at hM
    cases hM
    obtain ⟨hI, hp, hq, -⟩ := rootDataWide_basic n N0 hR
    refine ⟨hI, hp, hq, rootDataWide_D n N0 hR, lctxWideG_head n C N0 (Or.inl hR),
      rctxWideG_head n C N0 (Or.inl hR), ?_, ?_⟩
    · intro l' h
      simp at h
    · intro l' h
      simp at h
  | append_singleton l' x ih =>
    intro M hM
    obtain ⟨P, L, R, w, hP, hs, hMeq⟩ := pathNode_snoc n C l' x N0 M hM
    obtain ⟨hI, hp, hq, hD, hL0, hR0, -, -⟩ := ih P hP
    have hd := step_branch_dims n C P L R w hs
    rw [hC] at hd
    have hw11 : 11 ≤ P.w := by have := postStrip_w_le n P; omega
    have hh11 : 11 ≤ P.h := by have := postStrip_h_le n P; omega
    obtain ⟨hIL, hIR⟩ := step_branch_inv n C P L R w hs hI hp
    obtain ⟨⟨hpL, hqL⟩, ⟨hpR, hqR⟩⟩ := step_branch_pq n C P L R w hs hp hq
    obtain ⟨hFL, hFR⟩ := step_branch_F n C P L R w hs
    have hDL : 6 ≤ L.F.D := by
      have h1 : P.F.D ≤ P.F.leftChild.D := (dl_farey_left_D_lt P.F).le
      rw [hFL]; omega
    have hDR : 6 ≤ R.F.D := by
      have h1 : P.F.D ≤ P.F.rightChild.D := (dl_farey_right_D_lt P.F).le
      rw [hFR]; omega
    have hLC1 := lctxWideG_extend n C P L R w hs hw11 hL0
    have hRC1 := rctxWideG_extend n C P L R w hs hh11 hR0
    cases x
    · have hML : M = L := hMeq
      subst hML
      refine ⟨hIL, hpL, hqL, hDL, lctxWideG_mono n C M hLC1,
        rctxWideG_head n C M (Or.inr ⟨P, R, w, hs, hI, hp, hq, hD⟩), fun l'' _ => hLC1,
        fun l'' h => ?_⟩
      have h2 := (List.append_inj' h rfl).2
      simp at h2
    · have hMR : M = R := hMeq
      subst hMR
      refine ⟨hIR, hpR, hqR, hDR, lctxWideG_head n C M (Or.inr ⟨P, L, w, hs, hI, hp, hq, hD⟩),
        rctxWideG_mono n C M hRC1, fun l'' h => ?_, fun l'' _ => hRC1⟩
      have h2 := (List.append_inj' h rfl).2
      simp at h2

end Sladkey
end DirichletDivisor
