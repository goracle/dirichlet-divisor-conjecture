import DirichletDivisor.Sladkey.TreeSpan3Root

set_option linter.style.whitespace false

/-!
Wide root-start interface for TreeSpan3.  The old narrow root data and tree
interface remain untouched.  The explicit t ≥ 220 bound supplies the square-root rounding margin in the
wide right-lineage start and the lower bound needed by the small-s root HKA estimate.
-/

namespace DirichletDivisor
namespace Sladkey

def RootDataWide (n : ℕ) (N0 : Node) : Prop :=
  ∃ (s w0 h c1 c2 Y5 X2 Y2 : ℕ) (t : ℝ), 1 ≤ s ∧ 220 ≤ t ∧
    (n : ℝ) = t ^ 3 ∧ (s : ℝ) + 1 ≤ t / 10 ∧
    X2 = Nat.sqrt (n / s) ∧ 0 < X2 ∧ Y2 = n / X2 ∧
    Y5 = n / (Nat.sqrt (n / (s + 1)) + 1) ∧
    c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 ∧
    c2 = s * X2 + Y2 ∧
    (w0 : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ)) ∧
    (h : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) -
      ((s : ℤ) * (X2 : ℤ) + (Y2 : ℤ)) ∧
    1 ≤ w0 ∧ 1 ≤ h ∧ s * s * (s + 1) ≤ n ∧ N0 = mkRoot s w0 h c1 c2

def LeftHeadWide (n C : ℕ) (N0 : Node) : Prop :=
  RootDataWide n N0 ∨
    ∃ (P L0 : Node) (w0 : ℕ),
      step n C P = .branch w0 L0 N0 ∧ OffInv n P ∧ 0 < P.F.p

def RightHeadWide (n C : ℕ) (N0 : Node) : Prop :=
  RootDataWide n N0 ∨
    ∃ (P R0 : Node) (w0 : ℕ),
      step n C P = .branch w0 N0 R0 ∧ OffInv n P ∧ 0 < P.F.p

theorem rootDataWide_basic (n : ℕ) (N0 : Node) (hR : RootDataWide n N0) :
    OffInv n N0 ∧ 0 < N0.F.p ∧ 0 < N0.F.q ∧ PosNode N0 := by
  obtain ⟨s, w0, h, c1, c2, Y5, X2, Y2, t, hs1, ht, ht3, hst, hX2,
    hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ := hR
  subst hN
  refine ⟨offInv_mkRoot n s w0 h c1 c2 X2 Y2 (Nat.sqrt (n / (s + 1)) + 1) Y5 hs1
      (Nat.succ_pos _) hY5 hC1 hX2pos hY2 hC2, ?_, ?_,
    posNode_mkRoot s w0 h c1 c2 (by omega) (by omega)⟩
  · rw [mkRoot_p]; omega
  · rw [mkRoot_q]; omega

theorem rootDataWide_spine_start (n : ℕ) (N0 : Node)
    (hR : RootDataWide n N0) :
    OffInv n N0 ∧ 0 < N0.F.p ∧ 0 < N0.F.q ∧
      1 ≤ N0.w ∧ 1 ≤ N0.h := by
  obtain ⟨hI, hp, hq, -⟩ := rootDataWide_basic n N0 hR
  obtain ⟨s, w0, h, c1, c2, Y5, X2, Y2, t, hs1, ht, ht3, hst, hX2,
    hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ := hR
  refine ⟨hI, hp, hq, ?_, ?_⟩
  · rw [hN]; exact hw0
  · rw [hN]; exact hh0

theorem leftHead_g_wide (n C : ℕ) (hn6 : 1000000 ≤ n)
    (N0 : Node) (hhead : LeftHeadWide n C N0)
    (N R : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = N0)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (N (j + 1)) (R j))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).w) :
    ∀ j, 1 ≤ j → j ≤ M → gOf n (N j) ≤ 0 := by
  rcases hhead with hr | ⟨P, L0, w0, hP, hI, hp⟩
  · obtain ⟨s, w0, h, c1, c2, Y5, X2, Y2, t, hs1, ht, ht3, hst,
      hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ := hr
    intro j hj1 hj
    exact rootStart_lineage_g_le_wide n C hn6 s w0 h c1 c2 Y5 X2 Y2 t
      hs1 (by linarith : 6 ≤ t) ht3 hst hX2pos hY2 hY5 hC1 hC2 hH
      N R w M (h0.trans hN) hs hh j hj
  · exact rightStart_g_le_all n C hn6 P L0 N0 w0 hP hI hp N R w M h0 hs hh

theorem rightHead_gw_wide (n C : ℕ) (hn6 : 1000000 ≤ n)
    (N0 : Node) (hhead : RightHeadWide n C N0)
    (N L : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = N0)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (L j) (N (j + 1)))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).h) :
    ∀ j, 1 ≤ j → j ≤ M → gwOf n (N j) ≤ 0 := by
  rcases hhead with hr | ⟨P, R0, w0, hP, hI, hp⟩
  · obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t, hs1, ht, ht3, hst,
      hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ := hr
    have h0' : N 0 = mkRoot s wr h c1 c2 := h0.trans hN
    have hI0 : OffInv n (N 0) := by
      rw [h0']
      exact offInv_mkRoot n s wr h c1 c2 X2 Y2 (Nat.sqrt (n / (s + 1)) + 1) Y5
        hs1 (Nat.succ_pos _) hY5 hC1 hX2pos hY2 hC2
    have hp0 : 0 < (N 0).F.p := by rw [h0', mkRoot_p]; omega
    have hq0 : 0 < (N 0).F.q := by rw [h0', mkRoot_q]; omega
    have hw0' : 1 ≤ (N 0).w := by rw [h0']; exact hw0
    have hresult := rootStart_gw_le'_wide n C hn6 s wr h c1 c2 Y5 X2 Y2 t
      hs1 (by linarith : 6 ≤ t) (by linarith : 220 ≤ t) ht3
      (by linarith : (s : ℝ) ≤ t / 10) hX2 hX2pos hY2 hY5 hC1 hC2 hW
      hw0 N L w M h0' hI0 hp0 hq0 hw0' hs hh
    intro j hj1 hj
    exact hresult j hj
  · intro j hj1 hj
    have hpN : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
    obtain ⟨v4, hv4, hu4, hL, -⟩ := step_branch_L_le n C P N0 R0 w0 hP
    have hu := step_branch_c1_lt n C P N0 R0 w0 hP
    have hD : 0 < (postStrip n P).F.D :=
      lt_of_lt_of_le hpN (postStrip n P).F.p_lt_D.le
    have hN0 : N 0 = (postStrip n P).child1 (u4of n (postStrip n P))
        (u4of n (postStrip n P) + v4) := h0.trans hL
    have hI0 : OffInv n (N 0) := by
      rw [h0]; exact (step_branch_inv n C P N0 R0 w0 hP hI hp).1
    have hp0 : 0 < (N 0).F.p := by
      rw [hN0]; simp only [Node.child1, Farey.leftChild_p]; exact hpN
    have hq0 : 0 < (N 0).F.q := by
      rw [hN0]; simp only [Node.child1, Farey.leftChild_q]; exact hD
    have hw0 : 1 ≤ (N 0).w := by
      rw [hN0]
      show 1 ≤ u4of n (postStrip n P)
      omega
    exact leftStart_gw_le_all n C hn6 P N0 R0 w0 hP hI hp
      N L w M h0 hI0 hp0 hq0 hw0 hs hh j hj

/-! Wide chain contexts. -/

def LCtxWide (n C m : ℕ) (N : Node) : Prop :=
  ∃ (A Rr : ℕ → Node) (w : ℕ → ℕ) (j0 : ℕ),
    m ≤ j0 ∧ A j0 = N ∧ LeftHeadWide n C (A 0) ∧
    (∀ j, j < j0 → step n C (A j) = .branch (w j) (A (j + 1)) (Rr j)) ∧
    (∀ j, 1 ≤ j → j < j0 → 11 ≤ (A j).w)

def RCtxWide (n C m : ℕ) (N : Node) : Prop :=
  ∃ (A Ls : ℕ → Node) (w : ℕ → ℕ) (j0 : ℕ),
    m ≤ j0 ∧ A j0 = N ∧ RightHeadWide n C (A 0) ∧
    (∀ j, j < j0 → step n C (A j) = .branch (w j) (Ls j) (A (j + 1))) ∧
    (∀ j, 1 ≤ j → j < j0 → 11 ≤ (A j).h)

theorem lctxWide_head (n C : ℕ) (N0 : Node) (h : LeftHeadWide n C N0) :
    LCtxWide n C 0 N0 :=
  ⟨fun _ => N0, fun _ => N0, fun _ => 0, 0, le_rfl, rfl, h,
    fun j hj => absurd hj (Nat.not_lt_zero _), fun j h1 hj => absurd hj (by omega)⟩

theorem rctxWide_head (n C : ℕ) (N0 : Node) (h : RightHeadWide n C N0) :
    RCtxWide n C 0 N0 :=
  ⟨fun _ => N0, fun _ => N0, fun _ => 0, 0, le_rfl, rfl, h,
    fun j hj => absurd hj (Nat.not_lt_zero _), fun j h1 hj => absurd hj (by omega)⟩

theorem lctxWide_mono (n C : ℕ) (N : Node) :
    LCtxWide n C 1 N → LCtxWide n C 0 N := by
  rintro ⟨A, Rr, w, j0, h1, h2, h3, h4, h5⟩
  exact ⟨A, Rr, w, j0, Nat.zero_le _, h2, h3, h4, h5⟩

theorem rctxWide_mono (n C : ℕ) (N : Node) :
    RCtxWide n C 1 N → RCtxWide n C 0 N := by
  rintro ⟨A, Ls, w, j0, h1, h2, h3, h4, h5⟩
  exact ⟨A, Ls, w, j0, Nat.zero_le _, h2, h3, h4, h5⟩

theorem lctxWide_extend (n C : ℕ) (N L Rn : Node) (w : ℕ)
    (hs : step n C N = .branch w L Rn) (hw : 11 ≤ N.w) :
    LCtxWide n C 0 N → LCtxWide n C 1 L := by
  rintro ⟨A, Rr, w', j0, -, hA, hhead, hst, hh⟩
  refine ⟨extLe A j0 L, extLt Rr j0 Rn, extLt w' j0 w,
    j0 + 1, by omega, ?_, ?_, ?_, ?_⟩
  · exact extLe_gt A j0 L (Nat.lt_succ_self j0)
  · rw [extLe_le A j0 L (Nat.zero_le _)]; exact hhead
  · intro j hj
    by_cases hjl : j < j0
    · rw [extLe_le A j0 L hjl.le, extLe_le A j0 L (by omega : j + 1 ≤ j0),
        extLt_lt w' j0 w hjl, extLt_lt Rr j0 Rn hjl]
      exact hst j hjl
    · have hj0 : j = j0 := by omega
      rw [extLe_le A j0 L (by omega : j ≤ j0),
        extLe_gt A j0 L (by omega : j0 < j + 1),
        extLt_ge w' j0 w (by omega : j0 ≤ j),
        extLt_ge Rr j0 Rn (by omega : j0 ≤ j), hj0, hA]
      exact hs
  · intro j hj1 hj
    by_cases hjl : j < j0
    · rw [extLe_le A j0 L hjl.le]; exact hh j hj1 hjl
    · have hj0 : j = j0 := by omega
      rw [extLe_le A j0 L (by omega : j ≤ j0), hj0, hA]
      exact hw

theorem rctxWide_extend (n C : ℕ) (N L Rn : Node) (w : ℕ)
    (hs : step n C N = .branch w L Rn) (hh : 11 ≤ N.h) :
    RCtxWide n C 0 N → RCtxWide n C 1 Rn := by
  rintro ⟨A, Ls, w', j0, -, hA, hhead, hst, hhs⟩
  refine ⟨extLe A j0 Rn, extLt Ls j0 L, extLt w' j0 w,
    j0 + 1, by omega, ?_, ?_, ?_, ?_⟩
  · exact extLe_gt A j0 Rn (Nat.lt_succ_self j0)
  · rw [extLe_le A j0 Rn (Nat.zero_le _)]; exact hhead
  · intro j hj
    by_cases hjl : j < j0
    · rw [extLe_le A j0 Rn hjl.le, extLe_le A j0 Rn (by omega : j + 1 ≤ j0),
        extLt_lt w' j0 w hjl, extLt_lt Ls j0 L hjl]
      exact hst j hjl
    · have hj0 : j = j0 := by omega
      rw [extLe_le A j0 Rn (by omega : j ≤ j0),
        extLe_gt A j0 Rn (by omega : j0 < j + 1),
        extLt_ge w' j0 w (by omega : j0 ≤ j),
        extLt_ge Ls j0 L (by omega : j0 ≤ j), hj0, hA]
      exact hs
  · intro j hj1 hj
    by_cases hjl : j < j0
    · rw [extLe_le A j0 Rn hjl.le]; exact hhs j hj1 hjl
    · have hj0 : j = j0 := by omega
      rw [extLe_le A j0 Rn (by omega : j ≤ j0), hj0, hA]
      exact hh

theorem leftHeadWide_spine_start (n C : ℕ) (N0 : Node)
    (hhead : LeftHeadWide n C N0) :
    OffInv n N0 ∧ 0 < N0.F.p ∧ 1 ≤ N0.h := by
  rcases hhead with hroot | ⟨P, L0, w0, hP, hI, hp⟩
  · obtain ⟨hI0, hp0, hq0, hw0, hh0⟩ :=
      rootDataWide_spine_start n N0 hroot
    exact ⟨hI0, hp0, hh0⟩
  · have hI0 : OffInv n N0 :=
      (step_branch_inv n C P L0 N0 w0 hP hI hp).2
    have hD : 0 < P.F.D := lt_of_lt_of_le hp P.F.p_lt_D.le
    have hp0 : 0 < N0.F.p := by
      have hF := (step_branch_F n C P L0 N0 w0 hP).2
      rw [hF, Farey.rightChild_p]
      exact hD
    have hh0 : 1 ≤ N0.h := by
      have hpos := step_branch_pos n C P L0 N0 w0 hP
      omega
    exact ⟨hI0, hp0, hh0⟩

theorem rightHeadWide_spine_start (n C : ℕ) (N0 : Node)
    (hhead : RightHeadWide n C N0) :
    OffInv n N0 ∧ 0 < N0.F.p ∧ 0 < N0.F.q ∧ 1 ≤ N0.w := by
  rcases hhead with hroot | ⟨P, R0, w0, hP, hI, hp⟩
  · obtain ⟨hI0, hp0, hq0, hw0, hh0⟩ :=
      rootDataWide_spine_start n N0 hroot
    exact ⟨hI0, hp0, hq0, hw0⟩
  · have hI0 : OffInv n N0 :=
      (step_branch_inv n C P N0 R0 w0 hP hI hp).1
    have hF := (step_branch_F n C P N0 R0 w0 hP).1
    have hp0 : 0 < N0.F.p := by
      rw [hF, Farey.leftChild_p]
      exact hp
    have hD : 0 < P.F.D := lt_of_lt_of_le hp P.F.p_lt_D.le
    have hq0 : 0 < N0.F.q := by
      rw [hF, Farey.leftChild_q]
      exact hD
    have hw0 : 1 ≤ N0.w := by
      have hpos := step_branch_pos n C P N0 R0 w0 hP
      omega
    exact ⟨hI0, hp0, hq0, hw0⟩

theorem lctxWide_spine_data (n C : ℕ) (N : Node)
    (hctx : LCtxWide n C 0 N) :
    ∃ (A Rr : ℕ → Node) (w : ℕ → ℕ) (j0 : ℕ),
      A j0 = N ∧ LeftHeadWide n C (A 0) ∧ IsLeftSpine n A j0 := by
  rcases hctx with ⟨A, Rr, w, j0, -, hA, hhead, hst, -⟩
  obtain ⟨hI0, hp0, hh0⟩ := leftHeadWide_spine_start n C (A 0) hhead
  exact ⟨A, Rr, w, j0, hA, hhead,
    isLeftSpine_of_chain n C j0 A Rr w hI0 hp0 hh0 hst⟩

theorem rctxWide_spine_data (n C : ℕ) (N : Node)
    (hctx : RCtxWide n C 0 N) :
    ∃ (A Ls : ℕ → Node) (w : ℕ → ℕ) (j0 : ℕ),
      A j0 = N ∧ RightHeadWide n C (A 0) ∧ IsRightSpine n A j0 := by
  rcases hctx with ⟨A, Ls, w, j0, -, hA, hhead, hst, -⟩
  obtain ⟨hI0, hp0, hq0, hw0⟩ := rightHeadWide_spine_start n C (A 0) hhead
  exact ⟨A, Ls, w, j0, hA, hhead,
    isRightSpine_of_chain n C j0 A Ls w hI0 hp0 hq0 hw0 hst⟩

theorem box2''_post_wide (n C : ℕ) (hn6 : 1000000 ≤ n)
    (N : Node) (k : Kind) (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hdw : 10 < (postStrip n N).w) (hdh : 10 < (postStrip n N).h)
    (hL : k = Kind.left → LCtxWide n C 1 N)
    (hR : k = Kind.right → RCtxWide n C 1 N)
    (hroot : k = Kind.root → RootDataWide n N) :
    Box2'' n k (postStrip n N) := by
  have hw11 : 11 ≤ N.w := by have := postStrip_w_le n N; omega
  have hh11 : 11 ≤ N.h := by have := postStrip_h_le n N; omega
  cases k with
  | root =>
    obtain ⟨s, w0, h, c1, c2, Y5, X2, Y2, t, hs1, ht, ht3, hst, hX2,
      hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ := hroot rfl
    rw [hN]
    have hbox := root_box2_post n s w0 h c1 c2 Y5 X2 Y2 hs1 hsn
      hw0 hh0 hX2 hX2pos hY2 hY5 hC1 hC2 hW hH
    exact ⟨Or.inr hbox.1, Or.inr hbox.2⟩
  | left =>
    obtain ⟨A, Rr, w, j0, hj0, hA, hhead, hs, hh⟩ := hL rfl
    have hh' : ∀ j, 1 ≤ j → j ≤ j0 → 11 ≤ (A j).w := by
      intro j h1 h2
      by_cases hjl : j < j0
      · exact hh j h1 hjl
      · have hj : j = j0 := by omega
        rw [hj, hA]; exact hw11
    have hg := leftHead_g_wide n C hn6 (A 0) hhead A Rr w j0 rfl hs hh'
      j0 hj0 le_rfl
    rw [hA] at hg
    exact ⟨Or.inl rfl, Or.inr (boxAt'_post_of_g n N hp (by omega) hg)⟩
  | right =>
    obtain ⟨A, Ls, w, j0, hj0, hA, hhead, hs, hh⟩ := hR rfl
    have hh' : ∀ j, 1 ≤ j → j ≤ j0 → 11 ≤ (A j).h := by
      intro j h1 h2
      by_cases hjl : j < j0
      · exact hh j h1 hjl
      · have hj : j = j0 := by omega
        rw [hj, hA]; exact hh11
    have hg := rightHead_gw_wide n C hn6 (A 0) hhead A Ls w j0 rfl hs hh'
      j0 hj0 le_rfl
    rw [hA] at hg
    refine ⟨Or.inr ?_, Or.inl rfl⟩
    refine boxAt_of_gw n (postStrip n N) (by rw [postStrip_F]; exact hq) ?_
    rw [gwOf_postStrip n N (by omega)]
    exact hg

theorem treeSpan3_ind_wide (n C : ℕ) (hC : C = 10)
    (hn6 : 1000000 ≤ n) :
    ∀ (fuel : ℕ) (k : Kind) (N : Node), OffInv n N → 0 < N.F.p → 0 < N.F.q →
      LCtxWide n C 0 N → RCtxWide n C 0 N →
      (k = Kind.left → LCtxWide n C 1 N) →
      (k = Kind.right → RCtxWide n C 1 N) →
      (k = Kind.root → RootDataWide n N) →
      TreeSpan3 n C fuel k N := by
  intro fuel
  induction fuel with
  | zero =>
    intro k N _ _ _ _ _ _ _ _
    trivial
  | succ f ih =>
    intro k N hI hp hq hL0 hR0 hLk hRk hroot
    rcases hs : step n C N with ⟨kk, wk⟩ | ⟨w, L, Rn⟩
    · rcases kk with _ | _ | r
      · simp only [TreeSpan3, hs]
      · simp only [TreeSpan3, hs]
      · simp only [TreeSpan3, hs]
        have hd := step_fallback_dims n C N r wk hs
        rw [hC] at hd
        exact box2''_post_wide n C hn6 N k hp hq hd.1 hd.2 hLk hRk hroot
    · simp only [TreeSpan3, hs]
      have hd := step_branch_dims n C N L Rn w hs
      rw [hC] at hd
      have hw11 : 11 ≤ N.w := by have := postStrip_w_le n N; omega
      have hh11 : 11 ≤ N.h := by have := postStrip_h_le n N; omega
      obtain ⟨hIL, hIR⟩ := step_branch_inv n C N L Rn w hs hI hp
      obtain ⟨⟨hpL, hqL⟩, ⟨hpR, hqR⟩⟩ :=
        step_branch_pq n C N L Rn w hs hp hq
      have hLC1 := lctxWide_extend n C N L Rn w hs hw11 hL0
      have hRC1 := rctxWide_extend n C N L Rn w hs hh11 hR0
      refine ⟨box2''_post_wide n C hn6 N k hp hq hd.1 hd.2 hLk hRk hroot,
        ?_, ?_⟩
      · exact ih Kind.left L hIL hpL hqL (lctxWide_mono n C L hLC1)
          (rctxWide_head n C L (Or.inr ⟨N, Rn, w, hs, hI, hp⟩))
          (fun _ => hLC1) (fun h => by cases h) (fun h => by cases h)
      · exact ih Kind.right Rn hIR hpR hqR
          (lctxWide_head n C Rn (Or.inr ⟨N, L, w, hs, hI, hp⟩))
          (rctxWide_mono n C Rn hRC1)
          (fun h => by cases h) (fun _ => hRC1) (fun h => by cases h)

theorem rootDataWide_n_ge (n : ℕ) (R0 : Node) (hR : RootDataWide n R0) :
    1000000 ≤ n := by
  obtain ⟨s, w0, h, c1, c2, Y5, X2, Y2, t, hs1, ht, ht3, hst,
    hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ := hR
  have ht' : (220 : ℝ) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by norm_num) ht 3
  have hnR : (1000000 : ℝ) ≤ (n : ℝ) := by rw [ht3]; norm_num at ht'; linarith
  exact_mod_cast hnR

theorem treeSpan3_root_wide (n C : ℕ) (hC : C = 10)
    (R0 : Node) (hR : RootDataWide n R0) (fuel : ℕ) :
    TreeSpan3 n C fuel Kind.root R0 := by
  obtain ⟨hI, hp, hq, -⟩ := rootDataWide_basic n R0 hR
  have hn6 : 1000000 ≤ n := rootDataWide_n_ge n R0 hR
  exact treeSpan3_ind_wide n C hC hn6 fuel Kind.root R0 hI hp hq
    (lctxWide_head n C R0 (Or.inl hR))
    (rctxWide_head n C R0 (Or.inl hR))
    (fun h => by cases h) (fun h => by cases h) (fun _ => hR)

theorem treeSpan_root_wide (n C : ℕ) (hC : C = 10)
    (R0 : Node) (hR : RootDataWide n R0) (fuel : ℕ) :
    TreeSpan n C fuel R0 := by
  obtain ⟨-, -, -, hPos⟩ := rootDataWide_basic n R0 hR
  have hn6 : 1000000 ≤ n := rootDataWide_n_ge n R0 hR
  have hTS := treeSpan3_root_wide n C hC R0 hR fuel
  exact treeSpan_of_treeSpan3 n C (by omega) fuel Kind.root R0 hPos
    (fun h => by cases h) (fun h => by cases h) hTS

end Sladkey
end DirichletDivisor
