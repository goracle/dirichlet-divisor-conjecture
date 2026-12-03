import DirichletDivisor.Sladkey.WeightedStripCorrectness
import DirichletDivisor.Sladkey.WeightedFloorProofs
import DirichletDivisor.Sladkey.Total

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The node hypotheses needed for the exact first-strip decomposition.
The two span boxes and the offset invariant are stable under both strips.
-/
structure WeightedRunInvariant (n : ℕ) (N : Node) : Prop where
  hp : 0 < N.F.p
  hq : 0 < N.F.q
  hInv : OffInv n N
  hBox : BoxAt n N
  hBox' : BoxAt' n N
  hw : 0 < N.w
  hh : 0 < N.h


/--
A full excluded top edge supplies the exact Vfloor characterization needed
for a column strip, without requiring the vertical span box.
-/
private theorem weightedRegionSpec_eq_columnStripContribution_of_topOutside
    (n : ℕ) (N : Node)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hp : 0 < N.F.p) (hI : OffInv n N)
    (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1)) :
    Node.weightedRegionSpec n N =
      (if N.H 1 N.h ≤ (n : ℤ) then weightedColU1 n N else 0) +
        Node.weightedRegionSpec n (strip2 n N) := by
  by_cases hcol : N.H 1 N.h ≤ (n : ℤ)
  · have hOne : (1 : ℕ) ∈ Finset.Icc (1 : ℕ) N.w :=
      Finset.mem_Icc.mpr ⟨by omega, hw⟩
    have hHiff :=
      weightedVfloor_iff_of_OffInv_topOutside n N 1 hOne hp hI (hTop 1 hOne)
    have hTopCut : N.h ≤ (N.Vfloor n 1).toNat :=
      (hHiff N.h (Finset.mem_Icc.mpr ⟨hh, le_rfl⟩)).mp hcol
    have hcolUnder : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        N.H 1 v ≤ (n : ℤ) := by
      intro v hv
      exact (hHiff v hv).mpr
        (le_trans (Finset.mem_Icc.mp hv).2 hTopCut)
    rw [weightedRegionSpec_eq_col_add_strip2 n N hw hh hcolUnder]
    simp [hcol]
  · have hP2 : strip2 n N = N := by
      simp [strip2, hcol]
    simp [hP2, hcol]

/--
The two initial strips are an exact partition using only OffInv and the
outside edges inherited from a branch. A right-corner exclusion blocks the
row strip; a full right edge certifies it when the endpoint test fires. The
full top edge certifies the subsequent column strip.
-/
theorem weightedRegionSpec_eq_stripContribution_add_postStrip_of_boundaries
    (n : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1))
    (hRight :
      (n : ℤ) < N.H N.w 1 ∨
        ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
          (n : ℤ) < N.H (N.w + 1) v) :
    Node.weightedRegionSpec n N =
      weightedStripContribution n N +
        Node.weightedRegionSpec n (postStrip n N) := by
  classical
  let P1 : Node := strip1 n N
  by_cases hrow : N.H N.w 1 ≤ (n : ℤ)
  · have hRightFull : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (n : ℤ) < N.H (N.w + 1) v := by
      rcases hRight with hCorner | hFull
      · exact False.elim ((not_le_of_gt hCorner) hrow)
      · exact hFull
    have hOne : (1 : ℕ) ∈ Finset.Icc (1 : ℕ) N.h :=
      Finset.mem_Icc.mpr ⟨by omega, hh⟩
    have hHiff :=
      weightedUfloor_iff_of_OffInv_rightOutside n N 1 hOne hq hI
        (hRightFull 1 hOne)
    have hRightCut : N.w ≤ (N.Ufloor n 1).toNat :=
      (hHiff N.w (Finset.mem_Icc.mpr ⟨hw, le_rfl⟩)).mp hrow
    have hrowUnder : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        N.H u 1 ≤ (n : ℤ) := by
      intro u hu
      exact (hHiff u hu).mpr
        (le_trans (Finset.mem_Icc.mp hu).2 hRightCut)
    have hRowEq :=
      weightedRegionSpec_eq_row_add_strip1 n N hw hh hrowUnder
    have hP1h : P1.h = N.h - 1 := by
      dsimp [P1, strip1]
      rw [if_pos hrow]
    by_cases hP1zero : P1.h = 0
    · have hPostZero : (postStrip n N).h = 0 := by
        change (strip2 n P1).h = 0
        unfold strip2
        split_ifs <;> exact hP1zero
      have hP1Region :
          Node.weightedRegionSpec n P1 = 0 := by
        simp [Node.weightedRegionSpec, Node.weightedPointSet, hP1zero]
      have hPostRegion :
          Node.weightedRegionSpec n (postStrip n N) = 0 := by
        simp [Node.weightedRegionSpec, Node.weightedPointSet, hPostZero]
      have hStrip :
          weightedStripContribution n N = weightedRowV1 n N := by
        simp [weightedStripContribution, hw.ne', hh.ne',
          P1, hrow, hP1zero]
      rw [hRowEq, hP1Region, hStrip, hPostRegion]
    · have hP1pos : 0 < P1.h := Nat.pos_of_ne_zero hP1zero
      have hP1w : P1.w = N.w := by
        change (strip1 n N).w = N.w
        unfold strip1
        rw [if_pos hrow]
      have hIP1 : OffInv n P1 := strip1_inv n N hI
      have hP1F : P1.F = N.F := by
        change (strip1 n N).F = N.F
        unfold strip1
        rw [if_pos hrow]
      have hp1 : 0 < P1.F.p := by
        rw [hP1F]
        exact hp
      have hP1height : P1.h + 1 = N.h := by omega
      have hTopP1 : ∀ u ∈ Finset.Icc (1 : ℕ) P1.w,
          (n : ℤ) < P1.H u (P1.h + 1) := by
        intro u hu
        have huN : u ∈ Finset.Icc (1 : ℕ) N.w := by
          simpa [hP1w] using hu
        rw [weightedStrip1_H_shift n N u (P1.h + 1) hrow,
          hP1height]
        exact hTop u huN
      have hColEq :=
        weightedRegionSpec_eq_columnStripContribution_of_topOutside n P1
          (by rw [hP1w]; exact hw) hP1pos hp1 hIP1 hTopP1
      have hStrip :
          weightedStripContribution n N =
            weightedRowV1 n N +
              (if P1.H 1 P1.h ≤ (n : ℤ) then weightedColU1 n P1 else 0) := by
        simp [weightedStripContribution, hw.ne', hh.ne',
          P1, hrow, hP1zero]
      rw [hRowEq, hColEq, hStrip]
      simp [postStrip, P1, add_assoc]
  · have hP1 : P1 = N := by
      simp [P1, strip1, hrow]
    have hIP1 : OffInv n P1 := by
      rw [hP1]
      exact hI
    have hp1 : 0 < P1.F.p := by
      rw [hP1]
      exact hp
    have hTopP1 : ∀ u ∈ Finset.Icc (1 : ℕ) P1.w,
        (n : ℤ) < P1.H u (P1.h + 1) := by
      simpa [hP1] using hTop
    have hColEq :=
      weightedRegionSpec_eq_columnStripContribution_of_topOutside n P1
        (by rw [hP1]; exact hw)
        (by rw [hP1]; exact hh) hp1 hIP1 hTopP1
    have hStrip :
        weightedStripContribution n N =
          (if N.H 1 N.h ≤ (n : ℤ) then weightedColU1 n N else 0) := by
      simp [weightedStripContribution, hw.ne', hh.ne',
        P1, hrow, hP1]
    simpa [postStrip, P1, hP1, hStrip] using hColEq

/-- The invariant transports to the post-strip node when that node is nonempty. -/
private theorem weightedRunInvariant_postStrip
    {n : ℕ} {N : Node}
    (hN : WeightedRunInvariant n N)
    (hw : 0 < (postStrip n N).w)
    (hh : 0 < (postStrip n N).h) :
    WeightedRunInvariant n (postStrip n N) := by
  refine ⟨?_, ?_, postStrip_inv n N hN.hInv, ?_, ?_, hw, hh⟩
  · rw [postStrip_F]
    exact hN.hp
  · rw [postStrip_F]
    exact hN.hq
  · exact (weightedBoxAt_postStrip n N (Nat.succ_le_of_lt hN.hw)).2 hN.hBox
  · exact (weightedBoxAt'_postStrip n N (Nat.succ_le_of_lt hN.hh)).2 hN.hBox'

private theorem weightedRegionSpec_zero_of_width_zero
    (n : ℕ) (N : Node) (hw : N.w = 0) :
    Node.weightedRegionSpec n N = 0 := by
  simp [Node.weightedRegionSpec, Node.weightedPointSet, hw]

private theorem weightedRegionSpec_zero_of_height_zero
    (n : ℕ) (N : Node) (hh : N.h = 0) :
    Node.weightedRegionSpec n N = 0 := by
  simp [Node.weightedRegionSpec, Node.weightedPointSet, hh]

/--
The terminal choice only needs the outside edge corresponding to the axis
that the evaluator actually sums over: the top edge for columns, the right
edge for rows.
-/
theorem weightedTerminalChoice_eq_regionSpec_of_selectedBoundary
    (n C : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hVOutside : N.w ≤ C → ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1))
    (hUOutside : C < N.w → ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (n : ℤ) < N.H (N.w + 1) v) :
    (if N.w ≤ C then weightedTerminalColumns n N
      else weightedTerminalRows n N) = Node.weightedRegionSpec n N := by
  by_cases hw : N.w ≤ C
  · have hVbound :=
      weightedVfloor_bound_of_topOutside n N hp hI (hVOutside hw)
    have hV : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
          (N.H u v ≤ (n : ℤ) ↔ v ≤ (N.Vfloor n u).toNat) := by
      intro u hu v hv
      exact weightedVfloor_iff_of_OffInv_BoxAt' n N u hu hp hI hBox' v hv
    have hColumns :=
      weightedTerminalColumns_eq_regionSpec_of_Vfloor n N hV hVbound
    simp [hw, hColumns]
  · have hUbound :=
      weightedUfloor_bound_of_rightOutside n N hq hI (hUOutside (by omega))
    have hU : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
          (N.H u v ≤ (n : ℤ) ↔ u ≤ (N.Ufloor n v).toNat) := by
      intro v hv u hu
      exact weightedUfloor_iff_of_OffInv_BoxAt n N v hv hq hI hBox u hu
    have hRows :=
      weightedTerminalRows_eq_regionSpec_of_Ufloor n N hU hUbound
    simp [hw, hRows]

/--
The smaller-axis fallback likewise needs only the boundary for its selected
orientation.
-/
theorem weightedFallback_eq_regionSpec_of_selectedBoundary
    (n : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hVOutside : N.w ≤ N.h → ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1))
    (hUOutside : N.h < N.w → ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (n : ℤ) < N.H (N.w + 1) v) :
    weightedFallback n N = Node.weightedRegionSpec n N := by
  by_cases hw : N.w ≤ N.h
  · have hVbound :=
      weightedVfloor_bound_of_topOutside n N hp hI (hVOutside hw)
    have hV : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
          (N.H u v ≤ (n : ℤ) ↔ v ≤ (N.Vfloor n u).toNat) := by
      intro u hu v hv
      exact weightedVfloor_iff_of_OffInv_BoxAt' n N u hu hp hI hBox' v hv
    have hColumns :=
      weightedTerminalColumns_eq_regionSpec_of_Vfloor n N hV hVbound
    simp [weightedFallback, hw, hColumns]
  · have hUbound :=
      weightedUfloor_bound_of_rightOutside n N hq hI (hUOutside (by omega))
    have hU : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
          (N.H u v ≤ (n : ℤ) ↔ u ≤ (N.Ufloor n v).toNat) := by
      intro v hv u hu
      exact weightedUfloor_iff_of_OffInv_BoxAt n N v hv hq hI hBox u hu
    have hRows :=
      weightedTerminalRows_eq_regionSpec_of_Ufloor n N hU hUbound
    simp [weightedFallback, hw, hRows]

/-- Integer-to-natural conversion preserves order. -/
private theorem weightedRun_toNat_mono {a b : ℤ} (h : a ≤ b) :
    a.toNat ≤ b.toNat := by
  omega

/--
The two corner exclusions bound every vertical and horizontal floor cutoff.
Antitonicity of Vfloor and Ufloor propagates the first-column and first-row
bounds across the entire rectangle.
-/
theorem weightedRun_floorBounds_of_outsideCorners
    (n : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N) (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hTopCorner : (n : ℤ) < N.H 1 N.h)
    (hRightCorner : (n : ℤ) < N.H N.w 1) :
    (∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (N.Vfloor n u).toNat ≤ N.h) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (N.Ufloor n v).toNat ≤ N.w) := by
  have hV1 : (N.Vfloor n 1).toNat < N.h := by
    by_contra hbad
    have hcut : N.h ≤ (N.Vfloor n 1).toNat := by omega
    have hUnder := weightedVfloor_cutoff_implies_under n N 1 N.h
      (by omega) (by omega) hp hI hcut
    exact (not_le_of_gt hTopCorner) hUnder
  have hU1 : (N.Ufloor n 1).toNat < N.w := by
    by_contra hbad
    have hcut : N.w ≤ (N.Ufloor n 1).toNat := by omega
    have hUnder := weightedUfloor_cutoff_implies_under n N N.w 1
      (by omega) (by omega) hq hI hcut
    exact (not_le_of_gt hRightCorner) hUnder
  constructor
  · intro u hu
    have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
    have huw : u ≤ N.w := (Finset.mem_Icc.mp hu).2
    have hmono := weightedVfloor_antitone_of_OffInv_BoxAt
      n N 1 u (by omega) huw (by omega) hp hI hBox
    exact (weightedRun_toNat_mono hmono).trans hV1.le
  · intro v hv
    have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
    have hvh : v ≤ N.h := (Finset.mem_Icc.mp hv).2
    have hmono := weightedUfloor_antitone_of_OffInv_BoxAt'
      n N 1 v (by omega) hvh (by omega) hq hI hBox'
    exact (weightedRun_toNat_mono hmono).trans hU1.le

/-- The first-column corner exclusion bounds all Vfloor cutoffs. -/
theorem weightedVfloor_bound_of_topCorner
    (n : ℕ) (N : Node) (hp : 0 < N.F.p)
    (hI : OffInv n N) (hBox : BoxAt n N)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hTopCorner : (n : ℤ) < N.H 1 N.h) :
    ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (N.Vfloor n u).toNat ≤ N.h := by
  have hV1 : (N.Vfloor n 1).toNat < N.h := by
    by_contra hbad
    have hcut : N.h ≤ (N.Vfloor n 1).toNat := by omega
    have hUnder := weightedVfloor_cutoff_implies_under n N 1 N.h
      (by omega) (by omega) hp hI hcut
    exact (not_le_of_gt hTopCorner) hUnder
  intro u hu
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have huw : u ≤ N.w := (Finset.mem_Icc.mp hu).2
  have hmono := weightedVfloor_antitone_of_OffInv_BoxAt
    n N 1 u (by omega) huw hu1 hp hI hBox
  exact (weightedRun_toNat_mono hmono).trans hV1.le

/-- The first-row corner exclusion bounds all Ufloor cutoffs. -/
theorem weightedUfloor_bound_of_rightCorner
    (n : ℕ) (N : Node) (hq : 0 < N.F.q)
    (hI : OffInv n N) (hBox' : BoxAt' n N)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hRightCorner : (n : ℤ) < N.H N.w 1) :
    ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (N.Ufloor n v).toNat ≤ N.w := by
  have hU1 : (N.Ufloor n 1).toNat < N.w := by
    by_contra hbad
    have hcut : N.w ≤ (N.Ufloor n 1).toNat := by omega
    have hUnder := weightedUfloor_cutoff_implies_under n N N.w 1
      (by omega) (by omega) hq hI hcut
    exact (not_le_of_gt hRightCorner) hUnder
  intro v hv
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have hvh : v ≤ N.h := (Finset.mem_Icc.mp hv).2
  have hmono := weightedUfloor_antitone_of_OffInv_BoxAt'
    n N 1 v (by omega) hvh hv1 hq hI hBox'
  exact (weightedRun_toNat_mono hmono).trans hU1.le

/--
The terminal formula is exact from the two corner exclusions.  The
spine/branch geometry supplies precisely these corner facts; no full-edge
strict inequality is needed.
-/
theorem weightedTerminalChoice_eq_regionSpec_of_selectedCorners
    (n C : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hTopCorner : N.w ≤ C → (n : ℤ) < N.H 1 N.h)
    (hRightCorner : C < N.w → (n : ℤ) < N.H N.w 1) :
    (if N.w ≤ C then weightedTerminalColumns n N
      else weightedTerminalRows n N) = Node.weightedRegionSpec n N := by
  by_cases hwidth : N.w ≤ C
  · have hVbound :=
      weightedVfloor_bound_of_topCorner n N hp hI hBox hw hh
        (hTopCorner hwidth)
    have hV : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
          (N.H u v ≤ (n : ℤ) ↔ v ≤ (N.Vfloor n u).toNat) := by
      intro u hu v hv
      exact weightedVfloor_iff_of_OffInv_BoxAt' n N u hu hp hI hBox' v hv
    have hColumns :=
      weightedTerminalColumns_eq_regionSpec_of_Vfloor n N hV hVbound
    simp [hwidth, hColumns]
  · have hUbound :=
      weightedUfloor_bound_of_rightCorner n N hq hI hBox' hw hh
        (hRightCorner (by omega))
    have hU : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
          (N.H u v ≤ (n : ℤ) ↔ u ≤ (N.Ufloor n v).toNat) := by
      intro v hv u hu
      exact weightedUfloor_iff_of_OffInv_BoxAt n N v hv hq hI hBox u hu
    have hRows :=
      weightedTerminalRows_eq_regionSpec_of_Ufloor n N hU hUbound
    simp [hwidth, hRows]

/-- The smaller-axis fallback is likewise exact from corner exclusions. -/
theorem weightedFallback_eq_regionSpec_of_selectedCorners
    (n : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hTopCorner : N.w ≤ N.h → (n : ℤ) < N.H 1 N.h)
    (hRightCorner : N.h < N.w → (n : ℤ) < N.H N.w 1) :
    weightedFallback n N = Node.weightedRegionSpec n N := by
  by_cases hwidth : N.w ≤ N.h
  · have hVbound :=
      weightedVfloor_bound_of_topCorner n N hp hI hBox hw hh
        (hTopCorner hwidth)
    have hV : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
          (N.H u v ≤ (n : ℤ) ↔ v ≤ (N.Vfloor n u).toNat) := by
      intro u hu v hv
      exact weightedVfloor_iff_of_OffInv_BoxAt' n N u hu hp hI hBox' v hv
    have hColumns :=
      weightedTerminalColumns_eq_regionSpec_of_Vfloor n N hV hVbound
    simp [weightedFallback, hwidth, hColumns]
  · have hUbound :=
      weightedUfloor_bound_of_rightCorner n N hq hI hBox' hw hh
        (hRightCorner (by omega))
    have hU : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
          (N.H u v ≤ (n : ℤ) ↔ u ≤ (N.Ufloor n v).toNat) := by
      intro v hv u hu
      exact weightedUfloor_iff_of_OffInv_BoxAt n N v hv hq hI hBox u hu
    have hRows :=
      weightedTerminalRows_eq_regionSpec_of_Ufloor n N hU hUbound
    simp [weightedFallback, hwidth, hRows]


/--
Terminal exactness with independently chosen corner or full-edge evidence.
The top side is used for column sums and the right side for row sums.
-/
theorem weightedTerminalChoice_eq_regionSpec_of_mixedBoundaries
    (n C : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hTop :
      ((n : ℤ) < N.H 1 N.h) ∨
      (∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (n : ℤ) < N.H u (N.h + 1)))
    (hRight :
      ((n : ℤ) < N.H N.w 1) ∨
      (∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (n : ℤ) < N.H (N.w + 1) v)) :
    (if N.w ≤ C then weightedTerminalColumns n N
      else weightedTerminalRows n N) = Node.weightedRegionSpec n N := by
  have hVbound :
      ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (N.Vfloor n u).toNat ≤ N.h := by
    rcases hTop with hCorner | hOutside
    · exact weightedVfloor_bound_of_topCorner n N hp hI hBox hw hh hCorner
    · exact weightedVfloor_bound_of_topOutside n N hp hI hOutside
  have hUbound :
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (N.Ufloor n v).toNat ≤ N.w := by
    rcases hRight with hCorner | hOutside
    · exact weightedUfloor_bound_of_rightCorner n N hq hI hBox' hw hh hCorner
    · exact weightedUfloor_bound_of_rightOutside n N hq hI hOutside
  have hV : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (N.H u v ≤ (n : ℤ) ↔ v ≤ (N.Vfloor n u).toNat) := by
    intro u hu v hv
    exact weightedVfloor_iff_of_OffInv_BoxAt' n N u hu hp hI hBox' v hv
  have hU : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (N.H u v ≤ (n : ℤ) ↔ u ≤ (N.Ufloor n v).toNat) := by
    intro v hv u hu
    exact weightedUfloor_iff_of_OffInv_BoxAt n N v hv hq hI hBox u hu
  have hColumns := weightedTerminalColumns_eq_regionSpec_of_Vfloor n N hV hVbound
  have hRows := weightedTerminalRows_eq_regionSpec_of_Ufloor n N hU hUbound
  split_ifs
  · exact hColumns
  · exact hRows

/-- Fallback exactness with independently chosen corner or full-edge evidence. -/
theorem weightedFallback_eq_regionSpec_of_mixedBoundaries
    (n : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hTop :
      ((n : ℤ) < N.H 1 N.h) ∨
      (∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (n : ℤ) < N.H u (N.h + 1)))
    (hRight :
      ((n : ℤ) < N.H N.w 1) ∨
      (∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (n : ℤ) < N.H (N.w + 1) v)) :
    weightedFallback n N = Node.weightedRegionSpec n N := by
  have hVbound :
      ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (N.Vfloor n u).toNat ≤ N.h := by
    rcases hTop with hCorner | hOutside
    · exact weightedVfloor_bound_of_topCorner n N hp hI hBox hw hh hCorner
    · exact weightedVfloor_bound_of_topOutside n N hp hI hOutside
  have hUbound :
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (N.Ufloor n v).toNat ≤ N.w := by
    rcases hRight with hCorner | hOutside
    · exact weightedUfloor_bound_of_rightCorner n N hq hI hBox' hw hh hCorner
    · exact weightedUfloor_bound_of_rightOutside n N hq hI hOutside
  have hV : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (N.H u v ≤ (n : ℤ) ↔ v ≤ (N.Vfloor n u).toNat) := by
    intro u hu v hv
    exact weightedVfloor_iff_of_OffInv_BoxAt' n N u hu hp hI hBox' v hv
  have hU : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (N.H u v ≤ (n : ℤ) ↔ u ≤ (N.Ufloor n v).toNat) := by
    intro v hv u hu
    exact weightedUfloor_iff_of_OffInv_BoxAt n N v hv hq hI hBox u hu
  have hColumns := weightedTerminalColumns_eq_regionSpec_of_Vfloor n N hV hVbound
  have hRows := weightedTerminalRows_eq_regionSpec_of_Ufloor n N hU hUbound
  unfold weightedFallback
  split_ifs
  · exact hColumns
  · exact hRows


/--
A nonempty outcome of `step` forces the post-strip node to have both
dimensions positive. This extracts the two early empty checks from `step`.
-/
private theorem weightedRun_postStrip_pos_of_nonempty_step
    {n C : ℕ} {N : Node}
    (hN : WeightedRunInvariant n N)
    {o : Outcome}
    (hstep : step n C N = o)
    (hnotEmpty : ∀ k, o ≠ .leaf .empty k) :
    0 < (postStrip n N).w ∧ 0 < (postStrip n N).h := by
  have hNne : ¬ (N.w = 0 ∨ N.h = 0) := by
    rintro (hw | hh)
    · exact (Nat.ne_of_gt hN.hw) hw
    · exact (Nat.ne_of_gt hN.hh) hh
  have hStripNe : (strip1 n N).h ≠ 0 := by
    intro hs
    have hEq : step n C N = Outcome.leaf LeafKind.empty 1 := by
      simp [step, hNne, hs]
    exact hnotEmpty 1 (hstep.symm.trans hEq)
  have hPostNe :
      ¬ ((postStrip n N).w = 0 ∨ (postStrip n N).h = 0) := by
    intro hp
    have hEq : step n C N = Outcome.leaf LeafKind.empty 2 := by
      simp [step, hNne, hStripNe, hp]
    exact hnotEmpty 2 (hstep.symm.trans hEq)
  have hW : (postStrip n N).w ≠ 0 := by
    intro hw
    exact hPostNe (Or.inl hw)
  have hH : (postStrip n N).h ≠ 0 := by
    intro hh
    exact hPostNe (Or.inr hh)
  exact ⟨Nat.pos_of_ne_zero hW, Nat.pos_of_ne_zero hH⟩

/-- If `step` stops at its empty leaf, its post-strip region is empty. -/
private theorem weightedRegionSpec_postStrip_zero_of_empty_step
    (n C : ℕ) (N : Node)
    (hN : WeightedRunInvariant n N)
    (hstep : ∃ k, step n C N = .leaf .empty k) :
    Node.weightedRegionSpec n (postStrip n N) = 0 := by
  rcases hstep with ⟨k, hstep⟩
  have hNne : ¬ (N.w = 0 ∨ N.h = 0) := by
    rintro (hw | hh)
    · exact (Nat.ne_of_gt hN.hw) hw
    · exact (Nat.ne_of_gt hN.hh) hh
  have hstep' : step n C N = .leaf .empty k := hstep
  simp only [step, hNne, ↓reduceIte] at hstep'
  by_cases hs : (strip1 n N).h = 0
  · have hpost : (postStrip n N).h = 0 := by
      change (strip2 n (strip1 n N)).h = 0
      unfold strip2
      split_ifs <;> simp [hs]
    exact weightedRegionSpec_zero_of_height_zero n (postStrip n N) hpost
  · by_cases hp : (postStrip n N).w = 0 ∨ (postStrip n N).h = 0
    · rcases hp with hw | hh
      · exact weightedRegionSpec_zero_of_width_zero n (postStrip n N) hw
      · exact weightedRegionSpec_zero_of_height_zero n (postStrip n N) hh
    · unfold stepCore at hstep'
      dsimp only at hstep'
      split_ifs at hstep' <;> cases hstep'

/--
The polygon used by weightedRun is exactly the polygon parameterized by the
two adjacent Vfloor cutoffs and the raw tangent split coordinate.
-/
theorem weightedBranchPolygon_eq_of_coordinates
    (n : ℕ) (P : Node) (u4 v4 v5 : ℕ)
    (hu4raw : u4 + P.c1 = P.u4Raw n)
    (hV4 : (P.Vfloor n u4).toNat = v4)
    (hV5 : (P.Vfloor n (u4 + 1)).toNat = v5) :
    weightedBranchPolygon n P =
      weightedPolygonN n P (polygonNMoments u4 v4 (u4 + 1) v5) := by
  have hu4_cast :
      (P.u4Raw n : ℤ) - (P.c1 : ℤ) = (u4 : ℤ) := by
    omega
  have hu4 :
      ((P.u4Raw n : ℤ) - (P.c1 : ℤ)).toNat = u4 := by
    rw [hu4_cast]
    simp
  simp [weightedBranchPolygon, hu4, hV4, hV5]

/--
Translate an explicit geometric branch partition into the exact equation
used by the recursive evaluator. The child equalities are the branch
coordinates selected by stepCore.
-/
theorem weightedRunBranchEquation_of_geometricPartition
    (n : ℕ) (P L R : Node) (u4 v4 v5 : ℕ)
    (hu4raw : u4 + P.c1 = P.u4Raw n)
    (hV4 : (P.Vfloor n u4).toNat = v4)
    (hV5 : (P.Vfloor n (u4 + 1)).toNat = v5)
    (hL : L = P.child1 u4 (u4 + v4))
    (hR : R = P.child2 (u4 + 1 + v5) v5)
    (hGeom :
      Node.weightedRegionSpec n P =
        weightedPolygonN n P (polygonNMoments u4 v4 (u4 + 1) v5) +
          Node.weightedRegionSpec n (P.child1 u4 (u4 + v4)) +
          Node.weightedRegionSpec n (P.child2 (u4 + 1 + v5) v5)) :
    Node.weightedRegionSpec n P =
      weightedBranchPolygon n P +
        Node.weightedRegionSpec n L +
        Node.weightedRegionSpec n R := by
  rw [weightedBranchPolygon_eq_of_coordinates n P u4 v4 v5 hu4raw hV4 hV5,
    hL, hR]
  exact hGeom

/--
When the evaluator takes a branch, its two children are determined by the
split coordinates used in the branch polygon. This lemma extracts those
child equalities from the actual control-flow equation for `step`.
-/
theorem step_branch_children_of_coordinates
    (n C : ℕ) (N L R : Node) (k u4 v4 v5 : ℕ)
    (hstep : step n C N = .branch k L R)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5) :
    L = (postStrip n N).child1 u4 (u4 + v4) ∧
      R = (postStrip n N).child2 (u4 + 1 + v5) v5 := by
  have hN0 : ¬ (N.w = 0 ∨ N.h = 0) := by
    intro h
    simp [step, h] at hstep
  have hS0 : (strip1 n N).h ≠ 0 := by
    intro h
    simp [step, hN0, h] at hstep
  have hP0 : ¬ ((postStrip n N).w = 0 ∨ (postStrip n N).h = 0) := by
    intro h
    simp [step, hN0, hS0, h] at hstep
  have hcore :
      stepCore n C (postStrip n N) = .branch k L R := by
    simpa [step, hN0, hS0, hP0] using hstep
  have hu4_cast :
      ((postStrip n N).u4Raw n : ℤ) -
          ((postStrip n N).c1 : ℤ) = (u4 : ℤ) := by
    omega
  have hu4_nat :
      (((postStrip n N).u4Raw n : ℤ) -
          ((postStrip n N).c1 : ℤ)).toNat = u4 := by
    rw [hu4_cast]
    simp
  unfold stepCore at hcore
  dsimp only at hcore
  split_ifs at hcore <;> first | (cases hcore; done) | skip
  cases hcore
  constructor <;> simp [Node.child1, Node.child2, hu4_nat, hV4, hV5]

/--
For a valid tangent split, branch coverage propagates all four boundary
exclusions to the recursive children.  This is the bridge from the
geometric partition at a parent to the top/right edge hypotheses consumed
by terminal and fallback certificates at its children.

The strict drop `v5 < v4` is deliberately an explicit hypothesis: it is
needed to exclude the entire right edge of the left child, not merely its
first point.
-/
theorem weightedRunBranch_childBoundaries_of_shiftedTangent
    (n : ℕ) (P : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ P.h)
    (hu7w : u4 + 1 + v5 ≤ P.w)
    (hu4raw : u4 + P.c1 = P.u4Raw n)
    (hV5 : (P.Vfloor n (u4 + 1)).toNat = v5)
    (hv5ltv4 : v5 < v4)
    (hp : 0 < P.F.p) (hI : OffInv n P)
    (hBox : BoxAt n P) (hBox' : BoxAt' n P)
    (hTopBase : (n : ℤ) < P.H 1 P.h)
    (hRightBase : (n : ℤ) < P.H P.w 1) :
    (∀ v ∈ Finset.Icc (1 : ℕ) (P.child1 u4 (u4 + v4)).h,
      (n : ℤ) <
        (P.child1 u4 (u4 + v4)).H
          ((P.child1 u4 (u4 + v4)).w + 1) v) ∧
    (∀ u ∈ Finset.Icc (1 : ℕ) (P.child1 u4 (u4 + v4)).w,
      (n : ℤ) <
        (P.child1 u4 (u4 + v4)).H u
          ((P.child1 u4 (u4 + v4)).h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ) (P.child2 (u4 + 1 + v5) v5).h,
      (n : ℤ) <
        (P.child2 (u4 + 1 + v5) v5).H
          ((P.child2 (u4 + 1 + v5) v5).w + 1) v) ∧
    (∀ u ∈ Finset.Icc (1 : ℕ) (P.child2 (u4 + 1 + v5) v5).w,
      (n : ℤ) <
        (P.child2 (u4 + 1 + v5) v5).H u
          ((P.child2 (u4 + 1 + v5) v5).h + 1)) := by
  have hCover :=
    weightedBranchCover_of_shifted_tangent n P u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w hu4raw hV5 hp hI hBox hBox'
      hTopBase hRightBase
  have hBoundaries :=
    weightedChild_floorBoundary_of_branchCover n P u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w hv5ltv4 hp hI hBox' hV5 hCover
  exact ⟨hBoundaries.1, hBoundaries.2.1,
    hBoundaries.2.2.1, hBoundaries.2.2.2⟩

/--
The boundary package above directly supplies the orientation-sensitive
hypotheses used by the terminal and fallback exactness lemmas.
-/
theorem weightedRunBranch_childSelectedBoundaries
    (n C : ℕ) (P : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ P.h)
    (hu7w : u4 + 1 + v5 ≤ P.w)
    (hu4raw : u4 + P.c1 = P.u4Raw n)
    (hV5 : (P.Vfloor n (u4 + 1)).toNat = v5)
    (hv5ltv4 : v5 < v4)
    (hp : 0 < P.F.p) (hI : OffInv n P)
    (hBox : BoxAt n P) (hBox' : BoxAt' n P)
    (hTopBase : (n : ℤ) < P.H 1 P.h)
    (hRightBase : (n : ℤ) < P.H P.w 1) :
    ((P.child1 u4 (u4 + v4)).w ≤ C →
      ∀ u ∈ Finset.Icc (1 : ℕ) (P.child1 u4 (u4 + v4)).w,
        (n : ℤ) <
          (P.child1 u4 (u4 + v4)).H u
            ((P.child1 u4 (u4 + v4)).h + 1)) ∧
    (C < (P.child1 u4 (u4 + v4)).w →
      ∀ v ∈ Finset.Icc (1 : ℕ) (P.child1 u4 (u4 + v4)).h,
        (n : ℤ) <
          (P.child1 u4 (u4 + v4)).H
            ((P.child1 u4 (u4 + v4)).w + 1) v) ∧
    ((P.child1 u4 (u4 + v4)).w ≤ (P.child1 u4 (u4 + v4)).h →
      ∀ u ∈ Finset.Icc (1 : ℕ) (P.child1 u4 (u4 + v4)).w,
        (n : ℤ) <
          (P.child1 u4 (u4 + v4)).H u
            ((P.child1 u4 (u4 + v4)).h + 1)) ∧
    ((P.child1 u4 (u4 + v4)).h < (P.child1 u4 (u4 + v4)).w →
      ∀ v ∈ Finset.Icc (1 : ℕ) (P.child1 u4 (u4 + v4)).h,
        (n : ℤ) <
          (P.child1 u4 (u4 + v4)).H
            ((P.child1 u4 (u4 + v4)).w + 1) v) ∧
    ((P.child2 (u4 + 1 + v5) v5).w ≤ C →
      ∀ u ∈ Finset.Icc (1 : ℕ) (P.child2 (u4 + 1 + v5) v5).w,
        (n : ℤ) <
          (P.child2 (u4 + 1 + v5) v5).H u
            ((P.child2 (u4 + 1 + v5) v5).h + 1)) ∧
    (C < (P.child2 (u4 + 1 + v5) v5).w →
      ∀ v ∈ Finset.Icc (1 : ℕ) (P.child2 (u4 + 1 + v5) v5).h,
        (n : ℤ) <
          (P.child2 (u4 + 1 + v5) v5).H
            ((P.child2 (u4 + 1 + v5) v5).w + 1) v) ∧
    ((P.child2 (u4 + 1 + v5) v5).w ≤ (P.child2 (u4 + 1 + v5) v5).h →
      ∀ u ∈ Finset.Icc (1 : ℕ) (P.child2 (u4 + 1 + v5) v5).w,
        (n : ℤ) <
          (P.child2 (u4 + 1 + v5) v5).H u
            ((P.child2 (u4 + 1 + v5) v5).h + 1)) ∧
    ((P.child2 (u4 + 1 + v5) v5).h < (P.child2 (u4 + 1 + v5) v5).w →
      ∀ v ∈ Finset.Icc (1 : ℕ) (P.child2 (u4 + 1 + v5) v5).h,
        (n : ℤ) <
          (P.child2 (u4 + 1 + v5) v5).H
            ((P.child2 (u4 + 1 + v5) v5).w + 1) v) := by
  obtain ⟨hLright, hLtop, hRright, hRtop⟩ :=
    weightedRunBranch_childBoundaries_of_shiftedTangent n P u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w hu4raw hV5 hv5ltv4
      hp hI hBox hBox' hTopBase hRightBase
  exact ⟨fun _ => hLtop, fun _ => hLright,
    fun _ => hLtop, fun _ => hLright,
    fun _ => hRtop, fun _ => hRright,
    fun _ => hRtop, fun _ => hRright⟩

/-- Hyperbola values shift one row when the first row is removed. -/
private theorem weightedRun_strip1_H_shift
    (n : ℕ) (N : Node) (u v : ℕ)
    (hrow : N.H N.w 1 ≤ (n : ℤ)) :
    (strip1 n N).H u v = N.H u (v + 1) := by
  unfold strip1
  rw [if_pos hrow]
  simp [Node.H, Node.tt, Node.ss]
  ring

/-- Hyperbola values shift one column when the first column is removed. -/
private theorem weightedRun_strip2_H_shift
    (n : ℕ) (N : Node) (u v : ℕ)
    (hcol : N.H 1 N.h ≤ (n : ℤ)) :
    (strip2 n N).H u v = N.H (u + 1) v := by
  unfold strip2
  rw [if_pos hcol]
  simp [Node.H, Node.tt, Node.ss]
  ring

/-- The complete excluded top edge survives the first-row strip. -/
private theorem weightedRun_topOutside_strip1
    (n : ℕ) (N : Node) (hh : 0 < N.h)
    (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1)) :
    ∀ u ∈ Finset.Icc (1 : ℕ) (strip1 n N).w,
      (n : ℤ) < (strip1 n N).H u ((strip1 n N).h + 1) := by
  by_cases hrow : N.H N.w 1 ≤ (n : ℤ)
  · have hwidth : (strip1 n N).w = N.w := by simp [strip1, hrow]
    have hheight : (strip1 n N).h = N.h - 1 := by simp [strip1, hrow]
    have harg : (strip1 n N).h + 1 + 1 = N.h + 1 := by
      rw [hheight]
      omega
    intro u hu
    have hu' : u ∈ Finset.Icc (1 : ℕ) N.w := by
      simpa [hwidth] using hu
    rw [weightedRun_strip1_H_shift n N u ((strip1 n N).h + 1) hrow,
      harg]
    exact hTop u hu'
  · have hEq : strip1 n N = N := by simp [strip1, hrow]
    simpa [hEq] using hTop

/-- The complete excluded right edge survives the first-row strip. -/
private theorem weightedRun_rightOutside_strip1
    (n : ℕ) (N : Node) (hh : 0 < N.h)
    (hRight : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (n : ℤ) < N.H (N.w + 1) v) :
    ∀ v ∈ Finset.Icc (1 : ℕ) (strip1 n N).h,
      (n : ℤ) < (strip1 n N).H ((strip1 n N).w + 1) v := by
  by_cases hrow : N.H N.w 1 ≤ (n : ℤ)
  · have hwidth : (strip1 n N).w = N.w := by simp [strip1, hrow]
    have hheight : (strip1 n N).h = N.h - 1 := by simp [strip1, hrow]
    intro v hv
    have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
    have hvh : v ≤ N.h - 1 := by
      simpa [hheight] using (Finset.mem_Icc.mp hv).2
    have hv' : v + 1 ∈ Finset.Icc (1 : ℕ) N.h :=
      Finset.mem_Icc.mpr ⟨by omega, by omega⟩
    have hshift :
        (strip1 n N).H ((strip1 n N).w + 1) v =
          N.H (N.w + 1) (v + 1) := by
      rw [weightedRun_strip1_H_shift n N ((strip1 n N).w + 1) v hrow,
        hwidth]
    rw [hshift]
    exact hRight (v + 1) hv'
  · have hEq : strip1 n N = N := by simp [strip1, hrow]
    simpa [hEq] using hRight

/-- The complete excluded top edge survives the first-column strip. -/
private theorem weightedRun_topOutside_strip2
    (n : ℕ) (N : Node) (hw : 0 < N.w)
    (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1)) :
    ∀ u ∈ Finset.Icc (1 : ℕ) (strip2 n N).w,
      (n : ℤ) < (strip2 n N).H u ((strip2 n N).h + 1) := by
  by_cases hcol : N.H 1 N.h ≤ (n : ℤ)
  · have hwidth : (strip2 n N).w = N.w - 1 := by simp [strip2, hcol]
    have hheight : (strip2 n N).h = N.h := by simp [strip2, hcol]
    intro u hu
    have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
    have huw : u ≤ N.w - 1 := by
      simpa [hwidth] using (Finset.mem_Icc.mp hu).2
    have hu' : u + 1 ∈ Finset.Icc (1 : ℕ) N.w :=
      Finset.mem_Icc.mpr ⟨by omega, by omega⟩
    rw [weightedRun_strip2_H_shift n N u ((strip2 n N).h + 1) hcol,
      hheight]
    exact hTop (u + 1) hu'
  · have hEq : strip2 n N = N := by simp [strip2, hcol]
    simpa [hEq] using hTop

/-- The complete excluded right edge survives the first-column strip. -/
private theorem weightedRun_rightOutside_strip2
    (n : ℕ) (N : Node) (hw : 0 < N.w)
    (hRight : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (n : ℤ) < N.H (N.w + 1) v) :
    ∀ v ∈ Finset.Icc (1 : ℕ) (strip2 n N).h,
      (n : ℤ) < (strip2 n N).H ((strip2 n N).w + 1) v := by
  by_cases hcol : N.H 1 N.h ≤ (n : ℤ)
  · have hwidth : (strip2 n N).w = N.w - 1 := by simp [strip2, hcol]
    have hheight : (strip2 n N).h = N.h := by simp [strip2, hcol]
    have harg : (strip2 n N).w + 1 + 1 = N.w + 1 := by
      rw [hwidth]
      omega
    intro v hv
    have hv' : v ∈ Finset.Icc (1 : ℕ) N.h := by
      simpa [hheight] using hv
    rw [weightedRun_strip2_H_shift n N ((strip2 n N).w + 1) v hcol,
      harg]
    exact hRight v hv'
  · have hEq : strip2 n N = N := by simp [strip2, hcol]
    simpa [hEq] using hRight

/--
Both complete outside edges are preserved by the two initial strips.
The positivity hypotheses ensure the shifted intervals are genuine
subintervals of the original node.
-/
theorem weightedRun_outsideEdges_postStrip
    (n : ℕ) (N : Node)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1))
    (hRight : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (n : ℤ) < N.H (N.w + 1) v) :
    (∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n N).w,
      (n : ℤ) < (postStrip n N).H u ((postStrip n N).h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ) (postStrip n N).h,
      (n : ℤ) < (postStrip n N).H ((postStrip n N).w + 1) v) := by
  have hTop1 := weightedRun_topOutside_strip1 n N hh hTop
  have hRight1 := weightedRun_rightOutside_strip1 n N hh hRight
  have hw1 : 0 < (strip1 n N).w := by
    unfold strip1
    split_ifs <;> simpa using hw
  have hTop2 := weightedRun_topOutside_strip2 n (strip1 n N) hw1 hTop1
  have hRight2 := weightedRun_rightOutside_strip2 n (strip1 n N) hw1 hRight1
  exact ⟨by simpa [postStrip] using hTop2,
    by simpa [postStrip] using hRight2⟩

/-- Transport a full top edge through the two initial strips. -/
private theorem weightedRun_topOutside_postStrip
    (n : ℕ) (N : Node) (hw : 0 < N.w) (hh : 0 < N.h)
    (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1)) :
    ∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n N).w,
      (n : ℤ) < (postStrip n N).H u ((postStrip n N).h + 1) := by
  have hTop1 := weightedRun_topOutside_strip1 n N hh hTop
  have hw1 : 0 < (strip1 n N).w := by
    unfold strip1
    split_ifs <;> simpa using hw
  have hTop2 :=
    weightedRun_topOutside_strip2 n (strip1 n N) hw1 hTop1
  simpa [postStrip] using hTop2

/--
A full outside column at the last interior coordinate blocks the first-row
strip and hence gives the post-strip inside bottom-right corner.  A possible
column strip shifts the new right corner back to that old last column.
-/
private theorem weightedRun_rightCorner_postStrip_of_rightmostColumn
    (n : ℕ) (N : Node) (hw : 0 < N.w) (hh : 0 < N.h)
    (hColumn : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (n : ℤ) < N.H N.w v) :
    (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
  have hRight1 : (n : ℤ) < N.H N.w 1 :=
    hColumn 1 (Finset.mem_Icc.mpr ⟨by omega, by omega⟩)
  have hNoRow : ¬ N.H N.w 1 ≤ (n : ℤ) :=
    not_le_of_gt hRight1
  have hStrip1 : strip1 n N = N := by
    simp [strip1, hNoRow]
  by_cases hColumnStrip : N.H 1 N.h ≤ (n : ℤ)
  · have hWidth : (strip2 n N).w = N.w - 1 := by
      simp [strip2, hColumnStrip]
    have hRightMap :
        (strip2 n N).H (strip2 n N).w 1 = N.H N.w 1 := by
      rw [weightedRun_strip2_H_shift n N (strip2 n N).w 1 hColumnStrip,
        hWidth]
      rw [Nat.sub_add_cancel (by omega : 1 ≤ N.w)]
    have hPost : postStrip n N = strip2 n N := by
      simp [postStrip, hStrip1]
    rw [hPost, hRightMap]
    exact hRight1
  · have hPost : postStrip n N = N := by
      simp [postStrip, hStrip1, strip2, hColumnStrip]
    rw [hPost]
    exact hRight1


/--
Apply the parent branch-cover boundary theorem, then transport those four
child boundaries through each child's own initial strips. This yields
the exact edge conditions used by the recursive leaf certificates.
-/
theorem weightedRunBranch_postStripChildBoundaries_of_shiftedTangent
    (n : ℕ) (P : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 < P.h)
    (hu7w : u4 + 1 + v5 < P.w)
    (hu4raw : u4 + P.c1 = P.u4Raw n)
    (hV5 : (P.Vfloor n (u4 + 1)).toNat = v5)
    (hv5ltv4 : v5 < v4)
    (hp : 0 < P.F.p) (hI : OffInv n P)
    (hBox : BoxAt n P) (hBox' : BoxAt' n P)
    (hTopBase : (n : ℤ) < P.H 1 P.h)
    (hRightBase : (n : ℤ) < P.H P.w 1) :
    (∀ u ∈ Finset.Icc (1 : ℕ)
        (postStrip n (P.child1 u4 (u4 + v4))).w,
      (n : ℤ) <
        (postStrip n (P.child1 u4 (u4 + v4))).H u
          ((postStrip n (P.child1 u4 (u4 + v4))).h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ)
        (postStrip n (P.child1 u4 (u4 + v4))).h,
      (n : ℤ) <
        (postStrip n (P.child1 u4 (u4 + v4))).H
          ((postStrip n (P.child1 u4 (u4 + v4))).w + 1) v) ∧
    (∀ u ∈ Finset.Icc (1 : ℕ)
        (postStrip n (P.child2 (u4 + 1 + v5) v5)).w,
      (n : ℤ) <
        (postStrip n (P.child2 (u4 + 1 + v5) v5)).H u
          ((postStrip n (P.child2 (u4 + 1 + v5) v5)).h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ)
        (postStrip n (P.child2 (u4 + 1 + v5) v5)).h,
      (n : ℤ) <
        (postStrip n (P.child2 (u4 + 1 + v5) v5)).H
          ((postStrip n (P.child2 (u4 + 1 + v5) v5)).w + 1) v) := by
  have hChildren :=
    weightedRunBranch_childBoundaries_of_shiftedTangent n P u4 v4 v5
      hu4 hv4 hv5 (le_of_lt hv6h) (le_of_lt hu7w) hu4raw hV5 hv5ltv4
      hp hI hBox hBox' hTopBase hRightBase
  have hLeftPos : 0 < (P.child1 u4 (u4 + v4)).w ∧
      0 < (P.child1 u4 (u4 + v4)).h := by
    simp only [Node.child1]
    omega
  have hRightPos : 0 < (P.child2 (u4 + 1 + v5) v5).w ∧
      0 < (P.child2 (u4 + 1 + v5) v5).h := by
    simp only [Node.child2]
    omega
  have hLeftPost :=
    weightedRun_outsideEdges_postStrip n
      (P.child1 u4 (u4 + v4)) hLeftPos.1 hLeftPos.2
      hChildren.2.1 hChildren.1
  have hRightPost :=
    weightedRun_outsideEdges_postStrip n
      (P.child2 (u4 + 1 + v5) v5) hRightPos.1 hRightPos.2
      hChildren.2.2.2 hChildren.2.2.1
  exact ⟨hLeftPost.1, hLeftPost.2, hRightPost.1, hRightPost.2⟩

/--
An actual evaluator branch forces both split children to be nonempty, hence
the two strict inequalities required to transport their full edge
boundaries through post-stripping.
-/
theorem step_branch_split_strict_dimensions
    (n C : ℕ) (N L R : Node) (k u4 v4 v5 : ℕ)
    (hstep : step n C N = .branch k L R)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5) :
    u4 + v4 < (postStrip n N).h ∧
      u4 + 1 + v5 < (postStrip n N).w := by
  have hChildren :=
    step_branch_children_of_coordinates n C N L R k u4 v4 v5
      hstep hu4raw hV4 hV5
  have hpos := step_branch_pos n C N L R k hstep
  have hLeftHeight : 0 < L.h := hpos.2.1
  rw [hChildren.1] at hLeftHeight
  simp only [Node.child1] at hLeftHeight
  have hRightWidth : 0 < R.w := hpos.2.2.1
  rw [hChildren.2] at hRightWidth
  simp only [Node.child2] at hRightWidth
  constructor <;> omega

/--
The full child-boundary package can be obtained directly from the actual
branch equation: branch nondegeneracy supplies the strict dimension
inequalities, while the tangent/cover theorem supplies the four edges.
-/
theorem weightedRunBranch_postStripChildBoundaries_of_step
    (n C : ℕ) (N L R : Node) (k u4 v4 v5 : ℕ)
    (hstep : step n C N = .branch k L R)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5)
    (hv5ltv4 : v5 < v4)
    (hp : 0 < (postStrip n N).F.p)
    (hI : OffInv n (postStrip n N))
    (hBox : BoxAt n (postStrip n N))
    (hBox' : BoxAt' n (postStrip n N))
    (hTopBase : (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h)
    (hRightBase : (n : ℤ) <
      (postStrip n N).H (postStrip n N).w 1) :
    (∀ u ∈ Finset.Icc (1 : ℕ)
        (postStrip n L).w,
      (n : ℤ) < (postStrip n L).H u ((postStrip n L).h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ)
        (postStrip n L).h,
      (n : ℤ) < (postStrip n L).H ((postStrip n L).w + 1) v) ∧
    (∀ u ∈ Finset.Icc (1 : ℕ)
        (postStrip n R).w,
      (n : ℤ) < (postStrip n R).H u ((postStrip n R).h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ)
        (postStrip n R).h,
      (n : ℤ) < (postStrip n R).H ((postStrip n R).w + 1) v) := by
  have hdim :=
    step_branch_split_strict_dimensions n C N L R k u4 v4 v5
      hstep hu4raw hV4 hV5
  have hChildren :=
    step_branch_children_of_coordinates n C N L R k u4 v4 v5
      hstep hu4raw hV4 hV5
  have hPost :=
    weightedRunBranch_postStripChildBoundaries_of_shiftedTangent
      n (postStrip n N) u4 v4 v5 hu4 hv4 hv5
      hdim.1 hdim.2 hu4raw hV5 hv5ltv4
      (by simpa [postStrip_F] using hp) hI hBox hBox'
      hTopBase hRightBase
  have hL : L = (postStrip n N).child1 u4 (u4 + v4) := hChildren.1
  have hR : R = (postStrip n N).child2 (u4 + 1 + v5) v5 := hChildren.2
  simpa [hL, hR] using hPost

/--
A branch cover gives mixed boundary data for the recursive children without
assuming a strict drop between the adjacent tangent floors. The left child
inherits a full top edge and gets its inside right corner from the last
interior column; the right child inherits both complete outside edges.
-/
theorem weightedRunBranch_postStripMixedChildBoundaries_of_geometry
    (n : ℕ) (P : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 < P.h)
    (hu7w : u4 + 1 + v5 < P.w)
    (hu4raw : u4 + P.c1 = P.u4Raw n)
    (hV4 : (P.Vfloor n u4).toNat = v4)
    (hV5 : (P.Vfloor n (u4 + 1)).toNat = v5)
    (hp : 0 < P.F.p) (hI : OffInv n P)
    (hBox : BoxAt n P) (hBox' : BoxAt' n P)
    (hTopBase : (n : ℤ) < P.H 1 P.h)
    (hRightBase : (n : ℤ) < P.H P.w 1) :
    (∀ u ∈ Finset.Icc (1 : ℕ)
        (postStrip n (P.child1 u4 (u4 + v4))).w,
      (n : ℤ) < (postStrip n (P.child1 u4 (u4 + v4))).H u
        ((postStrip n (P.child1 u4 (u4 + v4))).h + 1)) ∧
    (n : ℤ) <
      (postStrip n (P.child1 u4 (u4 + v4))).H
        (postStrip n (P.child1 u4 (u4 + v4))).w 1 ∧
    (∀ u ∈ Finset.Icc (1 : ℕ)
        (postStrip n (P.child2 (u4 + 1 + v5) v5)).w,
      (n : ℤ) < (postStrip n (P.child2 (u4 + 1 + v5) v5)).H u
        ((postStrip n (P.child2 (u4 + 1 + v5) v5)).h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ)
        (postStrip n (P.child2 (u4 + 1 + v5) v5)).h,
      (n : ℤ) < (postStrip n (P.child2 (u4 + 1 + v5) v5)).H
        ((postStrip n (P.child2 (u4 + 1 + v5) v5)).w + 1) v) := by
  have hVmono :=
    weightedVfloor_antitone_of_OffInv_BoxAt n P u4 (u4 + 1)
      (by omega) (by omega) (by omega) hp hI hBox
  have hV4Int : P.Vfloor n u4 = (v4 : ℤ) := by
    change (P.Vfloor n u4).toNat = v4 at hV4
    omega
  have hV5Int : P.Vfloor n (u4 + 1) = (v5 : ℤ) := by
    change (P.Vfloor n (u4 + 1)).toNat = v5 at hV5
    omega
  have hv5leZ : (v5 : ℤ) ≤ (v4 : ℤ) := by
    rw [← hV5Int, ← hV4Int]
    exact hVmono
  have hv5le : v5 ≤ v4 := by exact_mod_cast hv5leZ
  have hCover :=
    weightedBranchCover_of_shifted_tangent n P u4 v4 v5
      hu4 hv4 hv5 (le_of_lt hv6h) (le_of_lt hu7w)
      hu4raw hV5 hp hI hBox hBox' hTopBase hRightBase
  have hBounds :=
    weightedChild_boundaries_of_branchCover n P u4 v4 v5
      hu4 hv4 hv5 (le_of_lt hv6h) (le_of_lt hu7w) hv5le
      hp hI hBox' hV4 hCover
  have hLeftPos : 0 < (P.child1 u4 (u4 + v4)).w ∧
      0 < (P.child1 u4 (u4 + v4)).h := by
    simp only [Node.child1]
    omega
  have hRightPos : 0 < (P.child2 (u4 + 1 + v5) v5).w ∧
      0 < (P.child2 (u4 + 1 + v5) v5).h := by
    simp only [Node.child2]
    omega
  have hLeftColumn :=
    weightedLeftChild_rightmostColumnOutside n P u4 v4
      hu4 hv4 (by omega) (le_of_lt hv6h) hp hI hBox' hV4
  have hLeftTop :=
    weightedRun_topOutside_postStrip n
      (P.child1 u4 (u4 + v4)) hLeftPos.1 hLeftPos.2 hBounds.1.2
  have hLeftRight :=
    weightedRun_rightCorner_postStrip_of_rightmostColumn n
      (P.child1 u4 (u4 + v4)) hLeftPos.1 hLeftPos.2 hLeftColumn
  have hRightPost :=
    weightedRun_outsideEdges_postStrip n
      (P.child2 (u4 + 1 + v5) v5) hRightPos.1 hRightPos.2
      hBounds.2.2 hBounds.2.1
  exact ⟨hLeftTop, hLeftRight, hRightPost.1, hRightPost.2⟩

/--
The actual step equation supplies the child equalities and nonempty
dimensions needed by the mixed parent-cover boundary theorem.
-/
theorem weightedRunBranch_postStripMixedChildBoundaries_of_step
    (n C : ℕ) (N L R : Node) (k u4 v4 v5 : ℕ)
    (hstep : step n C N = .branch k L R)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5)
    (hp : 0 < (postStrip n N).F.p)
    (hI : OffInv n (postStrip n N))
    (hBox : BoxAt n (postStrip n N))
    (hBox' : BoxAt' n (postStrip n N))
    (hTopBase : (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h)
    (hRightBase : (n : ℤ) <
      (postStrip n N).H (postStrip n N).w 1) :
    (∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n L).w,
      (n : ℤ) < (postStrip n L).H u ((postStrip n L).h + 1)) ∧
    (n : ℤ) < (postStrip n L).H (postStrip n L).w 1 ∧
    (∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n R).w,
      (n : ℤ) < (postStrip n R).H u ((postStrip n R).h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ) (postStrip n R).h,
      (n : ℤ) < (postStrip n R).H (postStrip n R).w.succ v) := by
  have hdim :=
    step_branch_split_strict_dimensions n C N L R k u4 v4 v5
      hstep hu4raw hV4 hV5
  have hChildren :=
    step_branch_children_of_coordinates n C N L R k u4 v4 v5
      hstep hu4raw hV4 hV5
  have hP :=
    weightedRunBranch_postStripMixedChildBoundaries_of_geometry
      n (postStrip n N) u4 v4 v5 hu4 hv4 hv5
      hdim.1 hdim.2 hu4raw hV4 hV5
      (by simpa [postStrip_F] using hp) hI hBox hBox'
      hTopBase hRightBase
  constructor
  · simpa [hChildren.1] using hP.1
  constructor
  · simpa [hChildren.1] using hP.2.1
  constructor
  · simpa [hChildren.2] using hP.2.2.1
  · simpa [hChildren.2] using hP.2.2.2

/-- Reduce a nonempty leaf outcome of step to its post-strip core outcome. -/
private theorem weightedRun_stepCore_eq_of_nonempty_leaf
    (n C : ℕ) (N : Node) (k : LeafKind) (work : ℕ)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hstep : step n C N = Outcome.leaf k work)
    (hnotEmpty : ∀ j, Outcome.leaf k work ≠ Outcome.leaf LeafKind.empty j) :
    stepCore n C (postStrip n N) = Outcome.leaf k work := by
  have hNne : ¬ (N.w = 0 ∨ N.h = 0) := by
    rintro (h | h)
    · exact (Nat.ne_of_gt hw) h
    · exact (Nat.ne_of_gt hh) h
  have hStripNe : (strip1 n N).h ≠ 0 := by
    intro hs
    have hEq : step n C N = Outcome.leaf LeafKind.empty 1 := by
      simp [step, hNne, hs]
    exact (hnotEmpty 1) (hstep.symm.trans hEq)
  have hPostNe :
      ¬ ((postStrip n N).w = 0 ∨ (postStrip n N).h = 0) := by
    intro hp
    have hEq : step n C N = Outcome.leaf LeafKind.empty 2 := by
      simp [step, hNne, hStripNe, hp]
    exact (hnotEmpty 2) (hstep.symm.trans hEq)
  simpa [step, hNne, hStripNe, hPostNe] using hstep

/-- If a positive node stops at its empty leaf, its post-strip region is empty. -/
private theorem weightedRegionSpec_postStrip_zero_of_empty_step_of_dimensions
    (n C : ℕ) (N : Node)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hstep : ∃ k, step n C N = .leaf .empty k) :
    Node.weightedRegionSpec n (postStrip n N) = 0 := by
  rcases hstep with ⟨k, hstep⟩
  have hNne : ¬ (N.w = 0 ∨ N.h = 0) := by
    rintro (h | h)
    · exact (Nat.ne_of_gt hw) h
    · exact (Nat.ne_of_gt hh) h
  have hstep' : step n C N = .leaf .empty k := hstep
  simp only [step, hNne, ↓reduceIte] at hstep'
  by_cases hs : (strip1 n N).h = 0
  · have hpost : (postStrip n N).h = 0 := by
      change (strip2 n (strip1 n N)).h = 0
      unfold strip2
      split_ifs <;> simp [hs]
    simp [Node.weightedRegionSpec, Node.weightedPointSet, hpost]
  · by_cases hp : (postStrip n N).w = 0 ∨ (postStrip n N).h = 0
    · rcases hp with hw0 | hh0
      · simp [Node.weightedRegionSpec, Node.weightedPointSet, hw0]
      · simp [Node.weightedRegionSpec, Node.weightedPointSet, hh0]
    · unfold stepCore at hstep'
      dsimp only at hstep'
      split_ifs at hstep' <;> cases hstep'


/--
A certificate for the complete weighted recursion below one node.

The terminal/fallback constructors carry the excluded top/right edges.
The public one-sided floor lemmas convert those geometric facts into the
cutoff bounds needed by the exact terminal formulas. A branch constructor
carries the geometric partition of the post-strip region and certificates
for both recursive children.
-/
inductive WeightedRunCertificate (n C : ℕ) : ℕ → Node → Prop
  | empty {fuel : ℕ} {N : Node}
      (hInv : WeightedRunInvariant n N)
      (hstep : ∃ k, step n C N = .leaf .empty k) :
      WeightedRunCertificate n C (fuel + 1) N
  | terminal {fuel : ℕ} {N : Node}
      (hInv : WeightedRunInvariant n N)
      (hstep : ∃ k, step n C N = .leaf .terminal k)
      (hVOutside : (postStrip n N).w ≤ C →
        (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h)
      (hUOutside : C < (postStrip n N).w →
        (n : ℤ) < (postStrip n N).H (postStrip n N).w 1) :
      WeightedRunCertificate n C (fuel + 1) N
  | fallback {fuel : ℕ} {N : Node}
      (hInv : WeightedRunInvariant n N)
      (hstep : ∃ r k, step n C N = .leaf (.fallback r) k)
      (hVOutside : (postStrip n N).w ≤ (postStrip n N).h →
        (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h)
      (hUOutside : (postStrip n N).h < (postStrip n N).w →
        (n : ℤ) < (postStrip n N).H (postStrip n N).w 1) :
      WeightedRunCertificate n C (fuel + 1) N
  | terminalMixed {fuel : ℕ} {N : Node}
      (hInv : WeightedRunInvariant n N)
      (hstep : ∃ k, step n C N = .leaf .terminal k)
      (hTop :
        ((n : ℤ) < (postStrip n N).H 1 (postStrip n N).h) ∨
        (∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n N).w,
          (n : ℤ) < (postStrip n N).H u ((postStrip n N).h + 1)))
      (hRight :
        ((n : ℤ) < (postStrip n N).H (postStrip n N).w 1) ∨
        (∀ v ∈ Finset.Icc (1 : ℕ) (postStrip n N).h,
          (n : ℤ) < (postStrip n N).H ((postStrip n N).w + 1) v)) :
      WeightedRunCertificate n C (fuel + 1) N
  | fallbackMixed {fuel : ℕ} {N : Node}
      (hInv : WeightedRunInvariant n N)
      (hstep : ∃ r k, step n C N = .leaf (.fallback r) k)
      (hTop :
        ((n : ℤ) < (postStrip n N).H 1 (postStrip n N).h) ∨
        (∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n N).w,
          (n : ℤ) < (postStrip n N).H u ((postStrip n N).h + 1)))
      (hRight :
        ((n : ℤ) < (postStrip n N).H (postStrip n N).w 1) ∨
        (∀ v ∈ Finset.Icc (1 : ℕ) (postStrip n N).h,
          (n : ℤ) < (postStrip n N).H ((postStrip n N).w + 1) v)) :
      WeightedRunCertificate n C (fuel + 1) N
  | narrowLeftLeaf {fuel : ℕ} {N : Node}
      (hp : 0 < N.F.p) (hq : 0 < N.F.q) (hI : OffInv n N)
      (hw : 0 < N.w) (hh : 0 < N.h)
      (hSmall : N.w ≤ C)
      (hstep : ∃ k w, step n C N = .leaf k w)
      (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (n : ℤ) < N.H u (N.h + 1))
      (hRight : (n : ℤ) < N.H N.w 1) :
      WeightedRunCertificate n C (fuel + 1) N
  | narrowRightLeaf {fuel : ℕ} {N : Node}
      (hp : 0 < N.F.p) (hq : 0 < N.F.q) (hI : OffInv n N)
      (hw : 0 < N.w) (hh : 0 < N.h)
      (hSmall : N.h ≤ C)
      (hstep : ∃ k w, step n C N = .leaf k w)
      (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (n : ℤ) < N.H u (N.h + 1))
      (hRight : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (n : ℤ) < N.H (N.w + 1) v) :
      WeightedRunCertificate n C (fuel + 1) N
  | branch {fuel : ℕ} {N : Node} (L R : Node)
      (hInv : WeightedRunInvariant n N)
      (hstep : ∃ k, step n C N = .branch k L R)
      (u4 v4 v5 : ℕ)
      (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
      (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
      (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5)
      (hGeom :
        Node.weightedRegionSpec n (postStrip n N) =
          weightedPolygonN n (postStrip n N)
              (polygonNMoments u4 v4 (u4 + 1) v5) +
            Node.weightedRegionSpec n
              ((postStrip n N).child1 u4 (u4 + v4)) +
            Node.weightedRegionSpec n
              ((postStrip n N).child2 (u4 + 1 + v5) v5))
      (hLeft : WeightedRunCertificate n C fuel L)
      (hRight : WeightedRunCertificate n C fuel R) :
      WeightedRunCertificate n C (fuel + 1) N


/--
Construct a leaf certificate directly from its parent's inherited mixed
boundaries. This is the leaf-side interface for recursive branch-cover
propagation; it does not construct either source spine or any HKA estimate.
-/
theorem weightedRunCertificate_leaf_of_inheritedBoundaries
    (n C fuel : ℕ) (N : Node)
    (hInv : WeightedRunInvariant n N)
    (hstep : ∃ k w, step n C N = .leaf k w)
    (hTop :
      ((n : ℤ) < (postStrip n N).H 1 (postStrip n N).h) ∨
      (∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n N).w,
        (n : ℤ) < (postStrip n N).H u ((postStrip n N).h + 1)))
    (hRight :
      ((n : ℤ) < (postStrip n N).H (postStrip n N).w 1) ∨
      (∀ v ∈ Finset.Icc (1 : ℕ) (postStrip n N).h,
        (n : ℤ) < (postStrip n N).H ((postStrip n N).w + 1) v)) :
    WeightedRunCertificate n C (fuel + 1) N := by
  rcases hstep with ⟨k, w, hs⟩
  cases k with
  | empty =>
      exact WeightedRunCertificate.empty hInv ⟨w, hs⟩
  | terminal =>
      exact WeightedRunCertificate.terminalMixed hInv ⟨w, hs⟩ hTop hRight
  | fallback r =>
      exact WeightedRunCertificate.fallbackMixed hInv ⟨r, w, hs⟩ hTop hRight


/-!
## Leaf boundary certificates from the source spine argument
-/

/--
The left and right spine one-strip estimates give the two post-strip corner
exclusions needed by terminal and fallback nodes.  This packages the same
entry, curvature, and span estimates used in the source branch geometry.
-/
theorem weightedRun_postStripCorners_of_spines
    (n : ℕ) (N : Node)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n) :
    (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h ∧
      (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
  have hI : OffInv n N := by
    rw [← hNL]
    exact SL.inv jL hjL
  have hp : 0 < N.F.p := by
    rw [← hNL]
    exact SL.hp jL hjL
  have hq : 0 < N.F.q := by
    rw [← hNR]
    exact SR.hq jR hjR
  have hBoxL : ∀ j, j ≤ mL → BoxAt' n (NL j) := by
    intro j hj
    exact (weightedBoxAt'_postStrip n (NL j) (SL.hpos j hj)).1
      (hBoxLPost j hj)
  have hBoxR : ∀ j, j ≤ mR → BoxAt n (NR j) := by
    intro j hj
    exact (weightedBoxAt_postStrip n (NR j) (SR.hpos j hj)).1
      (hBoxRPost j hj)
  have hupL : ∀ j, j ≤ mL → FireCol n (NL j) →
      UpperOK n (strip1 n (NL j)) := by
    intro j hj hfire
    have hIj := strip1_inv n (NL j) (SL.inv j hj)
    have hpj : 0 < (strip1 n (NL j)).F.p := by
      rw [strip1_F]
      exact SL.hp j hj
    have hBj : BoxAt' n (strip1 n (NL j)) :=
      (weightedBoxAt'_strip1 n (NL j) (SL.hpos j hj)).2 (hBoxL j hj)
    have hUpper :=
      weightedV_upperRoot_of_OffInv_BoxAt' n (strip1 n (NL j)) hpj hIj hBj
    simpa [UpperOK] using hUpper
  have hupR : ∀ j, j ≤ mR → FireRow n (NR j) →
      UpperOKRow n (NR j) := by
    intro j hj hfire
    have hIj := SR.inv j hj
    have hqj : 0 < (NR j).F.q := SR.hq j hj
    have hBj : BoxAt n (NR j) := hBoxR j hj
    have hUpper :=
      weightedU_upperRoot_of_OffInv_BoxAt n (NR j) hqj hIj hBj
    simpa [UpperOKRow] using hUpper
  have hOneL :=
    left_spine_one_strip_survival_wide n hn NL SL eL gL hupL hKL hAL
  have hChoiceL := hOneL jL hjL
  have hOneR :=
    right_spine_one_strip_survival_wide n hn NR SR eR gwR hupR hKR hAR
  have hChoiceR := hOneR jR hjR
  have hG : -3 - (jL : ℝ) < gOf n (postStrip n N) := by
    have h := left_g_lower n NL SL gL jL hjL
    rw [← hNL, gOf_postStrip n _ (SL.hpos jL hjL)]
    exact h
  have hGw : -3 - (jR : ℝ) < gwOf n (postStrip n N) := by
    have h := right_gw_lower n NR SR gwR jR hjR
    rw [← hNR, gwOf_postStrip n _ (SR.hpos jR hjR)]
    exact h
  have hEps1 : eps1 n (postStrip n N) ≤ 15 / 2 := by
    rw [← hNL, eps1_post_exact]
    by_cases hf : FireCol n (NL jL)
    · rw [if_pos hf, hChoiceL.2 hf]
      linarith
    · rw [if_neg hf]
      rcases hChoiceL.1 with he | he <;> linarith
  have hEps2 : eps2 n (postStrip n N) ≤ 15 / 2 := by
    rw [← hNR, eps2_post_exact]
    by_cases hf : FireRow n (NR jR)
    · rw [if_pos hf, hChoiceR.2 hf]
      linarith
    · rw [if_neg hf]
      rcases hChoiceR.1 with he | he <;> linarith
  have hRhoP : ((postStrip n N).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) := by
    have h := hKL jL hjL
    rw [hNL] at h
    simpa [postStrip_F] using h
  have hAp : 3 + (jL : ℝ) < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) /
        ((postStrip n N).F.p : ℝ)) := by
    have h := hAL jL hjL
    rw [hNL] at h
    simpa [postStrip_F] using h
  have hRhoQ : ((postStrip n N).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) := by
    have h := hKR jR hjR
    rw [hNR] at h
    simpa [postStrip_F] using h
  have hAq : 3 + (jR : ℝ) < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) /
        ((postStrip n N).F.q : ℝ)) := by
    have h := hAR jR hjR
    rw [hNR] at h
    simpa [postStrip_F] using h
  have hBoxP' : BoxAt' n (postStrip n N) := by
    simpa [← hNL] using hBoxLPost jL hjL
  have hBoxP : BoxAt n (postStrip n N) := by
    simpa [← hNR] using hBoxRPost jR hjR
  have hIP : OffInv n (postStrip n N) := postStrip_inv n N hI
  have hpP : 0 < (postStrip n N).F.p := by
    rw [postStrip_F]
    exact hp
  have hqP : 0 < (postStrip n N).F.q := by
    rw [postStrip_F]
    exact hq
  have hUpperP :=
    weightedV_upperRoot_of_OffInv_BoxAt' n (postStrip n N) hpP hIP hBoxP'
  have hUpperQ :=
    weightedU_upperRoot_of_OffInv_BoxAt n (postStrip n N) hqP hIP hBoxP
  have hw : 0 < N.w := by
    rw [← hNR]
    exact SR.hpos jR hjR
  exact ⟨
    weightedPostStrip_topOutside_of_noSecondColumnStrip n N jL
      hn hp hI hUpperP hG hRhoP hAp hEps1,
    weightedPostStrip_rightOutside_of_noSecondRowStrip n N jR hw
      hn hq hI hUpperQ hGw hRhoQ hAq hEps2⟩


/--
The left source spine alone proves the post-strip top-corner exclusion.
This is the boundary consumed when terminal evaluation chooses columns.
-/
theorem weightedRun_postStripTopCorner_of_leftSpine_fireBounds
    (n : ℕ) (N : Node)
    (NL : ℕ → Node) (mL jL : ℕ)
    (SL : IsLeftSpine n NL mL)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hFire : FireCol n N)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hKL : ∀ j, j ≤ mL → FireCol n (NL j) →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL → FireCol n (NL j) →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hn : 0 < n) :
    (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
  have hI : OffInv n N := by
    rw [← hNL]
    exact SL.inv jL hjL
  have hp : 0 < N.F.p := by
    rw [← hNL]
    exact SL.hp jL hjL
  have hBoxL : ∀ j, j ≤ mL → BoxAt' n (NL j) := by
    intro j hj
    exact (weightedBoxAt'_postStrip n (NL j) (SL.hpos j hj)).1
      (hBoxLPost j hj)
  have hupL : ∀ j, j ≤ mL → FireCol n (NL j) →
      UpperOK n (strip1 n (NL j)) := by
    intro j hj hfire
    have hIj := strip1_inv n (NL j) (SL.inv j hj)
    have hpj : 0 < (strip1 n (NL j)).F.p := by
      rw [strip1_F]
      exact SL.hp j hj
    have hBj : BoxAt' n (strip1 n (NL j)) :=
      (weightedBoxAt'_strip1 n (NL j) (SL.hpos j hj)).2 (hBoxL j hj)
    have hUpper :=
      weightedV_upperRoot_of_OffInv_BoxAt' n (strip1 n (NL j)) hpj hIj hBj
    simpa [UpperOK] using hUpper
  have hOneL :=
    left_spine_one_strip_survival_wide_of_fireBounds n hn NL SL eL gL hupL hKL hAL
  have hChoiceL := hOneL jL hjL
  have hG : -3 - (jL : ℝ) < gOf n (postStrip n N) := by
    have h := left_g_lower n NL SL gL jL hjL
    rw [← hNL, gOf_postStrip n _ (SL.hpos jL hjL)]
    exact h
  have hEps1 : eps1 n (postStrip n N) ≤ 15 / 2 := by
    rw [← hNL, eps1_post_exact]
    by_cases hf : FireCol n (NL jL)
    · rw [if_pos hf, hChoiceL.2 hf]
      linarith
    · rw [if_neg hf]
      rcases hChoiceL.1 with he | he <;> linarith
  have hFireL : FireCol n (NL jL) := by rw [hNL]; exact hFire
  have hRhoP : ((postStrip n N).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) := by
    have h := hKL jL hjL hFireL
    rw [hNL] at h
    simpa [postStrip_F] using h
  have hAp : 3 + (jL : ℝ) < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) /
        ((postStrip n N).F.p : ℝ)) := by
    have h := hAL jL hjL hFireL
    rw [hNL] at h
    simpa [postStrip_F] using h
  have hBoxP' : BoxAt' n (postStrip n N) := by
    simpa [← hNL] using hBoxLPost jL hjL
  have hIP : OffInv n (postStrip n N) := postStrip_inv n N hI
  have hpP : 0 < (postStrip n N).F.p := by
    rw [postStrip_F]
    exact hp
  have hUpperP :=
    weightedV_upperRoot_of_OffInv_BoxAt' n (postStrip n N) hpP hIP hBoxP'
  exact weightedPostStrip_topOutside_of_noSecondColumnStrip n N jL
    hn hp hI hUpperP hG hRhoP hAp hEps1

theorem weightedRun_postStripTopCorner_of_leftSpine
    (n : ℕ) (N : Node)
    (NL : ℕ → Node) (mL jL : ℕ)
    (SL : IsLeftSpine n NL mL)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hn : 0 < n) :
    (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
  have hI : OffInv n N := by
    rw [← hNL]
    exact SL.inv jL hjL
  have hp : 0 < N.F.p := by
    rw [← hNL]
    exact SL.hp jL hjL
  have hBoxL : ∀ j, j ≤ mL → BoxAt' n (NL j) := by
    intro j hj
    exact (weightedBoxAt'_postStrip n (NL j) (SL.hpos j hj)).1
      (hBoxLPost j hj)
  have hupL : ∀ j, j ≤ mL → FireCol n (NL j) →
      UpperOK n (strip1 n (NL j)) := by
    intro j hj hfire
    have hIj := strip1_inv n (NL j) (SL.inv j hj)
    have hpj : 0 < (strip1 n (NL j)).F.p := by
      rw [strip1_F]
      exact SL.hp j hj
    have hBj : BoxAt' n (strip1 n (NL j)) :=
      (weightedBoxAt'_strip1 n (NL j) (SL.hpos j hj)).2 (hBoxL j hj)
    have hUpper :=
      weightedV_upperRoot_of_OffInv_BoxAt' n (strip1 n (NL j)) hpj hIj hBj
    simpa [UpperOK] using hUpper
  have hOneL :=
    left_spine_one_strip_survival_wide n hn NL SL eL gL hupL hKL hAL
  have hChoiceL := hOneL jL hjL
  have hG : -3 - (jL : ℝ) < gOf n (postStrip n N) := by
    have h := left_g_lower n NL SL gL jL hjL
    rw [← hNL, gOf_postStrip n _ (SL.hpos jL hjL)]
    exact h
  have hEps1 : eps1 n (postStrip n N) ≤ 15 / 2 := by
    rw [← hNL, eps1_post_exact]
    by_cases hf : FireCol n (NL jL)
    · rw [if_pos hf, hChoiceL.2 hf]
      linarith
    · rw [if_neg hf]
      rcases hChoiceL.1 with he | he <;> linarith
  have hRhoP : ((postStrip n N).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) := by
    have h := hKL jL hjL
    rw [hNL] at h
    simpa [postStrip_F] using h
  have hAp : 3 + (jL : ℝ) < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) /
        ((postStrip n N).F.p : ℝ)) := by
    have h := hAL jL hjL
    rw [hNL] at h
    simpa [postStrip_F] using h
  have hBoxP' : BoxAt' n (postStrip n N) := by
    simpa [← hNL] using hBoxLPost jL hjL
  have hIP : OffInv n (postStrip n N) := postStrip_inv n N hI
  have hpP : 0 < (postStrip n N).F.p := by
    rw [postStrip_F]
    exact hp
  have hUpperP :=
    weightedV_upperRoot_of_OffInv_BoxAt' n (postStrip n N) hpP hIP hBoxP'
  exact weightedPostStrip_topOutside_of_noSecondColumnStrip n N jL
    hn hp hI hUpperP hG hRhoP hAp hEps1

/--
The right source spine alone proves the post-strip right-corner exclusion.
This is the boundary consumed when terminal evaluation chooses rows.
-/
theorem weightedRun_postStripRightCorner_of_rightSpine_fireBounds
    (n : ℕ) (N : Node)
    (NR : ℕ → Node) (mR jR : ℕ)
    (SR : IsRightSpine n NR mR)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (hFire : FireRow n N)
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKR : ∀ j, j ≤ mR → FireRow n (NR j) →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR → FireRow n (NR j) →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n) :
    (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
  have hI : OffInv n N := by
    rw [← hNR]
    exact SR.inv jR hjR
  have hq : 0 < N.F.q := by
    rw [← hNR]
    exact SR.hq jR hjR
  have hBoxR : ∀ j, j ≤ mR → BoxAt n (NR j) := by
    intro j hj
    exact (weightedBoxAt_postStrip n (NR j) (SR.hpos j hj)).1
      (hBoxRPost j hj)
  have hupR : ∀ j, j ≤ mR → FireRow n (NR j) →
      UpperOKRow n (NR j) := by
    intro j hj hfire
    have hIj := SR.inv j hj
    have hqj : 0 < (NR j).F.q := SR.hq j hj
    have hBj : BoxAt n (NR j) := hBoxR j hj
    have hUpper :=
      weightedU_upperRoot_of_OffInv_BoxAt n (NR j) hqj hIj hBj
    simpa [UpperOKRow] using hUpper
  have hOneR :=
    right_spine_one_strip_survival_wide_of_fireBounds n hn NR SR eR gwR hupR hKR hAR
  have hChoiceR := hOneR jR hjR
  have hGw : -3 - (jR : ℝ) < gwOf n (postStrip n N) := by
    have h := right_gw_lower n NR SR gwR jR hjR
    rw [← hNR, gwOf_postStrip n _ (SR.hpos jR hjR)]
    exact h
  have hEps2 : eps2 n (postStrip n N) ≤ 15 / 2 := by
    rw [← hNR, eps2_post_exact]
    by_cases hf : FireRow n (NR jR)
    · rw [if_pos hf, hChoiceR.2 hf]
      linarith
    · rw [if_neg hf]
      rcases hChoiceR.1 with he | he <;> linarith
  have hFireR : FireRow n (NR jR) := by rw [hNR]; exact hFire
  have hRhoQ : ((postStrip n N).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) := by
    have h := hKR jR hjR hFireR
    rw [hNR] at h
    simpa [postStrip_F] using h
  have hAq : 3 + (jR : ℝ) < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) /
        ((postStrip n N).F.q : ℝ)) := by
    have h := hAR jR hjR hFireR
    rw [hNR] at h
    simpa [postStrip_F] using h
  have hBoxP : BoxAt n (postStrip n N) := by
    simpa [← hNR] using hBoxRPost jR hjR
  have hIP : OffInv n (postStrip n N) := postStrip_inv n N hI
  have hqP : 0 < (postStrip n N).F.q := by
    rw [postStrip_F]
    exact hq
  have hUpperQ :=
    weightedU_upperRoot_of_OffInv_BoxAt n (postStrip n N) hqP hIP hBoxP
  have hw : 0 < N.w := by
    rw [← hNR]
    exact SR.hpos jR hjR
  exact weightedPostStrip_rightOutside_of_noSecondRowStrip n N jR hw
    hn hq hI hUpperQ hGw hRhoQ hAq hEps2

theorem weightedRun_postStripRightCorner_of_rightSpine
    (n : ℕ) (N : Node)
    (NR : ℕ → Node) (mR jR : ℕ)
    (SR : IsRightSpine n NR mR)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n) :
    (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
  have hI : OffInv n N := by
    rw [← hNR]
    exact SR.inv jR hjR
  have hq : 0 < N.F.q := by
    rw [← hNR]
    exact SR.hq jR hjR
  have hBoxR : ∀ j, j ≤ mR → BoxAt n (NR j) := by
    intro j hj
    exact (weightedBoxAt_postStrip n (NR j) (SR.hpos j hj)).1
      (hBoxRPost j hj)
  have hupR : ∀ j, j ≤ mR → FireRow n (NR j) →
      UpperOKRow n (NR j) := by
    intro j hj hfire
    have hIj := SR.inv j hj
    have hqj : 0 < (NR j).F.q := SR.hq j hj
    have hBj : BoxAt n (NR j) := hBoxR j hj
    have hUpper :=
      weightedU_upperRoot_of_OffInv_BoxAt n (NR j) hqj hIj hBj
    simpa [UpperOKRow] using hUpper
  have hOneR :=
    right_spine_one_strip_survival_wide n hn NR SR eR gwR hupR hKR hAR
  have hChoiceR := hOneR jR hjR
  have hGw : -3 - (jR : ℝ) < gwOf n (postStrip n N) := by
    have h := right_gw_lower n NR SR gwR jR hjR
    rw [← hNR, gwOf_postStrip n _ (SR.hpos jR hjR)]
    exact h
  have hEps2 : eps2 n (postStrip n N) ≤ 15 / 2 := by
    rw [← hNR, eps2_post_exact]
    by_cases hf : FireRow n (NR jR)
    · rw [if_pos hf, hChoiceR.2 hf]
      linarith
    · rw [if_neg hf]
      rcases hChoiceR.1 with he | he <;> linarith
  have hRhoQ : ((postStrip n N).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) := by
    have h := hKR jR hjR
    rw [hNR] at h
    simpa [postStrip_F] using h
  have hAq : 3 + (jR : ℝ) < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) /
        ((postStrip n N).F.q : ℝ)) := by
    have h := hAR jR hjR
    rw [hNR] at h
    simpa [postStrip_F] using h
  have hBoxP : BoxAt n (postStrip n N) := by
    simpa [← hNR] using hBoxRPost jR hjR
  have hIP : OffInv n (postStrip n N) := postStrip_inv n N hI
  have hqP : 0 < (postStrip n N).F.q := by
    rw [postStrip_F]
    exact hq
  have hUpperQ :=
    weightedU_upperRoot_of_OffInv_BoxAt n (postStrip n N) hqP hIP hBoxP
  have hw : 0 < N.w := by
    rw [← hNR]
    exact SR.hpos jR hjR
  exact weightedPostStrip_rightOutside_of_noSecondRowStrip n N jR hw
    hn hq hI hUpperQ hGw hRhoQ hAq hEps2

/--
Terminal certificate construction with outcome-sensitive HKA data. Only
the source spine selected by the terminal width is required to carry its
curvature and depth bounds.
-/
theorem weightedRunCertificate_terminal_of_selectedSpines
    (n C fuel : ℕ) (N : Node)
    (hInv : WeightedRunInvariant n N)
    (hstep : ∃ k, step n C N = .leaf .terminal k)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : (postStrip n N).w ≤ C → ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : (postStrip n N).w ≤ C → ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : C < (postStrip n N).w → ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : C < (postStrip n N).w → ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n) :
    WeightedRunCertificate n C (fuel + 1) N := by
  have hV : (postStrip n N).w ≤ C →
      (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
    intro hwidth
    exact weightedRun_postStripTopCorner_of_leftSpine n N NL mL jL
      SL hNL hjL eL gL hBoxLPost (hKL hwidth) (hAL hwidth) hn
  have hU : C < (postStrip n N).w →
      (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
    intro hwidth
    exact weightedRun_postStripRightCorner_of_rightSpine n N NR mR jR
      SR hNR hjR eR gwR hBoxRPost (hKR hwidth) (hAR hwidth) hn
  exact WeightedRunCertificate.terminal hInv hstep hV hU

/--
Fallback certificate construction with outcome-sensitive HKA data. Only
the source spine corresponding to the smaller axis is needed.
-/
theorem weightedRunCertificate_fallback_of_selectedSpines
    (n C fuel : ℕ) (N : Node)
    (hInv : WeightedRunInvariant n N)
    (hstep : ∃ r k, step n C N = .leaf (.fallback r) k)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : (postStrip n N).w ≤ (postStrip n N).h → ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : (postStrip n N).w ≤ (postStrip n N).h → ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : (postStrip n N).h < (postStrip n N).w → ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : (postStrip n N).h < (postStrip n N).w → ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n) :
    WeightedRunCertificate n C (fuel + 1) N := by
  have hV : (postStrip n N).w ≤ (postStrip n N).h →
      (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
    intro hwidth
    exact weightedRun_postStripTopCorner_of_leftSpine n N NL mL jL
      SL hNL hjL eL gL hBoxLPost (hKL hwidth) (hAL hwidth) hn
  have hU : (postStrip n N).h < (postStrip n N).w →
      (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
    intro hwidth
    exact weightedRun_postStripRightCorner_of_rightSpine n N NR mR jR
      SR hNR hjR eR gwR hBoxRPost (hKR hwidth) (hAR hwidth) hn
  exact WeightedRunCertificate.fallback hInv hstep hV hU

/-- Build a terminal certificate from its two source spine boundaries. -/
theorem weightedRunCertificate_terminal_of_spines
    (n C fuel : ℕ) (N : Node)
    (hInv : WeightedRunInvariant n N)
    (hstep : ∃ k, step n C N = .leaf .terminal k)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n) :
    WeightedRunCertificate n C (fuel + 1) N := by
  have hCorners :=
    weightedRun_postStripCorners_of_spines n N NL NR mL mR jL jR SL SR
      hNL hjL hNR hjR eL gL eR gwR hBoxLPost hBoxRPost
      hKL hAL hKR hAR hn
  exact WeightedRunCertificate.terminal hInv hstep
    (fun _ => hCorners.1) (fun _ => hCorners.2)

/-- Build a fallback certificate from its two source spine boundaries. -/
theorem weightedRunCertificate_fallback_of_spines
    (n C fuel : ℕ) (N : Node)
    (hInv : WeightedRunInvariant n N)
    (hstep : ∃ r k, step n C N = .leaf (.fallback r) k)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n) :
    WeightedRunCertificate n C (fuel + 1) N := by
  have hCorners :=
    weightedRun_postStripCorners_of_spines n N NL NR mL mR jL jR SL SR
      hNL hjL hNR hjR eL gL eR gwR hBoxLPost hBoxRPost
      hKL hAL hKR hAR hn
  exact WeightedRunCertificate.fallback hInv hstep
    (fun _ => hCorners.1) (fun _ => hCorners.2)


/-!
## Constructing branch certificates from the source spine argument

The recursive correctness proof above accepts a geometric branch equation as
certificate data.  This constructor obtains that equation from the already
formalized left/right spine theorem, rather than asking for it as an unrelated
hypothesis.  The split conditions are exactly those used by `step`.
-/

/-- Build an actual branch certificate using the source left/right spine
    argument for its geometric partition. -/
theorem weightedRunCertificate_branch_of_spines
    (n C fuel : ℕ) (N L R : Node)
    (hInv : WeightedRunInvariant n N)
    (k : ℕ)
    (hstep : step n C N = .branch k L R)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ (postStrip n N).h)
    (hu7w : u4 + 1 + v5 ≤ (postStrip n N).w)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5)
    (hn : 0 < n)
    (hLeft : WeightedRunCertificate n C fuel L)
    (hRight : WeightedRunCertificate n C fuel R) :
    WeightedRunCertificate n C (fuel + 1) N := by
  have hGeom :=
    weightedRegionSpec_branch_eq_children_of_spines
      n N NL NR mL mR jL jR SL SR hNL hjL hNR hjR
      eL gL eR gwR hBoxLPost hBoxRPost hKL hAL hKR hAR
      u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5 hn
  exact WeightedRunCertificate.branch L R hInv ⟨k, hstep⟩
    u4 v4 v5 hu4raw hV4 hV5 hGeom hLeft hRight


/--
Build a branch certificate from the source spines without manually
repeating the tangent split coordinates. The coordinates are recovered
from the actual branch equation using the same decision data as `step`.
This works at every node, not only at a top-loop root.
-/
theorem weightedRunCertificate_branch_of_spines_auto
    (n C fuel : ℕ) (N L R : Node)
    (hInv : WeightedRunInvariant n N)
    (k : ℕ)
    (hstep : step n C N = .branch k L R)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n)
    (hLeft : WeightedRunCertificate n C fuel L)
    (hRight : WeightedRunCertificate n C fuel R) :
    WeightedRunCertificate n C (fuel + 1) N := by
  rcases step_branch_splitCoordinates n C N L R k hstep with
    ⟨u4, v4, v5, hu4, hv4, hv5, hv6h, hu7w, hu4raw, hV4, hV5⟩
  exact weightedRunCertificate_branch_of_spines
    n C fuel N L R hInv k hstep NL NR mL mR jL jR SL SR
    hNL hjL hNR hjR eL gL eR gwR hBoxLPost hBoxRPost
    hKL hAL hKR hAR
    u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5
    hn hLeft hRight


/--
A branch certificate with outcome-sensitive spine HKA inputs.

The row strip and the second column strip determine which source-spine
estimates are genuinely needed. The left-spine HKA is required only when
the column strip fires; the right-spine HKA is required only when the row
strip fires. If neither fires, both post-strip corner exclusions are
immediate and no HKA data is needed at this node.
-/
theorem weightedRunCertificate_branch_of_selectedSpines
    (n C fuel : ℕ) (N L R : Node)
    (hInv : WeightedRunInvariant n N)
    (k : ℕ)
    (hstep : step n C N = .branch k L R)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hLeftHKA :
      (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ) →
      (∀ j, j ≤ mL →
        ((NL j).F.K : ℝ) ≤
          (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n))) ∧
      (∀ j, j ≤ mL →
        3 + (j : ℝ) < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
            ((NL j).F.p : ℝ))))
    (hRightHKA :
      N.H N.w 1 ≤ (n : ℤ) →
      (∀ j, j ≤ mR →
        ((NR j).F.K : ℝ) ≤
          (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n))) ∧
      (∀ j, j ≤ mR →
        3 + (j : ℝ) < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
            ((NR j).F.q : ℝ))))
    (hn : 0 < n)
    (hLeft : WeightedRunCertificate n C fuel L)
    (hRight : WeightedRunCertificate n C fuel R) :
    WeightedRunCertificate n C (fuel + 1) N := by
  rcases step_branch_splitCoordinates n C N L R k hstep with
    ⟨u4, v4, v5, hu4, hv4, hv5, hv6h, hu7w, hu4raw, hV4, hV5⟩
  by_cases hRow : N.H N.w 1 ≤ (n : ℤ)
  · by_cases hColumn :
      (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ)
    · have hLeftData := hLeftHKA hColumn
      have hRightData := hRightHKA hRow
      have hGeom :=
        weightedRegionSpec_branch_eq_children_of_spines
          n N NL NR mL mR jL jR SL SR hNL hjL hNR hjR
          eL gL eR gwR hBoxLPost hBoxRPost
          hLeftData.1 hLeftData.2 hRightData.1 hRightData.2
          u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5 hn
      exact WeightedRunCertificate.branch L R hInv ⟨k, hstep⟩
        u4 v4 v5 hu4raw hV4 hV5 hGeom hLeft hRight
    · have hNoColumn :
        ¬ (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ) := hColumn
      have hRightData := hRightHKA hRow
      have hGeom :=
        weightedRegionSpec_branch_eq_children_of_rightSpine
          n N NR mR jR SR hjR hNR hn hInv.hp hInv.hq hInv.hInv
          hInv.hBox hInv.hBox' hBoxRPost eR gwR
          hRightData.1 hRightData.2 hNoColumn
          u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5
      exact WeightedRunCertificate.branch L R hInv ⟨k, hstep⟩
        u4 v4 v5 hu4raw hV4 hV5 hGeom hLeft hRight
  · have hNoRow : ¬ N.H N.w 1 ≤ (n : ℤ) := hRow
    by_cases hColumn :
        (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ)
    · have hLeftData := hLeftHKA hColumn
      have hGeom :=
        weightedRegionSpec_branch_eq_children_of_leftSpine
          n N NL mL jL SL hjL hNL hn hInv.hp hInv.hq hInv.hInv
          hInv.hBox hInv.hBox' hBoxLPost eL gL
          hLeftData.1 hLeftData.2 hNoRow
          u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5
      exact WeightedRunCertificate.branch L R hInv ⟨k, hstep⟩
        u4 v4 v5 hu4raw hV4 hV5 hGeom hLeft hRight
    · have hNoColumn :
        ¬ (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ) := hColumn
      have hTop :=
        weightedPostStrip_topOutside_of_noColumnStrip n N hNoColumn
      have hRightEdge :
          (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 :=
        weightedPostStrip_rightOutside_of_noRowStrip n N
          (Nat.succ_le_of_lt hInv.hw) hNoRow
      have hPostInv : OffInv n (postStrip n N) :=
        postStrip_inv n N hInv.hInv
      have hPostBox : BoxAt n (postStrip n N) :=
        (weightedBoxAt_postStrip n N
          (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
      have hPostBox' : BoxAt' n (postStrip n N) :=
        (weightedBoxAt'_postStrip n N
          (Nat.succ_le_of_lt hInv.hh)).2 hInv.hBox'
      have hGeom :=
        weightedRegionSpec_branch_eq_children_of_shifted_tangent
          n (postStrip n N) u4 v4 v5
          hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5
          (by simpa [postStrip_F] using hInv.hp)
          (by simpa [postStrip_F] using hInv.hq)
          hPostInv hPostBox hPostBox' hTop hRightEdge
      exact WeightedRunCertificate.branch L R hInv ⟨k, hstep⟩
        u4 v4 v5 hu4raw hV4 hV5 hGeom hLeft hRight


/--
Build a branch certificate from the source's parent-entry version of the
two-spine argument.  This is the form used when the current left and right
spines begin at the two Farey children of an already processed parent.
-/
theorem weightedRunCertificate_branch_from_parent
    (n C fuel : ℕ) (N2 N L R : Node)
    (hInv : WeightedRunInvariant n N)
    (k : ℕ)
    (hstep : step n C N = .branch k L R)
    (hn : 0 < n) (hI2 : OffInv n N2) (hp2 : 0 < N2.F.p)
    (hκ : (N2.F.D : ℝ) ≤
      (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)))
    (uR vR4 vR5 : ℕ) (huR : 0 < uR) (hvR4 : 0 < vR4)
    (hRawR : uR + N2.c1 = N2.u4Raw n)
    (hV4R : (N2.Vfloor n uR).toNat = vR4)
    (hV5R : (N2.Vfloor n (uR + 1)).toNat = vR5)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL0 : NL 0 = N2.child2 (uR + 1 + vR5) vR5)
    (hNR0 : NR 0 = N2.child1 uR (uR + vR4))
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ (postStrip n N).h)
    (hu7w : u4 + 1 + v5 ≤ (postStrip n N).w)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5)
    (hLeft : WeightedRunCertificate n C fuel L)
    (hRight : WeightedRunCertificate n C fuel R) :
    WeightedRunCertificate n C (fuel + 1) N := by
  have hGeom :=
    weightedRegionSpec_branch_eq_children_of_spines_from_parent
      n N2 N hn hI2 hp2 hκ uR vR4 vR5 huR hvR4
      hRawR hV4R hV5R NL NR mL mR jL jR SL SR hNL0 hNR0
      hNL hjL hNR hjR hBoxLPost hBoxRPost hKL hAL hKR hAR
      u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5
  exact WeightedRunCertificate.branch L R hInv ⟨k, hstep⟩
    u4 v4 v5 hu4raw hV4 hV5 hGeom hLeft hRight


/--
Parent-entry branch constructor with automatic extraction of the *current*
node's tangent coordinates. The ancestor split remains explicit because it
identifies the two spine heads; the current split is read from `step`.
-/
theorem weightedRunCertificate_branch_from_parent_auto
    (n C fuel : ℕ) (N2 N L R : Node)
    (hInv : WeightedRunInvariant n N)
    (k : ℕ)
    (hstep : step n C N = .branch k L R)
    (hn : 0 < n) (hI2 : OffInv n N2) (hp2 : 0 < N2.F.p)
    (hκ : (N2.F.D : ℝ) ≤
      (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)))
    (uR vR4 vR5 : ℕ) (huR : 0 < uR) (hvR4 : 0 < vR4)
    (hRawR : uR + N2.c1 = N2.u4Raw n)
    (hV4R : (N2.Vfloor n uR).toNat = vR4)
    (hV5R : (N2.Vfloor n (uR + 1)).toNat = vR5)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL0 : NL 0 = N2.child2 (uR + 1 + vR5) vR5)
    (hNR0 : NR 0 = N2.child1 uR (uR + vR4))
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hLeft : WeightedRunCertificate n C fuel L)
    (hRight : WeightedRunCertificate n C fuel R) :
    WeightedRunCertificate n C (fuel + 1) N := by
  rcases step_branch_splitCoordinates n C N L R k hstep with
    ⟨u4, v4, v5, hu4, hv4, hv5, hv6h, hu7w, hu4raw, hV4, hV5⟩
  exact weightedRunCertificate_branch_from_parent
    n C fuel N2 N L R hInv k hstep hn hI2 hp2 hκ
    uR vR4 vR5 huR hvR4 hRawR hV4R hV5R
    NL NR mL mR jL jR SL SR hNL0 hNR0 hNL hjL hNR hjR
    hBoxLPost hBoxRPost hKL hAL hKR hAR
    u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5
    hLeft hRight


/--
The weighted recursion is exact for every certified finite recursion tree.
This isolates the remaining global work to constructing the local certificates:
outside-edge facts at leaves and the spine-derived branch partition.
-/
theorem weightedRun_eq_regionSpec_of_certificate
    (n C : ℕ) :
    ∀ (fuel : ℕ) (N : Node),
      WeightedRunCertificate n C fuel N →
        weightedRun n C fuel N = Node.weightedRegionSpec n N := by
  intro fuel
  induction fuel with
  | zero =>
      intro N hCert
      cases hCert
  | succ fuel ih =>
      intro N hCert
      cases hCert with
      | empty hInv hstep =>
          rcases hstep with ⟨k, hstep⟩
          have hStrip :=
            weightedRegionSpec_eq_stripContribution_add_postStrip n N
              hInv.hp hInv.hq hInv.hInv hInv.hBox hInv.hBox'
              hInv.hw hInv.hh
          have hPost :=
            weightedRegionSpec_postStrip_zero_of_empty_step n C N hInv
              ⟨k, hstep⟩
          have hRun : weightedRun n C (fuel + 1) N =
              weightedStripContribution n N := by
            simp [weightedRun, hstep]
          calc
            weightedRun n C (fuel + 1) N =
                weightedStripContribution n N := hRun
            _ = weightedStripContribution n N +
                Node.weightedRegionSpec n (postStrip n N) := by
                  rw [hPost]
                  ring
            _ = Node.weightedRegionSpec n N := hStrip.symm
      | terminal hInv hstep hVOutside hUOutside =>
          rcases hstep with ⟨k, hstep⟩
          have hPpos :=
            weightedRun_postStrip_pos_of_nonempty_step hInv
              hstep (by
                intro j hj
                cases hj)
          have hPInv :=
            weightedRunInvariant_postStrip hInv hPpos.1 hPpos.2
          have hStrip :=
            weightedRegionSpec_eq_stripContribution_add_postStrip n N
              hInv.hp hInv.hq hInv.hInv hInv.hBox hInv.hBox'
              hInv.hw hInv.hh
          have hTerminal :=
            weightedTerminalChoice_eq_regionSpec_of_selectedCorners n C
              (postStrip n N) hPInv.hp hPInv.hq hPInv.hInv
              hPInv.hBox hPInv.hBox' hPInv.hw hPInv.hh
              hVOutside hUOutside
          have hRun :
              weightedRun n C (fuel + 1) N =
                weightedStripContribution n N +
                  (if (postStrip n N).w ≤ C then
                    weightedTerminalColumns n (postStrip n N)
                  else weightedTerminalRows n (postStrip n N)) := by
            simp [weightedRun, hstep]
          calc
            weightedRun n C (fuel + 1) N =
                weightedStripContribution n N +
                  (if (postStrip n N).w ≤ C then
                    weightedTerminalColumns n (postStrip n N)
                  else weightedTerminalRows n (postStrip n N)) := hRun
            _ = weightedStripContribution n N +
                Node.weightedRegionSpec n (postStrip n N) := by
                  rw [hTerminal]
            _ = Node.weightedRegionSpec n N := hStrip.symm
      | terminalMixed hInv hstep hTop hRight =>
          rcases hstep with ⟨k, hstep⟩
          have hPpos :=
            weightedRun_postStrip_pos_of_nonempty_step hInv
              hstep (by
                intro j hj
                cases hj)
          have hPInv :=
            weightedRunInvariant_postStrip hInv hPpos.1 hPpos.2
          have hStrip :=
            weightedRegionSpec_eq_stripContribution_add_postStrip n N
              hInv.hp hInv.hq hInv.hInv hInv.hBox hInv.hBox'
              hInv.hw hInv.hh
          have hTerminal :=
            weightedTerminalChoice_eq_regionSpec_of_mixedBoundaries n C
              (postStrip n N) hPInv.hp hPInv.hq hPInv.hInv
              hPInv.hBox hPInv.hBox' hPInv.hw hPInv.hh
              hTop hRight
          have hRun :
              weightedRun n C (fuel + 1) N =
                weightedStripContribution n N +
                  (if (postStrip n N).w ≤ C then
                    weightedTerminalColumns n (postStrip n N)
                  else weightedTerminalRows n (postStrip n N)) := by
            simp [weightedRun, hstep]
          calc
            weightedRun n C (fuel + 1) N =
                weightedStripContribution n N +
                  (if (postStrip n N).w ≤ C then
                    weightedTerminalColumns n (postStrip n N)
                  else weightedTerminalRows n (postStrip n N)) := hRun
            _ = weightedStripContribution n N +
                Node.weightedRegionSpec n (postStrip n N) := by
                  rw [hTerminal]
            _ = Node.weightedRegionSpec n N := hStrip.symm
      | fallbackMixed hInv hstep hTop hRight =>
          rcases hstep with ⟨r, k, hstep⟩
          have hPpos :=
            weightedRun_postStrip_pos_of_nonempty_step hInv
              hstep (by
                intro j hj
                cases hj)
          have hPInv :=
            weightedRunInvariant_postStrip hInv hPpos.1 hPpos.2
          have hStrip :=
            weightedRegionSpec_eq_stripContribution_add_postStrip n N
              hInv.hp hInv.hq hInv.hInv hInv.hBox hInv.hBox'
              hInv.hw hInv.hh
          have hFallback :=
            weightedFallback_eq_regionSpec_of_mixedBoundaries n
              (postStrip n N) hPInv.hp hPInv.hq hPInv.hInv
              hPInv.hBox hPInv.hBox' hPInv.hw hPInv.hh
              hTop hRight
          have hRun :
              weightedRun n C (fuel + 1) N =
                weightedStripContribution n N +
                  weightedFallback n (postStrip n N) := by
            simp [weightedRun, hstep]
          calc
            weightedRun n C (fuel + 1) N =
                weightedStripContribution n N +
                  weightedFallback n (postStrip n N) := hRun
            _ = weightedStripContribution n N +
                Node.weightedRegionSpec n (postStrip n N) := by
                  rw [hFallback]
            _ = Node.weightedRegionSpec n N := hStrip.symm
      | fallback hInv hstep hVOutside hUOutside =>
          rcases hstep with ⟨r, k, hstep⟩
          have hPpos :=
            weightedRun_postStrip_pos_of_nonempty_step hInv
              hstep (by
                intro j hj
                cases hj)
          have hPInv :=
            weightedRunInvariant_postStrip hInv hPpos.1 hPpos.2
          have hStrip :=
            weightedRegionSpec_eq_stripContribution_add_postStrip n N
              hInv.hp hInv.hq hInv.hInv hInv.hBox hInv.hBox'
              hInv.hw hInv.hh
          have hFallback :=
            weightedFallback_eq_regionSpec_of_selectedCorners n
              (postStrip n N) hPInv.hp hPInv.hq hPInv.hInv
              hPInv.hBox hPInv.hBox' hPInv.hw hPInv.hh
              hVOutside hUOutside
          have hRun :
              weightedRun n C (fuel + 1) N =
                weightedStripContribution n N +
                  weightedFallback n (postStrip n N) := by
            simp [weightedRun, hstep]
          calc
            weightedRun n C (fuel + 1) N =
                weightedStripContribution n N +
                  weightedFallback n (postStrip n N) := hRun
            _ = weightedStripContribution n N +
                Node.weightedRegionSpec n (postStrip n N) := by
                  rw [hFallback]
            _ = Node.weightedRegionSpec n N := hStrip.symm
      | narrowLeftLeaf hp hq hI hw hh hSmall hstep hTop hRight =>
          rcases hstep with ⟨kind, work, hstep⟩
          cases kind with
          | empty =>
              have hStrip :=
                weightedRegionSpec_eq_stripContribution_add_postStrip_of_boundaries
                  n N hp hq hI hw hh hTop (Or.inl hRight)
              have hPost :=
                weightedRegionSpec_postStrip_zero_of_empty_step_of_dimensions
                  n C N hw hh ⟨work, hstep⟩
              have hRun : weightedRun n C (fuel + 1) N =
                  weightedStripContribution n N := by
                simp [weightedRun, hstep]
              calc
                weightedRun n C (fuel + 1) N =
                    weightedStripContribution n N := hRun
                _ = weightedStripContribution n N +
                    Node.weightedRegionSpec n (postStrip n N) := by
                      rw [hPost]
                      ring
                _ = Node.weightedRegionSpec n N := hStrip.symm
          | terminal =>
              have hnotEmpty :
                  ∀ j, Outcome.leaf .terminal work ≠ Outcome.leaf .empty j := by
                intro j
                simp
              have hStrip :=
                weightedRegionSpec_eq_stripContribution_add_postStrip_of_boundaries
                  n N hp hq hI hw hh hTop (Or.inl hRight)
              have hPostTop :=
                weightedRun_topOutside_postStrip n N hw hh hTop
              have hPp : 0 < (postStrip n N).F.p := by
                rw [postStrip_F]
                exact hp
              have hPI : OffInv n (postStrip n N) :=
                postStrip_inv n N hI
              have hPsmall : (postStrip n N).w ≤ C :=
                le_trans (postStrip_w_le n N) hSmall
              have hTerminal :
                  (if (postStrip n N).w ≤ C then
                    weightedTerminalColumns n (postStrip n N)
                  else weightedTerminalRows n (postStrip n N)) =
                    Node.weightedRegionSpec n (postStrip n N) := by
                rw [if_pos hPsmall]
                exact weightedTerminalColumns_eq_regionSpec_of_topOutside
                  n (postStrip n N) hPp hPI hPostTop
              have hRun :
                  weightedRun n C (fuel + 1) N =
                    weightedStripContribution n N +
                      (if (postStrip n N).w ≤ C then
                        weightedTerminalColumns n (postStrip n N)
                      else weightedTerminalRows n (postStrip n N)) := by
                simp [weightedRun, hstep]
              calc
                weightedRun n C (fuel + 1) N =
                    weightedStripContribution n N +
                      (if (postStrip n N).w ≤ C then
                        weightedTerminalColumns n (postStrip n N)
                      else weightedTerminalRows n (postStrip n N)) := hRun
                _ = weightedStripContribution n N +
                    Node.weightedRegionSpec n (postStrip n N) := by
                      rw [hTerminal]
                _ = Node.weightedRegionSpec n N := hStrip.symm
          | fallback r =>
              have hnotEmpty :
                  ∀ j, Outcome.leaf (.fallback r) work ≠ Outcome.leaf .empty j := by
                intro j
                simp
              have hCore :=
                weightedRun_stepCore_eq_of_nonempty_leaf
                  n C N (.fallback r) work hw hh hstep hnotEmpty
              have hFallback :=
                stepCore_fallback n C (postStrip n N) r work hCore
              have hFallbackWidth : C < (postStrip n N).w :=
                hFallback.2.1
              have hPsmall : (postStrip n N).w ≤ C :=
                le_trans (postStrip_w_le n N) hSmall
              omega
      | narrowRightLeaf hp hq hI hw hh hSmall hstep hTop hRight =>
          rcases hstep with ⟨kind, work, hstep⟩
          cases kind with
          | empty =>
              have hStrip :=
                weightedRegionSpec_eq_stripContribution_add_postStrip_of_boundaries
                  n N hp hq hI hw hh hTop (Or.inr hRight)
              have hPost :=
                weightedRegionSpec_postStrip_zero_of_empty_step_of_dimensions
                  n C N hw hh ⟨work, hstep⟩
              have hRun : weightedRun n C (fuel + 1) N =
                  weightedStripContribution n N := by
                simp [weightedRun, hstep]
              calc
                weightedRun n C (fuel + 1) N =
                    weightedStripContribution n N := hRun
                _ = weightedStripContribution n N +
                    Node.weightedRegionSpec n (postStrip n N) := by
                      rw [hPost]
                      ring
                _ = Node.weightedRegionSpec n N := hStrip.symm
          | terminal =>
              have hnotEmpty :
                  ∀ j, Outcome.leaf .terminal work ≠ Outcome.leaf .empty j := by
                intro j
                simp
              have hStrip :=
                weightedRegionSpec_eq_stripContribution_add_postStrip_of_boundaries
                  n N hp hq hI hw hh hTop (Or.inr hRight)
              have hPostEdges :=
                weightedRun_outsideEdges_postStrip n N hw hh hTop hRight
              have hPp : 0 < (postStrip n N).F.p := by
                rw [postStrip_F]
                exact hp
              have hPq : 0 < (postStrip n N).F.q := by
                rw [postStrip_F]
                exact hq
              have hPI : OffInv n (postStrip n N) :=
                postStrip_inv n N hI
              have hTerminal :
                  (if (postStrip n N).w ≤ C then
                    weightedTerminalColumns n (postStrip n N)
                  else weightedTerminalRows n (postStrip n N)) =
                    Node.weightedRegionSpec n (postStrip n N) := by
                by_cases hWidth : (postStrip n N).w ≤ C
                · rw [if_pos hWidth]
                  exact weightedTerminalColumns_eq_regionSpec_of_topOutside
                    n (postStrip n N) hPp hPI hPostEdges.1
                · rw [if_neg hWidth]
                  exact weightedTerminalRows_eq_regionSpec_of_rightOutside
                    n (postStrip n N) hPq hPI hPostEdges.2
              have hRun :
                  weightedRun n C (fuel + 1) N =
                    weightedStripContribution n N +
                      (if (postStrip n N).w ≤ C then
                        weightedTerminalColumns n (postStrip n N)
                      else weightedTerminalRows n (postStrip n N)) := by
                simp [weightedRun, hstep]
              calc
                weightedRun n C (fuel + 1) N =
                    weightedStripContribution n N +
                      (if (postStrip n N).w ≤ C then
                        weightedTerminalColumns n (postStrip n N)
                      else weightedTerminalRows n (postStrip n N)) := hRun
                _ = weightedStripContribution n N +
                    Node.weightedRegionSpec n (postStrip n N) := by
                      rw [hTerminal]
                _ = Node.weightedRegionSpec n N := hStrip.symm
          | fallback r =>
              have hnotEmpty :
                  ∀ j, Outcome.leaf (.fallback r) work ≠ Outcome.leaf .empty j := by
                intro j
                simp
              have hCore :=
                weightedRun_stepCore_eq_of_nonempty_leaf
                  n C N (.fallback r) work hw hh hstep hnotEmpty
              have hFallback :=
                stepCore_fallback n C (postStrip n N) r work hCore
              have hFallbackHeight : C < (postStrip n N).h :=
                hFallback.2.2
              have hPsmall : (postStrip n N).h ≤ C :=
                le_trans (postStrip_h_le n N) hSmall
              omega
      | branch L R hInv hstep u4 v4 v5 hu4raw hV4 hV5
          hGeom hLeft hRight =>
          rcases hstep with ⟨k, hstep⟩
          have hChildren :=
            step_branch_children_of_coordinates n C N L R k u4 v4 v5
              hstep hu4raw hV4 hV5
          have hBranch :=
            weightedRunBranchEquation_of_geometricPartition
              n (postStrip n N) L R u4 v4 v5 hu4raw hV4 hV5
              hChildren.1 hChildren.2 hGeom
          have hStrip :=
            weightedRegionSpec_eq_stripContribution_add_postStrip n N
              hInv.hp hInv.hq hInv.hInv hInv.hBox hInv.hBox'
              hInv.hw hInv.hh
          have hRun :
              weightedRun n C (fuel + 1) N =
                weightedStripContribution n N +
                  weightedBranchPolygon n (postStrip n N) +
                  weightedRun n C fuel L + weightedRun n C fuel R := by
            simp [weightedRun, hstep]
          calc
            weightedRun n C (fuel + 1) N =
                weightedStripContribution n N +
                  weightedBranchPolygon n (postStrip n N) +
                  weightedRun n C fuel L + weightedRun n C fuel R := hRun
            _ = weightedStripContribution n N +
                  weightedBranchPolygon n (postStrip n N) +
                  Node.weightedRegionSpec n L +
                  Node.weightedRegionSpec n R := by
                    rw [ih L hLeft, ih R hRight]
            _ = Node.weightedRegionSpec n N := by
                  rw [hStrip, hBranch]
                  ring


/-!
## Leaf-certificate bridge for the weighted HKA estimates

The spine HKA lemmas give the sharper coefficient 39/250.  The
post-strip corner argument only asks for 2/5, so we weaken that
coefficient here and keep the original corner proof as the single source
of the boundary inequalities.
-/

/-- The 39/250 spine bound is stronger than the 2/5 corner hypothesis. -/
theorem weightedRun_K_bound_weaken
    (K z : ℝ) (hz : 0 ≤ z)
    (hK : K ≤ (39 / 250 : ℝ) * z) :
    K ≤ (2 / 5 : ℝ) * z := by
  nlinarith

/--
Build the terminal weighted-run certificate directly from the sharper
39/250, 4/5 spine estimates.
-/
theorem weightedRunCertificate_terminal_of_spines_weightedHKA
    (n C fuel : ℕ) (N : Node)
    (hInv : WeightedRunInvariant n N)
    (hstep : ∃ k, step n C N = .leaf .terminal k)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (39 / 250 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (39 / 250 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n) :
    WeightedRunCertificate n C (fuel + 1) N := by
  have hKL' : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) := by
    intro j hj
    exact weightedRun_K_bound_weaken _ _ (Real.sqrt_nonneg _)
      (hKL j hj)
  have hKR' : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) := by
    intro j hj
    exact weightedRun_K_bound_weaken _ _ (Real.sqrt_nonneg _)
      (hKR j hj)
  have hCorners :=
    weightedRun_postStripCorners_of_spines n N NL NR mL mR jL jR SL SR
      hNL hjL hNR hjR eL gL eR gwR hBoxLPost hBoxRPost
      hKL' hAL hKR' hAR hn
  exact WeightedRunCertificate.terminal hInv hstep
    (fun _ => hCorners.1) (fun _ => hCorners.2)

/-- Fallback counterpart of the terminal weighted-HKA spine constructor. -/
theorem weightedRunCertificate_fallback_of_spines_weightedHKA
    (n C fuel : ℕ) (N : Node)
    (hInv : WeightedRunInvariant n N)
    (hstep : ∃ r k, step n C N = .leaf (.fallback r) k)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (39 / 250 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (39 / 250 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n) :
    WeightedRunCertificate n C (fuel + 1) N := by
  have hKL' : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) := by
    intro j hj
    exact weightedRun_K_bound_weaken _ _ (Real.sqrt_nonneg _)
      (hKL j hj)
  have hKR' : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) := by
    intro j hj
    exact weightedRun_K_bound_weaken _ _ (Real.sqrt_nonneg _)
      (hKR j hj)
  have hCorners :=
    weightedRun_postStripCorners_of_spines n N NL NR mL mR jL jR SL SR
      hNL hjL hNR hjR eL gL eR gwR hBoxLPost hBoxRPost
      hKL' hAL hKR' hAR hn
  exact WeightedRunCertificate.fallback hInv hstep
    (fun _ => hCorners.1) (fun _ => hCorners.2)



/--
Build a weighted branch certificate directly from the sharper 39/250
spine estimates.  This is the branch counterpart of the terminal/fallback
weighted-HKA adapters above.
-/
theorem weightedRunCertificate_branch_of_spines_weightedHKA
    (n C fuel : ℕ) (N L R : Node)
    (hInv : WeightedRunInvariant n N)
    (k : ℕ)
    (hstep : step n C N = .branch k L R)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (39 / 250 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (39 / 250 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n)
    (hLeft : WeightedRunCertificate n C fuel L)
    (hRight : WeightedRunCertificate n C fuel R) :
    WeightedRunCertificate n C (fuel + 1) N := by
  have hKL' : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) := by
    intro j hj
    exact weightedRun_K_bound_weaken _ _ (Real.sqrt_nonneg _)
      (hKL j hj)
  have hKR' : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) := by
    intro j hj
    exact weightedRun_K_bound_weaken _ _ (Real.sqrt_nonneg _)
      (hKR j hj)
  exact weightedRunCertificate_branch_of_spines_auto
    n C fuel N L R hInv k hstep NL NR mL mR jL jR SL SR
    hNL hjL hNR hjR eL gL eR gwR hBoxLPost hBoxRPost
    hKL' hAL hKR' hAR hn hLeft hRight


/--
Parent-entry branch constructor with the sharper weighted HKA estimates.
This is the adapter for the two-generation first-curvature-crossing
theorems: those theorems prove the coefficient 39/250, while the
geometric partition argument only needs the weaker coefficient 2/5.
-/
theorem weightedRunCertificate_branch_from_parent_weightedHKA
    (n C fuel : ℕ) (N2 N L R : Node)
    (hInv : WeightedRunInvariant n N)
    (k : ℕ)
    (hstep : step n C N = .branch k L R)
    (hn : 0 < n) (hI2 : OffInv n N2) (hp2 : 0 < N2.F.p)
    (hκ : (N2.F.D : ℝ) ≤
      (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)))
    (uR vR4 vR5 : ℕ) (huR : 0 < uR) (hvR4 : 0 < vR4)
    (hRawR : uR + N2.c1 = N2.u4Raw n)
    (hV4R : (N2.Vfloor n uR).toNat = vR4)
    (hV5R : (N2.Vfloor n (uR + 1)).toNat = vR5)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL0 : NL 0 = N2.child2 (uR + 1 + vR5) vR5)
    (hNR0 : NR 0 = N2.child1 uR (uR + vR4))
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (39 / 250 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (39 / 250 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hLeft : WeightedRunCertificate n C fuel L)
    (hRight : WeightedRunCertificate n C fuel R) :
    WeightedRunCertificate n C (fuel + 1) N := by
  have hKL' : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) := by
    intro j hj
    exact weightedRun_K_bound_weaken _ _ (Real.sqrt_nonneg _)
      (hKL j hj)
  have hKR' : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) := by
    intro j hj
    exact weightedRun_K_bound_weaken _ _ (Real.sqrt_nonneg _)
      (hKR j hj)
  exact weightedRunCertificate_branch_from_parent_auto
    n C fuel N2 N L R hInv k hstep hn hI2 hp2 hκ
    uR vR4 vR5 huR hvR4 hRawR hV4R hV5R
    NL NR mL mR jL jR SL SR hNL0 hNR0 hNL hjL hNR hjR
    hBoxLPost hBoxRPost hKL' hAL hKR' hAR hLeft hRight



/-!
## Complexity bridge to the unweighted recursion tally

The weighted evaluator uses closed formulas for strips and branch polygons.
Its only loops whose lengths depend on node dimensions are the terminal and
fallback row/column sums.  The operation model below charges one local
arithmetic operation at each active node plus the exact number of iterations
in those sums.  A node that is already empty at entry has no region work.
This models the recursion in weighted_sladkey.py; it is separate from the
integer value returned by weightedRun.
-/

/-- Number of pointwise row/column iterations in the weighted recursion. -/
def weightedRunAxisWork (n C : ℕ) : ℕ → Node → ℕ
  | 0, _ => 0
  | fuel + 1, N =>
      match step n C N with
      | .leaf .empty _ => 0
      | .leaf .terminal _ =>
          if (postStrip n N).w ≤ C then (postStrip n N).w
          else (postStrip n N).h
      | .leaf (.fallback _) _ =>
          min (postStrip n N).w (postStrip n N).h
      | .branch _ L R =>
          weightedRunAxisWork n C fuel L +
            weightedRunAxisWork n C fuel R

/-- A terminal node's selected summation axis plus its local operation. -/
private theorem step_terminal_axis_cost
    (n C : ℕ) (N : Node) (w : ℕ)
    (h : step n C N = .leaf .terminal w) :
    1 + (if (postStrip n N).w ≤ C then (postStrip n N).w
      else (postStrip n N).h) = w := by
  let P : Node := postStrip n N
  have hcore : stepCore n C P = .leaf .terminal w := by
    unfold step at h
    split_ifs at h
    · cases h
    · cases h
    · cases h
    · simpa [P] using h
  by_cases hw : P.w ≤ C
  · have hcost : 1 + P.w = w := by
      simpa [stepCore, hw] using hcore
    simpa [P, hw] using hcost
  · by_cases hh : P.h ≤ C
    · have hcost : 1 + P.h = w := by
        simpa [stepCore, hw, hh] using hcore
      simpa [P, hw] using hcost
    · have hfalse : False := by
        unfold stepCore at hcore
        simp only [if_neg hw, if_neg hh] at hcore
        split_ifs at hcore <;> cases hcore
      exact hfalse.elim

/--
The weighted recursive dimension-dependent operation count.  The row and
column strips are closed-form constant-time expressions, so empty nodes
contribute no dimension-dependent operations.  Terminal and fallback nodes
charge their axis loops; each branch charges one local polygon operation.
-/
def weightedRunOperationCount (n C : ℕ) : ℕ → Node → ℕ
  | 0, _ => 0
  | fuel + 1, N =>
      match step n C N with
      | .leaf .empty w => w
      | .leaf .terminal _ =>
          1 + (if (postStrip n N).w ≤ C then (postStrip n N).w
            else (postStrip n N).h)
      | .leaf (.fallback _) _ =>
          1 + min (postStrip n N).w (postStrip n N).h
      | .branch _ L R =>
          1 + weightedRunOperationCount n C fuel L +
            weightedRunOperationCount n C fuel R

/--
The weighted recursion's complete operation count is bounded by the
unweighted recursion's work tally.  The two evaluators use the same step
tree, and every variable-length weighted loop is charged by the corresponding
terminal/fallback leaf in run.
-/
theorem weightedRunOperationCount_eq_runWork
    (n C : ℕ) :
    ∀ (fuel : ℕ) (N : Node),
      weightedRunOperationCount n C fuel N = (run n C fuel N).work := by
  intro fuel
  induction fuel with
  | zero =>
      intro N
      simp [weightedRunOperationCount, run]
  | succ fuel ih =>
      intro N
      rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
      · cases k with
        | empty =>
            simp [weightedRunOperationCount, run, hs]
        | terminal =>
            have hcost := step_terminal_axis_cost n C N w hs
            simpa [weightedRunOperationCount, run, hs] using hcost
        | fallback r =>
            have hfb := step_fallback n C N r w hs
            have hcost :
                1 + min (postStrip n N).w (postStrip n N).h = w :=
              hfb.1.symm
            simpa [weightedRunOperationCount, run, hs] using hcost
      · have hBranch := step_branch_work n C N L R w hs
        subst w
        calc
          weightedRunOperationCount n C (fuel + 1) N =
              1 + weightedRunOperationCount n C fuel L +
                weightedRunOperationCount n C fuel R := by
                  simp [weightedRunOperationCount, hs]
          _ = 1 + (run n C fuel L).work +
                (run n C fuel R).work := by
                  rw [ih L, ih R]
          _ = (run n C (fuel + 1) N).work := by
                  rw [run_succ_branch n C fuel N L R 1 hs]
                  simp [Tally.add_work]

/-- The equality above also gives the upper bound used by the root-loop estimates. -/
theorem weightedRunOperationCount_le_runWork
    (n C : ℕ) :
    ∀ (fuel : ℕ) (N : Node),
      weightedRunOperationCount n C fuel N ≤ (run n C fuel N).work := by
  intro fuel N
  exact Nat.le_of_eq (weightedRunOperationCount_eq_runWork n C fuel N)

/-- Summed form: all weighted recursive calls together are bounded by run.work. -/
theorem weightedRunOperationCount_sum_le_runWork
    (n C fuel : ℕ) (root : ℕ → Node) (rs : Finset ℕ) :
    (∑ s ∈ rs, weightedRunOperationCount n C fuel (root s)) ≤
      ∑ s ∈ rs, (run n C fuel (root s)).work := by
  apply Finset.sum_le_sum
  intro s hs
  exact weightedRunOperationCount_le_runWork n C fuel (root s)

/-- The row/column loop count alone is also bounded by run.work. -/
theorem weightedRunAxisWork_le_runWork
    (n C : ℕ) :
    ∀ (fuel : ℕ) (N : Node),
      weightedRunAxisWork n C fuel N ≤ (run n C fuel N).work := by
  intro fuel
  induction fuel with
  | zero =>
      intro N
      simp [weightedRunAxisWork, run]
  | succ fuel ih =>
      intro N
      rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
      · cases k with
        | empty =>
            simp [weightedRunAxisWork, run, hs]
        | terminal =>
            have hcost := step_terminal_axis_cost n C N w hs
            have hAxis :
                (if (postStrip n N).w ≤ C then (postStrip n N).w
                  else (postStrip n N).h) ≤ w := by omega
            simpa [weightedRunAxisWork, run, hs] using hAxis
        | fallback r =>
            have hfb := step_fallback n C N r w hs
            have hAxis :
                min (postStrip n N).w (postStrip n N).h ≤ w := by omega
            simpa [weightedRunAxisWork, run, hs] using hAxis
      · have hBranch := step_branch_work n C N L R w hs
        subst w
        rw [run_succ_branch n C fuel N L R 1 hs]
        have hL := ih L
        have hR := ih R
        simp [weightedRunAxisWork, hs, Tally.add_work]
        omega


/--
The Python SR routine returns zero immediately when either node dimension is
zero.  The weighted evaluator does the same: no strip or recursive region is
visited, and the exact lattice region is empty.  This handles top-loop
mediants whose Farey rectangle degenerates to a line or a point, without
requiring the positive-dimension recursion certificate.
-/
theorem weightedRun_eq_regionSpec_of_emptyDimension
    (n C fuel : ℕ) (N : Node)
    (hEmpty : N.w = 0 ∨ N.h = 0) :
    weightedRun n C fuel N = Node.weightedRegionSpec n N := by
  have hRun : weightedRun n C fuel N = 0 := by
    cases fuel with
    | zero => rfl
    | succ fuel =>
        simp [weightedRun, step, hEmpty, weightedStripContribution]
  have hRegion : Node.weightedRegionSpec n N = 0 := by
    unfold Node.weightedRegionSpec Node.weightedPointSet
    rcases hEmpty with hw | hh
    · simp [hw]
    · simp [hh]
  exact hRun.trans hRegion.symm


end Sladkey
end DirichletDivisor
