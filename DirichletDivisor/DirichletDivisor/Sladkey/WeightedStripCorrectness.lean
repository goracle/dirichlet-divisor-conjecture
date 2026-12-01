import DirichletDivisor.Sladkey.WeightedTangentGeometry
import DirichletDivisor.Sladkey.WeightedStripProofs

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

private theorem weightedRegionSpec_zero_of_width_zero
    (n : ℕ) (N : Node) (hw : N.w = 0) :
    Node.weightedRegionSpec n N = 0 := by
  simp [Node.weightedRegionSpec, Node.weightedPointSet, hw]

private theorem weightedRegionSpec_zero_of_height_zero
    (n : ℕ) (N : Node) (hh : N.h = 0) :
    Node.weightedRegionSpec n N = 0 := by
  simp [Node.weightedRegionSpec, Node.weightedPointSet, hh]

/-- The vertical span box is unchanged when the first row is removed. -/
private theorem weightedBoxAt'_strip1_local
    (n : ℕ) (N : Node) (hh : 1 ≤ N.h) :
    BoxAt' n (strip1 n N) ↔ BoxAt' n N := by
  unfold BoxAt' strip1
  split_ifs with h
  · have hcast :
        ((N.h - 1 : ℕ) : ℤ) + ((N.c2 + 1 : ℕ) : ℤ) =
          (N.h : ℤ) + (N.c2 : ℤ) := by
      rw [Nat.cast_sub hh]
      push_cast
      omega
    simp only [Node.F, Node.h, Node.c2]
    rw [hcast]
  · rfl

/--
The column-strip conservation identity with its endpoint test built in.
The span box and OffInv hypotheses turn the endpoint test into feasibility
of the complete first column.
-/
private theorem weightedRegionSpec_eq_columnStripContribution
    (n : ℕ) (N : Node)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hp : 0 < N.F.p) (hI : OffInv n N) (hBox' : BoxAt' n N) :
    Node.weightedRegionSpec n N =
      (if N.H 1 N.h ≤ (n : ℤ) then weightedColU1 n N else 0) +
        Node.weightedRegionSpec n (strip2 n N) := by
  by_cases hcol : N.H 1 N.h ≤ (n : ℤ)
  · have hcolUnder :=
      weightedStrip2_column_under_of_endpoint n N hw hh hp hI hBox' hcol
    rw [weightedRegionSpec_eq_col_add_strip2 n N hw hh hcolUnder]
    simp [hcol]
  · have hP2 : strip2 n N = N := by
      simp [strip2, hcol]
    simp [hP2, hcol]

/--
The first two strips remove exactly the weighted contribution recorded by
weightedStripContribution. Thus this part of weightedRun is an exact
partition of the node's finite weighted region.
-/
theorem weightedRegionSpec_eq_stripContribution_add_postStrip
    (n : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hw : 0 < N.w) (hh : 0 < N.h) :
    Node.weightedRegionSpec n N =
      weightedStripContribution n N +
        Node.weightedRegionSpec n (postStrip n N) := by
  classical
  let P1 : Node := strip1 n N
  by_cases hrow : N.H N.w 1 ≤ (n : ℤ)
  · have hrowUnder :=
      weightedStrip1_row_under_of_endpoint n N hw hh hq hI hBox hrow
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
          Node.weightedRegionSpec n P1 = 0 :=
        weightedRegionSpec_zero_of_height_zero n P1 hP1zero
      have hPostRegion :
          Node.weightedRegionSpec n (postStrip n N) = 0 :=
        weightedRegionSpec_zero_of_height_zero n (postStrip n N) hPostZero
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
        rfl
      have hIP1 : OffInv n P1 := by
        exact strip1_inv n N hI
      have hP1F : P1.F = N.F := by
        change (strip1 n N).F = N.F
        unfold strip1
        rw [if_pos hrow]
        rfl
      have hp1 : 0 < P1.F.p := by
        rw [hP1F]
        exact hp
      have hBoxP1' : BoxAt' n P1 :=
        (weightedBoxAt'_strip1_local n N (by omega)).mpr hBox'
      have hColEq :=
        weightedRegionSpec_eq_columnStripContribution n P1
          (by rw [hP1w]; exact hw)
          hP1pos hp1 hIP1 hBoxP1'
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
    have hBoxP1' : BoxAt' n P1 := by
      rw [hP1]
      exact hBox'
    have hColEq :=
      weightedRegionSpec_eq_columnStripContribution n P1
        (by rw [hP1]; exact hw)
        (by rw [hP1]; exact hh) hp1 hIP1 hBoxP1'
    have hStrip :
        weightedStripContribution n N =
          (if N.H 1 N.h ≤ (n : ℤ) then weightedColU1 n N else 0) := by
      simp [weightedStripContribution, hw.ne', hh.ne',
        P1, hrow, hP1]
    simpa [postStrip, P1, hP1, hStrip] using hColEq

end Sladkey
end DirichletDivisor
