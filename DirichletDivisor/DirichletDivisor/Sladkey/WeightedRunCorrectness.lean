import DirichletDivisor.Sladkey.WeightedStripCorrectness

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
    have hEq : step n C N = .leaf .empty 1 := by
      simp [step, hNne, hs]
    exact hnotEmpty 1 (hstep.symm.trans hEq)
  have hPostNe :
      ¬ ((postStrip n N).w = 0 ∨ (postStrip n N).h = 0) := by
    intro hp
    have hEq : step n C N = .leaf .empty 2 := by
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
        ∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n N).w,
          (n : ℤ) < (postStrip n N).H u ((postStrip n N).h + 1))
      (hUOutside : C < (postStrip n N).w →
        ∀ v ∈ Finset.Icc (1 : ℕ) (postStrip n N).h,
          (n : ℤ) < (postStrip n N).H ((postStrip n N).w + 1) v) :
      WeightedRunCertificate n C (fuel + 1) N
  | fallback {fuel : ℕ} {N : Node}
      (hInv : WeightedRunInvariant n N)
      (hstep : ∃ r k, step n C N = .leaf (.fallback r) k)
      (hVOutside : (postStrip n N).w ≤ (postStrip n N).h →
        ∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n N).w,
          (n : ℤ) < (postStrip n N).H u ((postStrip n N).h + 1))
      (hUOutside : (postStrip n N).h < (postStrip n N).w →
        ∀ v ∈ Finset.Icc (1 : ℕ) (postStrip n N).h,
          (n : ℤ) < (postStrip n N).H ((postStrip n N).w + 1) v) :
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
            weightedTerminalChoice_eq_regionSpec_of_selectedBoundary n C
              (postStrip n N) hPInv.hp hPInv.hq hPInv.hInv
              hPInv.hBox hPInv.hBox'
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
            weightedFallback_eq_regionSpec_of_selectedBoundary n
              (postStrip n N) hPInv.hp hPInv.hq hPInv.hInv
              hPInv.hBox hPInv.hBox'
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

end Sladkey
end DirichletDivisor
