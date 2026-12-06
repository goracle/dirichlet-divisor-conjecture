import DirichletDivisor.Paired.CommonBranch
import DirichletDivisor.Sladkey.WeightedRunCorrectness

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# Bridge from actual recursion branches to paired branch certificates

The recursion's `step_branch_splitCoordinates` theorem extracts the exact
three split coordinates from a genuine `step` branch.  The weighted run
invariant is stable under the initial strips.  Together these facts construct
a `TangentBranchCertificate` for the post-strip node, leaving only the two
outer-edge exclusions as explicit geometric inputs.
-/

/--
Build the exact tangent-branch certificate for the post-strip node from an
actual source-recursion branch.  The two edge inequalities are kept explicit:
they are precisely the boundary hypotheses required by the existing exact
polygon-plus-children theorem.
-/
noncomputable def TangentBranchCertificate.ofStep
    (n C : ℕ) (N L R : Node) (w : ℕ)
    (hRun : WeightedRunInvariant n N)
    (hstep : step n C N = .branch w L R)
    (hTopBase :
      (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h)
    (hRightBase :
      (n : ℤ) < (postStrip n N).H (postStrip n N).w 1) :
    TangentBranchCertificate n (postStrip n N) := by
  classical
  let hcoords := step_branch_splitCoordinates n C N L R w hstep
  let u4 : ℕ := Classical.choose hcoords
  have hcoordsV4 : ∃ v4 v5, 
      0 < u4 ∧ 0 < v4 ∧ 0 < v5 ∧
        u4 + v4 ≤ (postStrip n N).h ∧
        u4 + 1 + v5 ≤ (postStrip n N).w ∧
        u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n ∧
        ((postStrip n N).Vfloor n u4).toNat = v4 ∧
        ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5 :=
    Classical.choose_spec hcoords
  let v4 : ℕ := Classical.choose hcoordsV4
  have hcoordsV5 : ∃ v5,
      0 < u4 ∧ 0 < v4 ∧ 0 < v5 ∧
        u4 + v4 ≤ (postStrip n N).h ∧
        u4 + 1 + v5 ≤ (postStrip n N).w ∧
        u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n ∧
        ((postStrip n N).Vfloor n u4).toNat = v4 ∧
        ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5 :=
    Classical.choose_spec hcoordsV4
  let v5 : ℕ := Classical.choose hcoordsV5
  have hcoordSpec :
      0 < u4 ∧ 0 < v4 ∧ 0 < v5 ∧
        u4 + v4 ≤ (postStrip n N).h ∧
        u4 + 1 + v5 ≤ (postStrip n N).w ∧
        u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n ∧
        ((postStrip n N).Vfloor n u4).toNat = v4 ∧
        ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5 :=
    Classical.choose_spec hcoordsV5
  rcases hcoordSpec with
    ⟨hu4, hv4, hv5, hv6h, hu7w, hu4raw, hV4, hV5⟩
  have hp : 0 < (postStrip n N).F.p := by
    rw [postStrip_F]
    exact hRun.hp
  have hq : 0 < (postStrip n N).F.q := by
    rw [postStrip_F]
    exact hRun.hq
  have hInv : OffInv n (postStrip n N) :=
    postStrip_inv n N hRun.hInv
  have hBox : BoxAt n (postStrip n N) :=
    (weightedBoxAt_postStrip n N
      (Nat.succ_le_of_lt hRun.hw)).2 hRun.hBox
  have hBox' : BoxAt' n (postStrip n N) :=
    (weightedBoxAt'_postStrip n N
      (Nat.succ_le_of_lt hRun.hh)).2 hRun.hBox'
  exact {
    u4 := u4
    v4 := v4
    v5 := v5
    hu4 := hu4
    hv4 := hv4
    hv5 := hv5
    hv6h := hv6h
    hu7w := hu7w
    hu4raw := hu4raw
    hV4 := hV4
    hV5 := hV5
    hp := hp
    hq := hq
    hInv := hInv
    hBox := hBox
    hBox' := hBox'
    hTopBase := hTopBase
    hRightBase := hRightBase
  }

/--
In the no-initial-strip case, the two boundary inequalities needed by the
tangent certificate are automatic.  This is a convenient direct constructor
for branches where neither the first row nor the first column is removed.
-/
noncomputable def TangentBranchCertificate.ofStep_noInitialStrips
    (n C : ℕ) (N L R : Node) (w : ℕ)
    (hRun : WeightedRunInvariant n N)
    (hstep : step n C N = .branch w L R)
    (hNoRow : ¬ N.H N.w 1 ≤ (n : ℤ))
    (hNoColumn :
      ¬ (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ)) :
    TangentBranchCertificate n (postStrip n N) := by
  have hTopBase :=
    weightedPostStrip_topOutside_of_noColumnStrip n N hNoColumn
  have hRightBase :=
    weightedPostStrip_rightOutside_of_noRowStrip n N
      (Nat.succ_le_of_lt hRun.hw) hNoRow
  exact TangentBranchCertificate.ofStep n C N L R w
    hRun hstep hTopBase hRightBase

/--
An actual recursion branch together with its invariant and edge certificates
therefore has the exact post-strip polygon-plus-children decomposition.
-/
theorem regionSpec_decomposition_of_step
    (n C : ℕ) (N L R : Node) (w : ℕ)
    (hRun : WeightedRunInvariant n N)
    (hstep : step n C N = .branch w L R)
    (hTopBase :
      (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h)
    (hRightBase :
      (n : ℤ) < (postStrip n N).H (postStrip n N).w 1) :
    let D := TangentBranchCertificate.ofStep n C N L R w
      hRun hstep hTopBase hRightBase
    Node.weightedRegionSpec n (postStrip n N) =
      D.polygonContribution +
        Node.weightedRegionSpec n D.leftChild +
        Node.weightedRegionSpec n D.rightChild := by
  exact (TangentBranchCertificate.ofStep n C N L R w
    hRun hstep hTopBase hRightBase).regionSpec_decomposition

/--
Paired common-branch recurrence obtained directly from two actual recursion
steps.  Each side supplies the geometric edge certificates needed for its
post-strip decomposition; equality of the parent Farey pairs then ensures
that the paired left children share a Farey pair and likewise on the right.
-/
theorem pairedCommonBranchDifference_of_steps
    (n₀ n₁ C₀ C₁ : ℕ) (N₀ N₁ L₀ R₀ L₁ R₁ : Node)
    (w₀ w₁ : ℕ)
    (hRun₀ : WeightedRunInvariant n₀ N₀)
    (hRun₁ : WeightedRunInvariant n₁ N₁)
    (hstep₀ : step n₀ C₀ N₀ = .branch w₀ L₀ R₀)
    (hstep₁ : step n₁ C₁ N₁ = .branch w₁ L₁ R₁)
    (hTop₀ :
      (n₀ : ℤ) < (postStrip n₀ N₀).H 1 (postStrip n₀ N₀).h)
    (hRight₀ :
      (n₀ : ℤ) < (postStrip n₀ N₀).H (postStrip n₀ N₀).w 1)
    (hTop₁ :
      (n₁ : ℤ) < (postStrip n₁ N₁).H 1 (postStrip n₁ N₁).h)
    (hRight₁ :
      (n₁ : ℤ) < (postStrip n₁ N₁).H (postStrip n₁ N₁).w 1) :
    let D₀ := TangentBranchCertificate.ofStep n₀ C₀ N₀ L₀ R₀ w₀
      hRun₀ hstep₀ hTop₀ hRight₀
    let D₁ := TangentBranchCertificate.ofStep n₁ C₁ N₁ L₁ R₁ w₁
      hRun₁ hstep₁ hTop₁ hRight₁
    Node.weightedRegionSpec n₁ (postStrip n₁ N₁) -
        Node.weightedRegionSpec n₀ (postStrip n₀ N₀) =
      (D₁.polygonContribution - D₀.polygonContribution) +
        (Node.weightedRegionSpec n₁ D₁.leftChild -
          Node.weightedRegionSpec n₀ D₀.leftChild) +
        (Node.weightedRegionSpec n₁ D₁.rightChild -
          Node.weightedRegionSpec n₀ D₀.rightChild) := by
  let D₀ := TangentBranchCertificate.ofStep n₀ C₀ N₀ L₀ R₀ w₀
    hRun₀ hstep₀ hTop₀ hRight₀
  let D₁ := TangentBranchCertificate.ofStep n₁ C₁ N₁ L₁ R₁ w₁
    hRun₁ hstep₁ hTop₁ hRight₁
  change
    Node.weightedRegionSpec n₁ (postStrip n₁ N₁) -
        Node.weightedRegionSpec n₀ (postStrip n₀ N₀) =
      (D₁.polygonContribution - D₀.polygonContribution) +
        (Node.weightedRegionSpec n₁ D₁.leftChild -
          Node.weightedRegionSpec n₀ D₀.leftChild) +
        (Node.weightedRegionSpec n₁ D₁.rightChild -
          Node.weightedRegionSpec n₀ D₀.rightChild)
  exact pairedCommonBranchDifference n₀ n₁
    (postStrip n₀ N₀) (postStrip n₁ N₁) D₀ D₁

 
/--
Two actual branches at the same parent Farey pair produce matching left
child Farey charts and matching right child Farey charts.  The strip maps
preserve the parent Farey pair, so this is the same-child-chart property
needed by the recursive paired traversal.
-/
theorem pairedCommonBranchChildren_sameFarey_of_steps
    (n₀ n₁ C₀ C₁ : ℕ) (N₀ N₁ L₀ R₀ L₁ R₁ : Node)
    (w₀ w₁ : ℕ)
    (hRun₀ : WeightedRunInvariant n₀ N₀)
    (hRun₁ : WeightedRunInvariant n₁ N₁)
    (hstep₀ : step n₀ C₀ N₀ = .branch w₀ L₀ R₀)
    (hstep₁ : step n₁ C₁ N₁ = .branch w₁ L₁ R₁)
    (hTop₀ :
      (n₀ : ℤ) < (postStrip n₀ N₀).H 1 (postStrip n₀ N₀).h)
    (hRight₀ :
      (n₀ : ℤ) < (postStrip n₀ N₀).H (postStrip n₀ N₀).w 1)
    (hTop₁ :
      (n₁ : ℤ) < (postStrip n₁ N₁).H 1 (postStrip n₁ N₁).h)
    (hRight₁ :
      (n₁ : ℤ) < (postStrip n₁ N₁).H (postStrip n₁ N₁).w 1)
    (hF : N₀.F = N₁.F) :
    let D₀ := TangentBranchCertificate.ofStep n₀ C₀ N₀ L₀ R₀ w₀
      hRun₀ hstep₀ hTop₀ hRight₀
    let D₁ := TangentBranchCertificate.ofStep n₁ C₁ N₁ L₁ R₁ w₁
      hRun₁ hstep₁ hTop₁ hRight₁
    D₀.leftChild.F = D₁.leftChild.F ∧
      D₀.rightChild.F = D₁.rightChild.F := by
  let D₀ := TangentBranchCertificate.ofStep n₀ C₀ N₀ L₀ R₀ w₀
    hRun₀ hstep₀ hTop₀ hRight₀
  let D₁ := TangentBranchCertificate.ofStep n₁ C₁ N₁ L₁ R₁ w₁
    hRun₁ hstep₁ hTop₁ hRight₁
  have hFP : (postStrip n₀ N₀).F = (postStrip n₁ N₁).F := by
    rw [postStrip_F, postStrip_F, hF]
  change D₀.leftChild.F = D₁.leftChild.F ∧
    D₀.rightChild.F = D₁.rightChild.F
  exact pairedCommonBranch_childFarey n₀ n₁
    (postStrip n₀ N₀) (postStrip n₁ N₁) D₀ D₁ hFP

end Paired
end DirichletDivisor
