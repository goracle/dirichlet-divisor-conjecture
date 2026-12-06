import DirichletDivisor.Paired.FareyChart
import DirichletDivisor.Sladkey.WeightedTangentGeometry

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# Exact common-branch recurrence for paired Farey states

A certificate records the tangent, floor, and boundary hypotheses under
which the existing weighted Sladkey geometry gives an exact polygon-plus-
children decomposition.  Two certificates at the same Farey node can then
be paired: the polygon difference is local, and the two corresponding child
differences remain in common left and right Farey charts.
-/

/-- Geometric data certifying one exact tangent branch at threshold `n`. -/
structure TangentBranchCertificate (n : ℕ) (N : Node) where
  u4 : ℕ
  v4 : ℕ
  v5 : ℕ
  hu4 : 0 < u4
  hv4 : 0 < v4
  hv5 : 0 < v5
  hv6h : u4 + v4 ≤ N.h
  hu7w : u4 + 1 + v5 ≤ N.w
  hu4raw : u4 + N.c1 = N.u4Raw n
  hV4 : (N.Vfloor n u4).toNat = v4
  hV5 : (N.Vfloor n (u4 + 1)).toNat = v5
  hp : 0 < N.F.p
  hq : 0 < N.F.q
  hInv : OffInv n N
  hBox : BoxAt n N
  hBox' : BoxAt' n N
  hTopBase : (n : ℤ) < N.H 1 N.h
  hRightBase : (n : ℤ) < N.H N.w 1

namespace TangentBranchCertificate

/-- The left child selected by the certified tangent split. -/
def leftChild {n : ℕ} {N : Node}
    (D : TangentBranchCertificate n N) : Node :=
  N.child1 D.u4 (D.u4 + D.v4)

/-- The right child selected by the certified tangent split. -/
def rightChild {n : ℕ} {N : Node}
    (D : TangentBranchCertificate n N) : Node :=
  N.child2 (D.u4 + 1 + D.v5) D.v5

/-- The exact signed-triangle contribution between the two children. -/
def polygonContribution {n : ℕ} {N : Node}
    (D : TangentBranchCertificate n N) : ℤ :=
  weightedPolygonN n N
    (polygonNMoments D.u4 D.v4 (D.u4 + 1) D.v5)

/--
The certified node region is exactly the middle polygon plus its two
recursive child regions.
-/
theorem regionSpec_decomposition {n : ℕ} {N : Node}
    (D : TangentBranchCertificate n N) :
    Node.weightedRegionSpec n N =
      D.polygonContribution +
        Node.weightedRegionSpec n D.leftChild +
        Node.weightedRegionSpec n D.rightChild := by
  exact weightedRegionSpec_branch_eq_children_of_shifted_tangent
    n N D.u4 D.v4 D.v5
    D.hu4 D.hv4 D.hv5 D.hv6h D.hu7w D.hu4raw D.hV4 D.hV5
    D.hp D.hq D.hInv D.hBox D.hBox' D.hTopBase D.hRightBase

@[simp] theorem leftChild_F {n : ℕ} {N : Node}
    (D : TangentBranchCertificate n N) :
    D.leftChild.F = N.F.leftChild := rfl

@[simp] theorem rightChild_F {n : ℕ} {N : Node}
    (D : TangentBranchCertificate n N) :
    D.rightChild.F = N.F.rightChild := rfl

/--
The left child's Farey-chart point is the same original lattice point as
its image in the parent chart.  This is the coordinate-level compatibility
needed to recurse on paired left children.
-/
theorem leftChild_chart_eq_parent {n : ℕ} {N : Node}
    (D : TangentBranchCertificate n N)
    (u v : ℕ) (hu : u ≤ D.u4) :
    fareyCoord D.leftChild.F
        (D.leftChild.tt u, D.leftChild.ss v) =
      fareyCoord N.F
        (N.tt u, N.ss (v + (D.u4 + D.v4) - u)) := by
  have hu4v6 : D.u4 ≤ D.u4 + D.v4 := by omega
  calc
    fareyCoord D.leftChild.F
        (D.leftChild.tt u, D.leftChild.ss v) =
        (D.leftChild.weightedX u v,
          D.leftChild.weightedY u v) :=
      (node_weightedCoordinates_eq_fareyCoord D.leftChild u v).symm
    _ = (N.weightedX u (v + (D.u4 + D.v4) - u),
          N.weightedY u (v + (D.u4 + D.v4) - u)) := by
      exact Prod.ext
        (Node.child1_weightedX N D.u4 (D.u4 + D.v4) u v hu hu4v6)
        (Node.child1_weightedY N D.u4 (D.u4 + D.v4) u v hu hu4v6)
    _ = fareyCoord N.F
        (N.tt u, N.ss (v + (D.u4 + D.v4) - u)) :=
      node_weightedCoordinates_eq_fareyCoord N u
        (v + (D.u4 + D.v4) - u)

/--
The right child's Farey-chart point is the same original lattice point as
its image in the parent chart.  This is the corresponding identity for
paired right children.
-/
theorem rightChild_chart_eq_parent {n : ℕ} {N : Node}
    (D : TangentBranchCertificate n N)
    (u v : ℕ) (hv : v ≤ D.v5) :
    fareyCoord D.rightChild.F
        (D.rightChild.tt u, D.rightChild.ss v) =
      fareyCoord N.F
        (N.tt (u + (D.u4 + 1 + D.v5) - v), N.ss v) := by
  let u7 : ℕ := D.u4 + 1 + D.v5
  have hv5u7 : D.v5 ≤ u7 := by
    dsimp [u7]
    omega
  calc
    fareyCoord D.rightChild.F
        (D.rightChild.tt u, D.rightChild.ss v) =
        (D.rightChild.weightedX u v,
          D.rightChild.weightedY u v) :=
      (node_weightedCoordinates_eq_fareyCoord D.rightChild u v).symm
    _ = (N.weightedX (u + u7 - v) v,
          N.weightedY (u + u7 - v) v) := by
      exact Prod.ext
        (Node.child2_weightedX N u7 D.v5 u v hv hv5u7)
        (Node.child2_weightedY N u7 D.v5 u v hv hv5u7)
    _ = fareyCoord N.F
        (N.tt (u + u7 - v), N.ss v) :=
      node_weightedCoordinates_eq_fareyCoord N (u + u7 - v) v

end TangentBranchCertificate

/--
Exact paired common-branch recurrence.  Each endpoint node is split into
its own middle polygon and its two children, so subtracting the two exact
identities leaves one polygon difference and one difference for each child.
-/
theorem pairedCommonBranchDifference
    (n₀ n₁ : ℕ) (N₀ N₁ : Node)
    (D₀ : TangentBranchCertificate n₀ N₀)
    (D₁ : TangentBranchCertificate n₁ N₁) :
    Node.weightedRegionSpec n₁ N₁ -
        Node.weightedRegionSpec n₀ N₀ =
      (D₁.polygonContribution - D₀.polygonContribution) +
        (Node.weightedRegionSpec n₁ D₁.leftChild -
          Node.weightedRegionSpec n₀ D₀.leftChild) +
        (Node.weightedRegionSpec n₁ D₁.rightChild -
          Node.weightedRegionSpec n₀ D₀.rightChild) := by
  rw [D₁.regionSpec_decomposition, D₀.regionSpec_decomposition]
  ring

/--
When the parent Farey pair is common, the paired left children have the
same Farey pair, and so do the paired right children.  Together with the
chart transport lemmas above, this is the exact common-chart invariant for
a paired recursive step.
-/
theorem pairedCommonBranch_childFarey
    (n₀ n₁ : ℕ) (N₀ N₁ : Node)
    (D₀ : TangentBranchCertificate n₀ N₀)
    (D₁ : TangentBranchCertificate n₁ N₁)
    (hF : N₀.F = N₁.F) :
    D₀.leftChild.F = D₁.leftChild.F ∧
      D₀.rightChild.F = D₁.rightChild.F := by
  constructor
  · calc
      D₀.leftChild.F = N₀.F.leftChild :=
        D₀.leftChild_F
      _ = N₁.F.leftChild := by rw [hF]
      _ = D₁.leftChild.F := D₁.leftChild_F.symm
  · calc
      D₀.rightChild.F = N₀.F.rightChild :=
        D₀.rightChild_F
      _ = N₁.F.rightChild := by rw [hF]
      _ = D₁.rightChild.F := D₁.rightChild_F.symm

end Paired
end DirichletDivisor
