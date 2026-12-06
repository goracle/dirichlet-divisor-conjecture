import DirichletDivisor.Paired.FareyChart

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# Sladkey node regions in a common Farey chart

The paired finite-set identities operate on a rectangle in the original
integer coordinates and cut it by the product of its Farey-chart coordinates.
A Sladkey node stores the same rectangle in shifted local coordinates.
This file identifies the two descriptions, with positivity of the two
Farey-chart coordinates kept as an explicit geometric hypothesis.
-/

/-- The local-coordinate points of a node below an independent product cutoff. -/
def nodeProductPointSet (N : Node) (r : ℤ) : Finset (ℕ × ℕ) :=
  (Finset.Icc 1 N.w ×ˢ Finset.Icc 1 N.h).filter
    (fun p => N.H p.1 p.2 ≤ r)

/-- The same region with a fixed weight parameter, independent of its cutoff. -/
def nodeProductRegionSum (W : ℕ) (N : Node) (r : ℤ) : ℤ :=
  ∑ p ∈ nodeProductPointSet N r,
    (W : ℤ) + 1 - N.H p.1 p.2

/-- The shifted integer-coordinate rectangle underlying a Sladkey node. -/
def nodeChartRectangle (N : Node) : Finset (ℤ × ℤ) :=
  rectangle ((N.c1 : ℤ) + 1) ((N.c1 : ℤ) + (N.w : ℤ))
    ((N.c2 : ℤ) + 1) ((N.c2 : ℤ) + (N.h : ℤ))

/-- The affine map from node-local coordinates to the shifted integer chart. -/
def nodeChartPoint (N : Node) (p : ℕ × ℕ) : ℤ × ℤ :=
  (N.tt p.1, N.ss p.2)

/-- The local-to-chart map is injective, even before imposing the product cut. -/
theorem nodeChartPoint_injective (N : Node) :
    Function.Injective (nodeChartPoint N) := by
  intro p q h
  apply Prod.ext
  · have h1 := congrArg Prod.fst h
    change (p.1 : ℤ) + (N.c1 : ℤ) =
      (q.1 : ℤ) + (N.c1 : ℤ) at h1
    omega
  · have h2 := congrArg Prod.snd h
    change (p.2 : ℤ) + (N.c2 : ℤ) =
      (q.2 : ℤ) + (N.c2 : ℤ) at h2
    omega

/-- Every local point in the node rectangle lies in its shifted chart rectangle. -/
theorem nodeChartPoint_mem_rectangle
    (N : Node) (u v : ℕ)
    (hu : u ∈ Finset.Icc 1 N.w)
    (hv : v ∈ Finset.Icc 1 N.h) :
    nodeChartPoint N (u, v) ∈ nodeChartRectangle N := by
  rcases Finset.mem_Icc.mp hu with ⟨hu1, huw⟩
  rcases Finset.mem_Icc.mp hv with ⟨hv1, hvh⟩
  change
    ((N.c1 : ℤ) + 1 ≤ N.tt u ∧
      N.tt u ≤ (N.c1 : ℤ) + (N.w : ℤ)) ∧
    ((N.c2 : ℤ) + 1 ≤ N.ss v ∧
      N.ss v ≤ (N.c2 : ℤ) + (N.h : ℤ))
  simp only [Node.tt, Node.ss]
  omega

/--
A node's fixed-weight product region is exactly the paired regionSum over
its shifted rectangle in the Farey chart. Positivity of both chart
coordinates is the only extra hypothesis needed to match the product
sublevel predicate.
-/
theorem nodeProductRegionSum_eq_regionSum_of_positive
    (W : ℕ) (N : Node) (r : ℤ)
    (hpos : ∀ u ∈ Finset.Icc 1 N.w,
      ∀ v ∈ Finset.Icc 1 N.h, N.H u v ≤ r →
        1 ≤ N.weightedX u v ∧ 1 ≤ N.weightedY u v) :
    nodeProductRegionSum W N r =
      regionSum (fareyCoord N.F) (nodeChartRectangle N) r
        (fun k => (W : ℤ) + 1 - k) := by
  classical
  unfold nodeProductRegionSum regionSum
  refine Finset.sum_bij
    (fun p _ => nodeChartPoint N p) ?_ ?_ ?_ ?_
  · intro p hp
    change p ∈
      (Finset.Icc 1 N.w ×ˢ Finset.Icc 1 N.h).filter
        (fun p => N.H p.1 p.2 ≤ r) at hp
    rcases Finset.mem_filter.mp hp with ⟨hpbox, hcut⟩
    rcases Finset.mem_product.mp hpbox with ⟨hu, hv⟩
    have hcoordpos := hpos p.1 hu p.2 hv hcut
    have hchart := node_weightedCoordinates_eq_fareyCoord N p.1 p.2
    have hxy :
        N.weightedX p.1 p.2 * N.weightedY p.1 p.2 =
          N.H p.1 p.2 :=
      (Node.H_eq_weightedX_mul_weightedY N p.1 p.2).symm
    apply Finset.mem_filter.mpr
    refine ⟨nodeChartPoint_mem_rectangle N p.1 p.2 hu hv, ?_⟩
    change
      1 ≤ (fareyCoord N.F (nodeChartPoint N p)).1 ∧
      1 ≤ (fareyCoord N.F (nodeChartPoint N p)).2 ∧
      (fareyCoord N.F (nodeChartPoint N p)).1 *
        (fareyCoord N.F (nodeChartPoint N p)).2 ≤ r
    rw [← hchart]
    exact ⟨hcoordpos.1, hcoordpos.2, hxy.trans hcut⟩
  · intro p hp q hq hpq
    exact nodeChartPoint_injective N hpq
  · intro z hz
    rcases Finset.mem_filter.mp hz with ⟨hzbox, hzsub⟩
    have hzrect :
        (N.c1 : ℤ) + 1 ≤ z.1 ∧
          z.1 ≤ (N.c1 : ℤ) + (N.w : ℤ) ∧
        (N.c2 : ℤ) + 1 ≤ z.2 ∧
          z.2 ≤ (N.c2 : ℤ) + (N.h : ℤ) := by
      simpa [nodeChartRectangle, rectangle, Finset.mem_product,
        Finset.mem_Icc] using hzbox
    change
      1 ≤ (fareyCoord N.F z).1 ∧
      1 ≤ (fareyCoord N.F z).2 ∧
      (fareyCoord N.F z).1 * (fareyCoord N.F z).2 ≤ r at hzsub
    let u : ℕ := (z.1 - (N.c1 : ℤ)).toNat
    let v : ℕ := (z.2 - (N.c2 : ℤ)).toNat
    have huNonneg : 0 ≤ z.1 - (N.c1 : ℤ) := by omega
    have hvNonneg : 0 ≤ z.2 - (N.c2 : ℤ) := by omega
    have huCast : (u : ℤ) = z.1 - (N.c1 : ℤ) := by
      dsimp [u]
      exact Int.toNat_of_nonneg huNonneg
    have hvCast : (v : ℤ) = z.2 - (N.c2 : ℤ) := by
      dsimp [v]
      exact Int.toNat_of_nonneg hvNonneg
    have huMem : u ∈ Finset.Icc 1 N.w := by
      apply Finset.mem_Icc.mpr
      constructor <;> omega
    have hvMem : v ∈ Finset.Icc 1 N.h := by
      apply Finset.mem_Icc.mpr
      constructor <;> omega
    have hpoint : nodeChartPoint N (u, v) = z := by
      apply Prod.ext
      · change (u : ℤ) + (N.c1 : ℤ) = z.1
        rw [huCast]
        omega
      · change (v : ℤ) + (N.c2 : ℤ) = z.2
        rw [hvCast]
        omega
    have hchart :
        (N.weightedX u v, N.weightedY u v) = fareyCoord N.F z := by
      calc
        (N.weightedX u v, N.weightedY u v) =
            fareyCoord N.F (nodeChartPoint N (u, v)) :=
          node_weightedCoordinates_eq_fareyCoord N u v
        _ = fareyCoord N.F z := by rw [hpoint]
    have hcut : N.H u v ≤ r := by
      calc
        N.H u v =
            N.weightedX u v * N.weightedY u v :=
          Node.H_eq_weightedX_mul_weightedY N u v
        _ = (fareyCoord N.F z).1 * (fareyCoord N.F z).2 := by
          rw [← hchart]
        _ ≤ r := hzsub.2.2
    refine ⟨(u, v), ?_, hpoint⟩
    unfold nodeProductPointSet
    apply Finset.mem_filter.mpr
    exact ⟨Finset.mem_product.mpr ⟨huMem, hvMem⟩, hcut⟩
  · intro p hp
    have hchart := node_weightedCoordinates_eq_fareyCoord N p.1 p.2
    calc
      (W : ℤ) + 1 - N.H p.1 p.2 =
          (W : ℤ) + 1 -
            N.weightedX p.1 p.2 * N.weightedY p.1 p.2 := by
              rw [Node.H_eq_weightedX_mul_weightedY]
      _ = (W : ℤ) + 1 -
            (fareyCoord N.F (nodeChartPoint N p)).1 *
              (fareyCoord N.F (nodeChartPoint N p)).2 := by
                rw [← hchart]

/-- The standard weighted specification is the diagonal instance W = r = n. -/
theorem weightedRegionSpec_eq_nodeProductRegionSum
    (n : ℕ) (N : Node) :
    Node.weightedRegionSpec n N =
      nodeProductRegionSum n N (n : ℤ) := by
  unfold Node.weightedRegionSpec Node.weightedPointSet
    nodeProductRegionSum nodeProductPointSet
  apply Finset.sum_congr rfl
  intro p hp
  exact weightedPoint_eq_weight n N p.1 p.2

/--
Paired difference for two actual Sladkey node rectangles in a common Farey
chart. The weight parameter W is fixed while the product cutoff changes from
a to b; this is the form needed for a weighted product band.
-/
theorem pairedNodeRegionDifference_identity
    (N₀ N₁ : Node) (W : ℕ) (a b : ℤ) (hab : a ≤ b)
    (hF : N₀.F = N₁.F)
    (hpos₀ : ∀ u ∈ Finset.Icc 1 N₀.w,
      ∀ v ∈ Finset.Icc 1 N₀.h, N₀.H u v ≤ a →
        1 ≤ N₀.weightedX u v ∧ 1 ≤ N₀.weightedY u v)
    (hpos₁ : ∀ u ∈ Finset.Icc 1 N₁.w,
      ∀ v ∈ Finset.Icc 1 N₁.h, N₁.H u v ≤ b →
        1 ≤ N₁.weightedX u v ∧ 1 ≤ N₁.weightedY u v) :
    nodeProductRegionSum W N₁ b -
        nodeProductRegionSum W N₀ a =
      bandSum (fareyCoord N₁.F)
          (nodeChartRectangle N₀ ∩ nodeChartRectangle N₁) a b
          (fun k => (W : ℤ) + 1 - k) +
        regionSum (fareyCoord N₁.F)
          (nodeChartRectangle N₁ \\ nodeChartRectangle N₀) b
          (fun k => (W : ℤ) + 1 - k) -
        regionSum (fareyCoord N₁.F)
          (nodeChartRectangle N₀ \\ nodeChartRectangle N₁) a
          (fun k => (W : ℤ) + 1 - k) := by
  calc
    nodeProductRegionSum W N₁ b -
        nodeProductRegionSum W N₀ a =
      regionSum (fareyCoord N₁.F) (nodeChartRectangle N₁) b
          (fun k => (W : ℤ) + 1 - k) -
        regionSum (fareyCoord N₁.F) (nodeChartRectangle N₀) a
          (fun k => (W : ℤ) + 1 - k) := by
            rw [nodeProductRegionSum_eq_regionSum_of_positive
              W N₁ b hpos₁]
            rw [nodeProductRegionSum_eq_regionSum_of_positive
              W N₀ a hpos₀]
            rw [hF]
    _ = _ :=
      pairedFareyRegionDifference_identity N₁.F
        (nodeChartRectangle N₀) (nodeChartRectangle N₁) a b hab
        (fun k => (W : ℤ) + 1 - k)

end Paired
end DirichletDivisor
