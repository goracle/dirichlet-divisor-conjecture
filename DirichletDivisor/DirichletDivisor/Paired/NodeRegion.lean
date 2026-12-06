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

/-- Number of local node points below a product cutoff. -/
def nodeProductPointCount (N : Node) (r : ℤ) : ℕ :=
  (nodeProductPointSet N r).card

/-- The same region with a fixed weight parameter, independent of its cutoff. -/
def nodeProductRegionSum (W : ℕ) (N : Node) (r : ℤ) : ℤ :=
  Finset.sum (nodeProductPointSet N r)
    (fun (p : ℕ × ℕ) => (W : ℤ) + 1 - N.H p.1 p.2)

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
  simp only [nodeChartPoint, nodeChartRectangle, rectangle,
    Finset.mem_product, Finset.mem_Icc, Node.tt, Node.ss]
  omega

/-- Membership in the node's product point set, spelled out. -/
theorem mem_nodeProductPointSet (N : Node) (r : ℤ) (p : ℕ × ℕ) :
    p ∈ nodeProductPointSet N r ↔
      (p.1 ∈ Finset.Icc 1 N.w ∧ p.2 ∈ Finset.Icc 1 N.h) ∧
        N.H p.1 p.2 ≤ r := by
  unfold nodeProductPointSet
  rw [Finset.mem_filter, Finset.mem_product]

/-- First Farey-chart coordinate of a chart point is the node's `weightedX`. -/
theorem fareyCoord_nodeChartPoint_fst (N : Node) (p : ℕ × ℕ) :
    (fareyCoord N.F (nodeChartPoint N p)).1 = N.weightedX p.1 p.2 := rfl

/-- Second Farey-chart coordinate of a chart point is the node's `weightedY`. -/
theorem fareyCoord_nodeChartPoint_snd (N : Node) (p : ℕ × ℕ) :
    (fareyCoord N.F (nodeChartPoint N p)).2 = N.weightedY p.1 p.2 := rfl

/-- The local hyperbola expression is the product of the chart coordinates. -/
theorem node_H_eq_chartProduct (N : Node) (p : ℕ × ℕ) :
    N.H p.1 p.2 =
      (fareyCoord N.F (nodeChartPoint N p)).1 *
        (fareyCoord N.F (nodeChartPoint N p)).2 := rfl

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
    (fun (p : ℕ × ℕ) (_hp : p ∈ nodeProductPointSet N r) =>
      nodeChartPoint N p) ?_ ?_ ?_ ?_
  · intro p hp
    obtain ⟨⟨hu, hv⟩, hcut⟩ := (mem_nodeProductPointSet N r p).mp hp
    have hcoordpos := hpos p.1 hu p.2 hv hcut
    refine Finset.mem_filter.mpr ⟨nodeChartPoint_mem_rectangle N p.1 p.2 hu hv, ?_⟩
    unfold inProductSublevel
    rw [fareyCoord_nodeChartPoint_fst, fareyCoord_nodeChartPoint_snd]
    exact ⟨hcoordpos.1, hcoordpos.2,
      (Node.H_eq_weightedX_mul_weightedY N p.1 p.2).symm.trans_le hcut⟩
  · intro p _hp q _hq hpq
    exact nodeChartPoint_injective N hpq
  · intro z hz
    obtain ⟨hzbox, hzsub⟩ := Finset.mem_filter.mp hz
    simp only [nodeChartRectangle, rectangle, Finset.mem_product,
      Finset.mem_Icc] at hzbox
    obtain ⟨⟨hz1, hz2⟩, hz3, hz4⟩ := hzbox
    obtain ⟨u, hu⟩ : ∃ u : ℕ, (u : ℤ) = z.1 - (N.c1 : ℤ) :=
      ⟨(z.1 - (N.c1 : ℤ)).toNat, Int.toNat_of_nonneg (by omega)⟩
    obtain ⟨v, hv⟩ : ∃ v : ℕ, (v : ℤ) = z.2 - (N.c2 : ℤ) :=
      ⟨(z.2 - (N.c2 : ℤ)).toNat, Int.toNat_of_nonneg (by omega)⟩
    have huMem : u ∈ Finset.Icc 1 N.w := by
      apply Finset.mem_Icc.mpr
      constructor <;> omega
    have hvMem : v ∈ Finset.Icc 1 N.h := by
      apply Finset.mem_Icc.mpr
      constructor <;> omega
    have hpoint : nodeChartPoint N (u, v) = z := by
      apply Prod.ext
      · change (u : ℤ) + (N.c1 : ℤ) = z.1
        omega
      · change (v : ℤ) + (N.c2 : ℤ) = z.2
        omega
    have hH := node_H_eq_chartProduct N (u, v)
    rw [hpoint] at hH
    have hcut : N.H u v ≤ r := by
      calc N.H u v
          = (fareyCoord N.F z).1 * (fareyCoord N.F z).2 := hH
        _ ≤ r := hzsub.2.2
    refine ⟨(u, v), ?_, hpoint⟩
    exact (mem_nodeProductPointSet N r (u, v)).mpr
      ⟨⟨huMem, hvMem⟩, hcut⟩
  · intro p _hp
    exact congrArg (fun k : ℤ => (W : ℤ) + 1 - k) (node_H_eq_chartProduct N p)

/--
Changing only the additive weight parameter adds the same constant at every
point of the retained product region.
-/
theorem nodeProductRegionSum_changeWeight
    (W₀ W₁ : ℕ) (N : Node) (r : ℤ) :
    nodeProductRegionSum W₁ N r - nodeProductRegionSum W₀ N r =
      ((W₁ : ℤ) - (W₀ : ℤ)) * (nodeProductPointCount N r : ℤ) := by
  classical
  unfold nodeProductRegionSum
  change
    Finset.sum (nodeProductPointSet N r)
        (fun (p : ℕ × ℕ) => (W₁ : ℤ) + 1 - N.H p.1 p.2) -
      Finset.sum (nodeProductPointSet N r)
        (fun (p : ℕ × ℕ) => (W₀ : ℤ) + 1 - N.H p.1 p.2) =
      ((W₁ : ℤ) - (W₀ : ℤ)) *
        (nodeProductPointCount N r : ℤ)
  rw [← Finset.sum_sub_distrib]
  calc
    Finset.sum (nodeProductPointSet N r)
        (fun (p : ℕ × ℕ) =>
          ((W₁ : ℤ) + 1 - N.H p.1 p.2) -
            ((W₀ : ℤ) + 1 - N.H p.1 p.2)) =
      Finset.sum (nodeProductPointSet N r)
        (fun (_p : ℕ × ℕ) => (W₁ : ℤ) - (W₀ : ℤ)) := by
          apply Finset.sum_congr rfl
          intro p hp
          ring
    _ = ((W₁ : ℤ) - (W₀ : ℤ)) *
          (nodeProductPointCount N r : ℤ) := by
            simp [nodeProductPointCount, Finset.sum_const, mul_comm]
            <;> ring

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
          (nodeChartRectangle N₁ \ nodeChartRectangle N₀) b
          (fun k => (W : ℤ) + 1 - k) -
        regionSum (fareyCoord N₁.F)
          (nodeChartRectangle N₀ \ nodeChartRectangle N₁) a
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

/--
The paired identity also compares the actual weighted specifications at two
different thresholds. Since their additive weights are n₁+1 and n₀+1,
respectively, the low region contributes the exact cardinality correction.
-/
theorem pairedWeightedRegionSpecDifference_identity
    (n₀ n₁ : ℕ) (N₀ N₁ : Node) (h₀₁ : n₀ ≤ n₁)
    (hF : N₀.F = N₁.F)
    (hpos₀ : ∀ u ∈ Finset.Icc 1 N₀.w,
      ∀ v ∈ Finset.Icc 1 N₀.h, N₀.H u v ≤ (n₀ : ℤ) →
        1 ≤ N₀.weightedX u v ∧ 1 ≤ N₀.weightedY u v)
    (hpos₁ : ∀ u ∈ Finset.Icc 1 N₁.w,
      ∀ v ∈ Finset.Icc 1 N₁.h, N₁.H u v ≤ (n₁ : ℤ) →
        1 ≤ N₁.weightedX u v ∧ 1 ≤ N₁.weightedY u v) :
    Node.weightedRegionSpec n₁ N₁ -
        Node.weightedRegionSpec n₀ N₀ =
      (bandSum (fareyCoord N₁.F)
          (nodeChartRectangle N₀ ∩ nodeChartRectangle N₁)
          (n₀ : ℤ) (n₁ : ℤ)
          (fun k => (n₁ : ℤ) + 1 - k) +
        regionSum (fareyCoord N₁.F)
          (nodeChartRectangle N₁ \ nodeChartRectangle N₀) (n₁ : ℤ)
          (fun k => (n₁ : ℤ) + 1 - k) -
        regionSum (fareyCoord N₁.F)
          (nodeChartRectangle N₀ \ nodeChartRectangle N₁) (n₀ : ℤ)
          (fun k => (n₁ : ℤ) + 1 - k)) +
        ((n₁ : ℤ) - (n₀ : ℤ)) *
          (nodeProductPointCount N₀ (n₀ : ℤ) : ℤ) := by
  rw [weightedRegionSpec_eq_nodeProductRegionSum n₁ N₁,
    weightedRegionSpec_eq_nodeProductRegionSum n₀ N₀]
  calc
    nodeProductRegionSum n₁ N₁ (n₁ : ℤ) -
        nodeProductRegionSum n₀ N₀ (n₀ : ℤ) =
      (nodeProductRegionSum n₁ N₁ (n₁ : ℤ) -
        nodeProductRegionSum n₁ N₀ (n₀ : ℤ)) +
        (nodeProductRegionSum n₁ N₀ (n₀ : ℤ) -
          nodeProductRegionSum n₀ N₀ (n₀ : ℤ)) := by ring
    _ = (nodeProductRegionSum n₁ N₁ (n₁ : ℤ) -
          nodeProductRegionSum n₁ N₀ (n₀ : ℤ)) +
        ((n₁ : ℤ) - (n₀ : ℤ)) *
          (nodeProductPointCount N₀ (n₀ : ℤ) : ℤ) := by
            rw [nodeProductRegionSum_changeWeight n₀ n₁ N₀ (n₀ : ℤ)]
    _ = _ := by
      rw [pairedNodeRegionDifference_identity N₀ N₁ n₁
        (n₀ : ℤ) (n₁ : ℤ) (by exact_mod_cast h₀₁)
        hF hpos₀ hpos₁]

end Paired
end DirichletDivisor
