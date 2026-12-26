import DirichletDivisor.Sladkey.WeightedAlgebra

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# Node partitions for an arbitrary product-only weight

§1 of `notes/old_notes/4-15_polynomial_weight_extension.md`.  The strip and branch splits
of a node region are partitions of point sets, so they hold for every weight
`F (N.H u v)`.  The geometric hypotheses are the same as for the affine weight.
-/

variable {R : Type*} [AddCommMonoid R]

/-- `W_F(N)`: the sum of `F ∘ H` over the node region. -/
def nodeWeightSum (F : ℤ → R) (n : ℕ) (N : Node) : R :=
  ∑ p ∈ Node.weightedPointSet n N, F (N.H p.1 p.2)

theorem mem_pointSet (n : ℕ) (N : Node) (u v : ℕ) :
    (u, v) ∈ Node.weightedPointSet n N ↔
      1 ≤ u ∧ u ≤ N.w ∧ 1 ≤ v ∧ v ≤ N.h ∧ N.H u v ≤ (n : ℤ) := by
  simp only [Node.weightedPointSet, Finset.mem_filter, Finset.mem_product,
    Finset.mem_Icc, and_assoc]

theorem child1_H (N : Node) (u4 v6 u v : ℕ) (hu : u ≤ u4) (h : u4 ≤ v6) :
    (N.child1 u4 v6).H u v = N.H u (v + v6 - u) := by
  rw [Node.H_eq_weightedX_mul_weightedY, Node.H_eq_weightedX_mul_weightedY,
    Node.child1_weightedX N u4 v6 u v hu h,
    Node.child1_weightedY N u4 v6 u v hu h]

theorem child2_H (N : Node) (u7 v5 u v : ℕ) (hv : v ≤ v5) (h : v5 ≤ u7) :
    (N.child2 u7 v5).H u v = N.H (u + u7 - v) v := by
  rw [Node.H_eq_weightedX_mul_weightedY, Node.H_eq_weightedX_mul_weightedY,
    Node.child2_weightedX N u7 v5 u v hv h,
    Node.child2_weightedY N u7 v5 u v hv h]

/-- The middle polygon of a branch node. -/
def branchPoly (N : Node) (u4 v4 v5 : ℕ) : Finset (ℕ × ℕ) :=
  (Finset.Icc 1 N.w ×ˢ Finset.Icc 1 N.h).filter
    (fun p => (p.1 ≤ u4 ∧ p.1 + p.2 ≤ u4 + v4) ∨
      (u4 < p.1 ∧ p.2 ≤ v5 ∧ p.1 + p.2 ≤ u4 + 1 + v5))

/-- **Branch split for any product-only weight.** -/
theorem nodeWeightSum_branch (F : ℤ → R) (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hv6h : u4 + v4 ≤ N.h) (hu7w : u4 + 1 + v5 ≤ N.w) (hv5h : v5 ≤ N.h)
    (hCover : ∀ u ∈ Finset.Icc (1 : ℕ) N.w, ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      N.H u v ≤ (n : ℤ) →
        (u ≤ u4 ∧ u + v ≤ N.h) ∨ (u4 < u ∧ v ≤ v5 ∧ u + v ≤ N.w))
    (hPolyLeft : ∀ u ∈ Finset.Icc (1 : ℕ) u4,
      ∀ v ∈ Finset.Icc (1 : ℕ) (u4 + v4 - u), N.H u v ≤ (n : ℤ))
    (hPolyRight : ∀ v ∈ Finset.Icc (1 : ℕ) v5,
      ∀ u ∈ Finset.Icc (u4 + 1) (u4 + 1 + v5 - v), N.H u v ≤ (n : ℤ)) :
    nodeWeightSum F n N =
      (∑ p ∈ branchPoly N u4 v4 v5, F (N.H p.1 p.2)) +
        nodeWeightSum F n (N.child1 u4 (u4 + v4)) +
        nodeWeightSum F n (N.child2 (u4 + 1 + v5) v5) := by
  classical
  have h46 : u4 ≤ u4 + v4 := by omega
  have h57 : v5 ≤ u4 + 1 + v5 := by omega
  let f1 : ℕ × ℕ → ℕ × ℕ := fun p => (p.1, p.2 + (u4 + v4) - p.1)
  let f2 : ℕ × ℕ → ℕ × ℕ := fun p => (p.1 + (u4 + 1 + v5) - p.2, p.2)
  let S1 := Node.weightedPointSet n (N.child1 u4 (u4 + v4))
  let S2 := Node.weightedPointSet n (N.child2 (u4 + 1 + v5) v5)
  have hw1 : (N.child1 u4 (u4 + v4)).w = u4 := rfl
  have hh1 : (N.child1 u4 (u4 + v4)).h = N.h - (u4 + v4) := rfl
  have hw2 : (N.child2 (u4 + 1 + v5) v5).w = N.w - (u4 + 1 + v5) := rfl
  have hh2 : (N.child2 (u4 + 1 + v5) v5).h = v5 := rfl
  have m1 : ∀ x y : ℕ, (x, y) ∈ S1.image f1 ↔
      1 ≤ x ∧ x ≤ u4 ∧ u4 + v4 < x + y ∧ x + y ≤ N.h ∧ N.H x y ≤ (n : ℤ) := by
    intro x y
    constructor
    · intro h
      obtain ⟨⟨u, v⟩, hp, he⟩ := Finset.mem_image.mp h
      obtain ⟨a, b, c, d, e⟩ := (mem_pointSet _ _ _ _).mp hp
      rw [hw1] at b
      rw [hh1] at d
      rw [child1_H N u4 (u4 + v4) u v b h46] at e
      simp only [f1, Prod.mk.injEq] at he
      obtain ⟨rfl, rfl⟩ := he
      exact ⟨a, b, by omega, by omega, e⟩
    · rintro ⟨a, b, c, d, e⟩
      refine Finset.mem_image.mpr ⟨(x, x + y - (u4 + v4)), ?_, ?_⟩
      · refine (mem_pointSet _ _ _ _).mpr
          ⟨a, by rw [hw1]; exact b, by omega, by rw [hh1]; omega, ?_⟩
        rw [child1_H N u4 (u4 + v4) x _ b h46]
        have hy : x + y - (u4 + v4) + (u4 + v4) - x = y := by omega
        rw [hy]
        exact e
      · simp only [f1, Prod.mk.injEq, true_and]
        omega
  have m2 : ∀ x y : ℕ, (x, y) ∈ S2.image f2 ↔
      1 ≤ y ∧ y ≤ v5 ∧ u4 + 1 + v5 < x + y ∧ x + y ≤ N.w ∧
        N.H x y ≤ (n : ℤ) := by
    intro x y
    constructor
    · intro h
      obtain ⟨⟨u, v⟩, hp, he⟩ := Finset.mem_image.mp h
      obtain ⟨a, b, c, d, e⟩ := (mem_pointSet _ _ _ _).mp hp
      rw [hw2] at b
      rw [hh2] at d
      rw [child2_H N (u4 + 1 + v5) v5 u v d h57] at e
      simp only [f2, Prod.mk.injEq] at he
      obtain ⟨rfl, rfl⟩ := he
      exact ⟨c, d, by omega, by omega, e⟩
    · rintro ⟨a, b, c, d, e⟩
      refine Finset.mem_image.mpr ⟨(x + y - (u4 + 1 + v5), y), ?_, ?_⟩
      · refine (mem_pointSet _ _ _ _).mpr
          ⟨by omega, by rw [hw2]; omega, a, by rw [hh2]; exact b, ?_⟩
        rw [child2_H N (u4 + 1 + v5) v5 _ y b h57]
        have hx : x + y - (u4 + 1 + v5) + (u4 + 1 + v5) - y = x := by omega
        rw [hx]
        exact e
      · simp only [f2, Prod.mk.injEq, and_true]
        omega
  have mP : ∀ x y : ℕ, (x, y) ∈ branchPoly N u4 v4 v5 ↔
      1 ≤ x ∧ x ≤ N.w ∧ 1 ≤ y ∧ y ≤ N.h ∧
        ((x ≤ u4 ∧ x + y ≤ u4 + v4) ∨
          (u4 < x ∧ y ≤ v5 ∧ x + y ≤ u4 + 1 + v5)) := by
    intro x y
    simp only [branchPoly, Finset.mem_filter, Finset.mem_product,
      Finset.mem_Icc, and_assoc]
  have hset : Node.weightedPointSet n N =
      (branchPoly N u4 v4 v5 ∪ S1.image f1) ∪ S2.image f2 := by
    ext ⟨x, y⟩
    rw [Finset.mem_union, Finset.mem_union, mem_pointSet, mP, m1, m2]
    constructor
    · rintro ⟨a, b, c, d, e⟩
      rcases hCover x (Finset.mem_Icc.mpr ⟨a, b⟩) y
          (Finset.mem_Icc.mpr ⟨c, d⟩) e with ⟨g1, g2⟩ | ⟨g1, g2, g3⟩
      · by_cases hc : x + y ≤ u4 + v4
        · exact Or.inl (Or.inl ⟨a, b, c, d, Or.inl ⟨g1, hc⟩⟩)
        · exact Or.inl (Or.inr ⟨a, g1, by omega, g2, e⟩)
      · by_cases hc : x + y ≤ u4 + 1 + v5
        · exact Or.inl (Or.inl ⟨a, b, c, d, Or.inr ⟨g1, g2, hc⟩⟩)
        · exact Or.inr ⟨c, g2, by omega, g3, e⟩
    · rintro ((⟨a, b, c, d, g⟩ | ⟨a, b, c, d, e⟩) | ⟨a, b, c, d, e⟩)
      · refine ⟨a, b, c, d, ?_⟩
        rcases g with ⟨g1, g2⟩ | ⟨g1, g2, g3⟩
        · exact hPolyLeft x (Finset.mem_Icc.mpr ⟨a, g1⟩) y
            (Finset.mem_Icc.mpr ⟨c, by omega⟩)
        · exact hPolyRight y (Finset.mem_Icc.mpr ⟨c, g2⟩) x
            (Finset.mem_Icc.mpr ⟨by omega, by omega⟩)
      · exact ⟨a, by omega, by omega, by omega, e⟩
      · exact ⟨by omega, by omega, a, by omega, e⟩
  have d1 : Disjoint (branchPoly N u4 v4 v5) (S1.image f1) := by
    apply Finset.disjoint_left.mpr
    rintro ⟨x, y⟩ hP h1
    rw [mP] at hP
    rw [m1] at h1
    omega
  have d2 : Disjoint (branchPoly N u4 v4 v5 ∪ S1.image f1) (S2.image f2) := by
    apply Finset.disjoint_left.mpr
    rintro ⟨x, y⟩ hP h2
    rw [Finset.mem_union, mP, m1] at hP
    rw [m2] at h2
    omega
  have i1 : ∀ a ∈ S1, ∀ b ∈ S1, f1 a = f1 b → a = b := by
    rintro ⟨a1, a2⟩ ha ⟨b1, b2⟩ hb he
    have ha' := ((mem_pointSet _ _ _ _).mp ha).2.1
    have hb' := ((mem_pointSet _ _ _ _).mp hb).2.1
    rw [hw1] at ha' hb'
    simp only [f1, Prod.mk.injEq] at he ⊢
    omega
  have i2 : ∀ a ∈ S2, ∀ b ∈ S2, f2 a = f2 b → a = b := by
    rintro ⟨a1, a2⟩ ha ⟨b1, b2⟩ hb he
    have ha' := ((mem_pointSet _ _ _ _).mp ha).2.2.2.1
    have hb' := ((mem_pointSet _ _ _ _).mp hb).2.2.2.1
    rw [hh2] at ha' hb'
    simp only [f2, Prod.mk.injEq] at he ⊢
    omega
  have s1 : ∑ q ∈ S1.image f1, F (N.H q.1 q.2) =
      nodeWeightSum F n (N.child1 u4 (u4 + v4)) := by
    rw [Finset.sum_image i1]
    refine Finset.sum_congr rfl (fun p hp => ?_)
    have hb := ((mem_pointSet _ _ p.1 p.2).mp hp).2.1
    rw [hw1] at hb
    rw [child1_H N u4 (u4 + v4) p.1 p.2 hb h46]
  have s2 : ∑ q ∈ S2.image f2, F (N.H q.1 q.2) =
      nodeWeightSum F n (N.child2 (u4 + 1 + v5) v5) := by
    rw [Finset.sum_image i2]
    refine Finset.sum_congr rfl (fun p hp => ?_)
    have hd := ((mem_pointSet _ _ p.1 p.2).mp hp).2.2.2.1
    rw [hh2] at hd
    rw [child2_H N (u4 + 1 + v5) v5 p.1 p.2 hd h57]
  rw [← s1, ← s2]
  unfold nodeWeightSum
  rw [hset, Finset.sum_union d2, Finset.sum_union d1]

/-- **Row strip for any product-only weight.** -/
theorem nodeWeightSum_strip1 (F : ℤ → R) (n : ℕ) (N : Node) (hh : 0 < N.h)
    (hstrip : N.H N.w 1 ≤ (n : ℤ))
    (hrow : ∀ u ∈ Finset.Icc (1 : ℕ) N.w, N.H u 1 ≤ (n : ℤ)) :
    nodeWeightSum F n N =
      (∑ u ∈ Finset.Icc (1 : ℕ) N.w, F (N.H u 1)) +
        nodeWeightSum F n (strip1 n N) := by
  classical
  have hw1 : (strip1 n N).w = N.w := by
    unfold strip1
    rw [if_pos hstrip]
  have hh1 : (strip1 n N).h = N.h - 1 := by
    unfold strip1
    rw [if_pos hstrip]
  have hH : ∀ u v : ℕ, (strip1 n N).H u v = N.H u (v + 1) := by
    intro u v
    unfold strip1
    rw [if_pos hstrip]
    simp [Node.H, Node.tt, Node.ss]
    ring
  let g : ℕ → ℕ × ℕ := fun u => (u, 1)
  let f : ℕ × ℕ → ℕ × ℕ := fun p => (p.1, p.2 + 1)
  let A := (Finset.Icc (1 : ℕ) N.w).image g
  let B := (Node.weightedPointSet n (strip1 n N)).image f
  have mA : ∀ x y : ℕ, (x, y) ∈ A ↔ 1 ≤ x ∧ x ≤ N.w ∧ y = 1 := by
    intro x y
    simp only [A, g, Finset.mem_image, Finset.mem_Icc, Prod.mk.injEq]
    constructor
    · rintro ⟨u, hu, rfl, rfl⟩
      exact ⟨hu.1, hu.2, rfl⟩
    · rintro ⟨a, b, rfl⟩
      exact ⟨x, ⟨a, b⟩, rfl, rfl⟩
  have mB : ∀ x y : ℕ, (x, y) ∈ B ↔
      1 ≤ x ∧ x ≤ N.w ∧ 2 ≤ y ∧ y ≤ N.h ∧ N.H x y ≤ (n : ℤ) := by
    intro x y
    constructor
    · intro h
      obtain ⟨⟨u, v⟩, hp, he⟩ := Finset.mem_image.mp h
      obtain ⟨a, b, c, d, e⟩ := (mem_pointSet _ _ _ _).mp hp
      rw [hw1] at b
      rw [hh1] at d
      rw [hH] at e
      simp only [f, Prod.mk.injEq] at he
      obtain ⟨rfl, rfl⟩ := he
      exact ⟨a, b, by omega, by omega, e⟩
    · rintro ⟨a, b, c, d, e⟩
      have hy : y - 1 + 1 = y := by omega
      refine Finset.mem_image.mpr ⟨(x, y - 1), ?_, ?_⟩
      · refine (mem_pointSet _ _ _ _).mpr
          ⟨a, by rw [hw1]; exact b, by omega, by rw [hh1]; omega, ?_⟩
        rw [hH, hy]
        exact e
      · simp only [f, hy]
  have hset : Node.weightedPointSet n N = A ∪ B := by
    ext ⟨x, y⟩
    rw [Finset.mem_union, mem_pointSet, mA, mB]
    constructor
    · rintro ⟨a, b, c, d, e⟩
      by_cases hy : y = 1
      · exact Or.inl ⟨a, b, hy⟩
      · exact Or.inr ⟨a, b, by omega, d, e⟩
    · rintro (⟨a, b, rfl⟩ | ⟨a, b, c, d, e⟩)
      · exact ⟨a, b, le_rfl, by omega,
          hrow x (Finset.mem_Icc.mpr ⟨a, b⟩)⟩
      · exact ⟨a, b, by omega, d, e⟩
  have hd : Disjoint A B := by
    apply Finset.disjoint_left.mpr
    rintro ⟨x, y⟩ hA hB
    rw [mA] at hA
    rw [mB] at hB
    omega
  have sA : ∑ q ∈ A, F (N.H q.1 q.2) =
      ∑ u ∈ Finset.Icc (1 : ℕ) N.w, F (N.H u 1) := by
    refine Finset.sum_image (fun a _ b _ h => ?_)
    exact (Prod.mk.inj h).1
  have sB : ∑ q ∈ B, F (N.H q.1 q.2) = nodeWeightSum F n (strip1 n N) := by
    have inj : ∀ a ∈ Node.weightedPointSet n (strip1 n N),
        ∀ b ∈ Node.weightedPointSet n (strip1 n N), f a = f b → a = b := by
      rintro ⟨a1, a2⟩ _ ⟨b1, b2⟩ _ h
      simp only [f, Prod.mk.injEq] at h ⊢
      omega
    refine (Finset.sum_image inj).trans (Finset.sum_congr rfl (fun p _ => ?_))
    rw [hH]
  rw [← sA, ← sB]
  unfold nodeWeightSum
  rw [hset, Finset.sum_union hd]

/-- **Column strip for any product-only weight.** -/
theorem nodeWeightSum_strip2 (F : ℤ → R) (n : ℕ) (N : Node) (hw : 0 < N.w)
    (hstrip : N.H 1 N.h ≤ (n : ℤ))
    (hcol : ∀ v ∈ Finset.Icc (1 : ℕ) N.h, N.H 1 v ≤ (n : ℤ)) :
    nodeWeightSum F n N =
      (∑ v ∈ Finset.Icc (1 : ℕ) N.h, F (N.H 1 v)) +
        nodeWeightSum F n (strip2 n N) := by
  classical
  have hw1 : (strip2 n N).w = N.w - 1 := by
    unfold strip2
    rw [if_pos hstrip]
  have hh1 : (strip2 n N).h = N.h := by
    unfold strip2
    rw [if_pos hstrip]
  have hH : ∀ u v : ℕ, (strip2 n N).H u v = N.H (u + 1) v := by
    intro u v
    unfold strip2
    rw [if_pos hstrip]
    simp [Node.H, Node.tt, Node.ss]
    ring
  let g : ℕ → ℕ × ℕ := fun v => (1, v)
  let f : ℕ × ℕ → ℕ × ℕ := fun p => (p.1 + 1, p.2)
  let A := (Finset.Icc (1 : ℕ) N.h).image g
  let B := (Node.weightedPointSet n (strip2 n N)).image f
  have mA : ∀ x y : ℕ, (x, y) ∈ A ↔ x = 1 ∧ 1 ≤ y ∧ y ≤ N.h := by
    intro x y
    simp only [A, g, Finset.mem_image, Finset.mem_Icc, Prod.mk.injEq]
    constructor
    · rintro ⟨v, hv, rfl, rfl⟩
      exact ⟨rfl, hv.1, hv.2⟩
    · rintro ⟨rfl, a, b⟩
      exact ⟨y, ⟨a, b⟩, rfl, rfl⟩
  have mB : ∀ x y : ℕ, (x, y) ∈ B ↔
      2 ≤ x ∧ x ≤ N.w ∧ 1 ≤ y ∧ y ≤ N.h ∧ N.H x y ≤ (n : ℤ) := by
    intro x y
    constructor
    · intro h
      obtain ⟨⟨u, v⟩, hp, he⟩ := Finset.mem_image.mp h
      obtain ⟨a, b, c, d, e⟩ := (mem_pointSet _ _ _ _).mp hp
      rw [hw1] at b
      rw [hh1] at d
      rw [hH] at e
      simp only [f, Prod.mk.injEq] at he
      obtain ⟨rfl, rfl⟩ := he
      exact ⟨by omega, by omega, c, d, e⟩
    · rintro ⟨a, b, c, d, e⟩
      have hx : x - 1 + 1 = x := by omega
      refine Finset.mem_image.mpr ⟨(x - 1, y), ?_, ?_⟩
      · refine (mem_pointSet _ _ _ _).mpr
          ⟨by omega, by rw [hw1]; omega, c, by rw [hh1]; exact d, ?_⟩
        rw [hH, hx]
        exact e
      · simp only [f, hx]
  have hset : Node.weightedPointSet n N = A ∪ B := by
    ext ⟨x, y⟩
    rw [Finset.mem_union, mem_pointSet, mA, mB]
    constructor
    · rintro ⟨a, b, c, d, e⟩
      by_cases hx : x = 1
      · exact Or.inl ⟨hx, c, d⟩
      · exact Or.inr ⟨by omega, b, c, d, e⟩
    · rintro (⟨rfl, a, b⟩ | ⟨a, b, c, d, e⟩)
      · exact ⟨le_rfl, by omega, a, b,
          hcol y (Finset.mem_Icc.mpr ⟨a, b⟩)⟩
      · exact ⟨by omega, b, c, d, e⟩
  have hd : Disjoint A B := by
    apply Finset.disjoint_left.mpr
    rintro ⟨x, y⟩ hA hB
    rw [mA] at hA
    rw [mB] at hB
    omega
  have sA : ∑ q ∈ A, F (N.H q.1 q.2) =
      ∑ v ∈ Finset.Icc (1 : ℕ) N.h, F (N.H 1 v) := by
    refine Finset.sum_image (fun a _ b _ h => ?_)
    exact (Prod.mk.inj h).2
  have sB : ∑ q ∈ B, F (N.H q.1 q.2) = nodeWeightSum F n (strip2 n N) := by
    have inj : ∀ a ∈ Node.weightedPointSet n (strip2 n N),
        ∀ b ∈ Node.weightedPointSet n (strip2 n N), f a = f b → a = b := by
      rintro ⟨a1, a2⟩ _ ⟨b1, b2⟩ _ h
      simp only [f, Prod.mk.injEq] at h ⊢
      omega
    refine (Finset.sum_image inj).trans (Finset.sum_congr rfl (fun p _ => ?_))
    rw [hH]
  rw [← sA, ← sB]
  unfold nodeWeightSum
  rw [hset, Finset.sum_union hd]

end Paired
end DirichletDivisor
