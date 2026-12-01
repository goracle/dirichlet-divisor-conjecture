import DirichletDivisor.Sladkey.WeightedTop

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

private theorem weightedChild2_X_parent
    (N : Node) (u7 v5 u v : ℕ) (hsub : v ≤ u + u7) :
    (N.child2 u7 v5).weightedX u v =
      N.weightedX (u + u7 - v) v := by
  simp [Node.weightedX, Node.tt, Node.ss, Node.child2, Farey.rightChild]
  rw [Nat.cast_sub hsub]
  push_cast
  ring_nf

private theorem weightedChild2_Y_parent
    (N : Node) (u7 v5 u v : ℕ) (hsub : v ≤ u + u7) :
    (N.child2 u7 v5).weightedY u v =
      N.weightedY (u + u7 - v) v := by
  simp [Node.weightedY, Node.tt, Node.ss, Node.child2, Farey.rightChild]
  rw [Nat.cast_sub hsub]
  push_cast
  ring_nf

private theorem weightedChild2_H_parent
    (N : Node) (u7 v5 u v : ℕ) (hsub : v ≤ u + u7) :
    (N.child2 u7 v5).H u v = N.H (u + u7 - v) v := by
  calc
    (N.child2 u7 v5).H u v =
        (N.child2 u7 v5).weightedX u v *
          (N.child2 u7 v5).weightedY u v :=
      Node.H_eq_weightedX_mul_weightedY _ _ _
    _ = N.weightedX (u + u7 - v) v *
          N.weightedY (u + u7 - v) v := by
      rw [weightedChild2_X_parent N u7 v5 u v hsub,
        weightedChild2_Y_parent N u7 v5 u v hsub]
    _ = N.H (u + u7 - v) v :=
      (Node.H_eq_weightedX_mul_weightedY _ _ _).symm

private theorem weightedChild1_H_parent
    (N : Node) (u4 v6 u v : ℕ)
    (hu : u ≤ u4) (hu4v6 : u4 ≤ v6) :
    (N.child1 u4 v6).H u v = N.H u (v + v6 - u) := by
  calc
    (N.child1 u4 v6).H u v =
        (N.child1 u4 v6).weightedX u v *
          (N.child1 u4 v6).weightedY u v :=
      Node.H_eq_weightedX_mul_weightedY _ _ _
    _ = N.weightedX u (v + v6 - u) *
          N.weightedY u (v + v6 - u) := by
      rw [Node.child1_weightedX N u4 v6 u v hu hu4v6,
        Node.child1_weightedY N u4 v6 u v hu hu4v6]
    _ = N.H u (v + v6 - u) :=
      (Node.H_eq_weightedX_mul_weightedY _ _ _).symm

/--
The left child's top edge is outside the parent hyperbola region.
The child-to-parent map sends (u, h-v6+1) to (u,h+1-u), which is in the
parent rectangle but outside both alternatives of the branch cover.
-/
theorem weightedChild1_topOutside_of_hCover
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w)
    (hv5v4 : v5 ≤ v4)
    (hCover : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        N.H u v ≤ (n : ℤ) →
          (u ≤ u4 ∧ u + v ≤ N.h) ∨
            (u4 < u ∧ v ≤ v5 ∧ u + v ≤ N.w)) :
    ∀ u ∈ Finset.Icc (1 : ℕ) u4,
      (n : ℤ) <
        (N.child1 u4 (u4 + v4)).H u
          ((N.child1 u4 (u4 + v4)).h + 1) := by
  intro u hu
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have hu4' : u ≤ u4 := (Finset.mem_Icc.mp hu).2
  let v6 := u4 + v4
  have hu4v6 : u4 ≤ v6 := by dsimp [v6]; omega
  have hchildH :
      (N.child1 u4 v6).H u (N.h - v6 + 1) =
        N.H u (N.h + 1 - u) := by
    rw [weightedChild1_H_parent N u4 v6 u (N.h - v6 + 1)
      hu4' hu4v6]
    congr 1
    dsimp [v6]
    omega
  have huParent : u ∈ Finset.Icc (1 : ℕ) N.w := by
    apply Finset.mem_Icc.mpr
    constructor
    · exact hu1
    · omega
  have hvParent : N.h + 1 - u ∈ Finset.Icc (1 : ℕ) N.h := by
    apply Finset.mem_Icc.mpr
    constructor <;> omega
  change (n : ℤ) < (N.child1 u4 v6).H u (N.h - v6 + 1)
  by_contra hnot
  have hChild : (N.child1 u4 v6).H u (N.h - v6 + 1) ≤ (n : ℤ) :=
    le_of_not_gt hnot
  rw [hchildH] at hChild
  rcases hCover u huParent (N.h + 1 - u) hvParent hChild with hleft | hright
  · omega
  · omega

/--
The right child's top edge is outside the parent hyperbola region. Its
points map to (u+u4,v5+1), violating both alternatives in the branch cover.
-/
theorem weightedChild2_topOutside_of_hCover
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w)
    (hv5v4 : v5 ≤ v4)
    (hCover : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        N.H u v ≤ (n : ℤ) →
          (u ≤ u4 ∧ u + v ≤ N.h) ∨
            (u4 < u ∧ v ≤ v5 ∧ u + v ≤ N.w)) :
    ∀ u ∈ Finset.Icc (1 : ℕ) (N.child2 (u4 + 1 + v5) v5).w,
      (n : ℤ) <
        (N.child2 (u4 + 1 + v5) v5).H u (v5 + 1) := by
  intro u hu
  let u7 := u4 + 1 + v5
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have huBound : u ≤ N.w - u7 := by
    simpa [u7, Node.child2] using (Finset.mem_Icc.mp hu).2
  have hMap : u + u7 - (v5 + 1) = u + u4 := by
    dsimp [u7]
    omega
  have hChildH :
      (N.child2 u7 v5).H u (v5 + 1) =
        N.H (u + u4) (v5 + 1) := by
    rw [weightedChild2_H_parent N u7 v5 u (v5 + 1) (by omega), hMap]
  have huParent : u + u4 ∈ Finset.Icc (1 : ℕ) N.w := by
    apply Finset.mem_Icc.mpr
    constructor <;> omega
  have hvParent : v5 + 1 ∈ Finset.Icc (1 : ℕ) N.h := by
    apply Finset.mem_Icc.mpr
    constructor <;> omega
  change (n : ℤ) < (N.child2 u7 v5).H u (v5 + 1)
  by_contra hnot
  have hChild : (N.child2 u7 v5).H u (v5 + 1) ≤ (n : ℤ) :=
    le_of_not_gt hnot
  rw [hChildH] at hChild
  rcases hCover (u + u4) huParent (v5 + 1) hvParent hChild with hleft | hright
  · omega
  · omega

/--
The right child's right edge is outside the parent hyperbola region. The
right-child map sends (w-u7+1,v) to (w+1-v,v), with coordinate sum w+1.
-/
theorem weightedChild2_rightOutside_of_hCover
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w)
    (hv5v4 : v5 ≤ v4)
    (hCover : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        N.H u v ≤ (n : ℤ) →
          (u ≤ u4 ∧ u + v ≤ N.h) ∨
            (u4 < u ∧ v ≤ v5 ∧ u + v ≤ N.w)) :
    ∀ v ∈ Finset.Icc (1 : ℕ) v5,
      (n : ℤ) <
        (N.child2 (u4 + 1 + v5) v5).H
          ((N.child2 (u4 + 1 + v5) v5).w + 1) v := by
  intro v hv
  let u7 := u4 + 1 + v5
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have hv5' : v ≤ v5 := (Finset.mem_Icc.mp hv).2
  have hLocalU : (N.child2 u7 v5).w + 1 = N.w - u7 + 1 := by
    simp [Node.child2, u7]
  have hMap : (N.w - u7 + 1) + u7 - v = N.w + 1 - v := by
    dsimp [u7]
    omega
  have hChildH :
      (N.child2 u7 v5).H (N.w - u7 + 1) v =
        N.H (N.w + 1 - v) v := by
    rw [weightedChild2_H_parent N u7 v5 (N.w - u7 + 1) v (by omega),
      hMap]
  have huParent : N.w + 1 - v ∈ Finset.Icc (1 : ℕ) N.w := by
    apply Finset.mem_Icc.mpr
    constructor <;> omega
  have hvParent : v ∈ Finset.Icc (1 : ℕ) N.h := by
    apply Finset.mem_Icc.mpr
    constructor <;> omega
  change (n : ℤ) <
    (N.child2 u7 v5).H (N.w - u7 + 1) v
  by_contra hnot
  have hChild : (N.child2 u7 v5).H (N.w - u7 + 1) v ≤ (n : ℤ) :=
    le_of_not_gt hnot
  rw [hChildH] at hChild
  rcases hCover (N.w + 1 - v) huParent v hvParent hChild with hleft | hright
  · omega
  · omega

end Sladkey
end DirichletDivisor
