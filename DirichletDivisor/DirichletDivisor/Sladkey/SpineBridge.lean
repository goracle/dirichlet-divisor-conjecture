import DirichletDivisor.Sladkey.SpineEntryRoot

set_option linter.style.whitespace false

/-!
# Sladkey: from the tree to `IsLeftSpine` / `IsRightSpine`

A run `N 0, …, N m` of consecutive left children in the recursion, i.e.
`step n C (N j) = .branch (w j) (N (j+1)) (R j)` for `j < m`, is an `IsLeftSpine n N m`, provided
the entry `N 0` satisfies `OffInv`, `0 < p` and `1 ≤ h`.  The right case is the mirror.

The spine structures are finite (`j ≤ m`), because a spine of the tree ends at a leaf.

* `step_branch_L_lt`, `step_branch_R_lt` : the children are `child1 u v`, `child2 u v` with
  `v < h`, resp. `u < w` of the post-strip node (strict, so the child's `h`, resp. `w`, is `≥ 1`);
* `isLeftSpine_of_chain`, `isRightSpine_of_chain`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem stepCore_branch_L_lt (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) :
    ∃ u v : ℕ, L = N2.child1 u v ∧ v < N2.h := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  exact ⟨_, _, rfl, by omega⟩

theorem stepCore_branch_R_lt (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) :
    ∃ u v : ℕ, R = N2.child2 u v ∧ u < N2.w := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  exact ⟨_, _, rfl, by omega⟩

theorem step_branch_L_lt (n C : ℕ) (P L R : Node) (w : ℕ)
    (h : step n C P = .branch w L R) :
    ∃ u v : ℕ, L = (postStrip n P).child1 u v ∧ v < (postStrip n P).h := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  exact stepCore_branch_L_lt n C _ L R w h

theorem step_branch_R_lt (n C : ℕ) (P L R : Node) (w : ℕ)
    (h : step n C P = .branch w L R) :
    ∃ u v : ℕ, R = (postStrip n P).child2 u v ∧ u < (postStrip n P).w := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  exact stepCore_branch_R_lt n C _ L R w h

/-- A run of left children is a left spine. -/
theorem isLeftSpine_of_chain (n C m : ℕ) (N R : ℕ → Node) (w : ℕ → ℕ)
    (hI0 : OffInv n (N 0)) (hp0 : 0 < (N 0).F.p) (hh0 : 1 ≤ (N 0).h)
    (hs : ∀ j, j < m → step n C (N j) = .branch (w j) (N (j + 1)) (R j)) :
    IsLeftSpine n N m := by
  have key : ∀ j, j ≤ m → OffInv n (N j) ∧ 0 < (N j).F.p := by
    intro j
    induction j with
    | zero => intro _; exact ⟨hI0, hp0⟩
    | succ j ih =>
      intro hj
      obtain ⟨hI, hp⟩ := ih (by omega)
      have hsj := hs j (by omega)
      refine ⟨(step_branch_inv n C (N j) _ _ _ hsj hI hp).1, ?_⟩
      rw [(step_branch_F n C (N j) _ _ _ hsj).1, Farey.leftChild_p]
      exact hp
  have hpos : ∀ j, j ≤ m → 1 ≤ (N j).h := by
    intro j
    induction j with
    | zero => intro _; exact hh0
    | succ j ih =>
      intro hj
      obtain ⟨u, v, hL, hv⟩ := step_branch_L_lt n C (N j) _ _ _ (hs j (by omega))
      rw [hL]
      simp only [Node.child1]
      omega
  refine ⟨?_, fun j hj => (key j hj).1, hpos, fun j hj => (key j hj).2⟩
  intro j hj
  obtain ⟨u, v, hL, hv⟩ := step_branch_L_lt n C (N j) _ _ _ (hs j hj)
  exact ⟨u, v, hv.le, hL⟩

/-- A run of right children is a right spine. -/
theorem isRightSpine_of_chain (n C m : ℕ) (N L : ℕ → Node) (w : ℕ → ℕ)
    (hI0 : OffInv n (N 0)) (hp0 : 0 < (N 0).F.p) (hq0 : 0 < (N 0).F.q) (hw0 : 1 ≤ (N 0).w)
    (hs : ∀ j, j < m → step n C (N j) = .branch (w j) (L j) (N (j + 1))) :
    IsRightSpine n N m := by
  have key : ∀ j, j ≤ m → OffInv n (N j) ∧ 0 < (N j).F.p ∧ 0 < (N j).F.q := by
    intro j
    induction j with
    | zero => intro _; exact ⟨hI0, hp0, hq0⟩
    | succ j ih =>
      intro hj
      obtain ⟨hI, hp, hq⟩ := ih (by omega)
      have hsj := hs j (by omega)
      have hF := (step_branch_F n C (N j) _ _ _ hsj).2
      refine ⟨(step_branch_inv n C (N j) _ _ _ hsj hI hp).2, ?_, ?_⟩
      · rw [hF, Farey.rightChild_p]
        exact lt_of_lt_of_le hp (N j).F.p_lt_D.le
      · rw [hF, Farey.rightChild_q]
        exact hq
  have hpos : ∀ j, j ≤ m → 1 ≤ (N j).w := by
    intro j
    induction j with
    | zero => intro _; exact hw0
    | succ j ih =>
      intro hj
      obtain ⟨u, v, hR, hu⟩ := step_branch_R_lt n C (N j) _ _ _ (hs j (by omega))
      rw [hR]
      simp only [Node.child2]
      omega
  refine ⟨?_, fun j hj => (key j hj).1, hpos, fun j hj => (key j hj).2.2⟩
  intro j hj
  obtain ⟨u, v, hR, hu⟩ := step_branch_R_lt n C (N j) _ _ _ (hs j hj)
  exact ⟨u, v, hu.le, hR⟩

end Sladkey
end DirichletDivisor
