import DirichletDivisor.Sladkey.Chain
import DirichletDivisor.Sladkey.Recursion

set_option linter.style.whitespace false

/-!
# The low-smaller-product part is an ancestor-closed source forest

For a Farey node F, write m(F) = min(F.p,F.q) and M(F) = max(F.p,F.q).
The smaller product never decreases along a child edge.  Consequently,
the nodes with m(F) ≤ P form an ancestor-closed subtree of the original
Stern--Brocot/Farey source tree.

At a node with m(F) ≤ P < M(F), exactly one child remains below the
cutoff: the child preserving the smaller product.  This is the local
cutoff rule needed when restricting each cumulative source recursion
independently.  It is not a cardinality estimate for the first-high
boundary; the latter can be large along a persistent spine.
-/

namespace DirichletDivisor
namespace Sladkey

namespace Farey

/-- The smaller product is nondecreasing under a left-child step. -/
theorem m_le_leftChild (F : Farey) : F.m ≤ F.leftChild.m := by
  by_cases hpq : F.p ≤ F.q
  · rw [F.leftChild_m hpq]
  · exact (F.leftChild_m_gt (by omega)).le

/-- The smaller product is nondecreasing under a right-child step. -/
theorem m_le_rightChild (F : Farey) : F.m ≤ F.rightChild.m := by
  by_cases hqp : F.q ≤ F.p
  · rw [F.rightChild_m hqp]
  · exact (F.rightChild_m_gt (by omega)).le

/-- Either Farey child has smaller product at least that of its parent. -/
theorem m_le_child (F : Farey) (b : Bool) :
    F.m ≤ (F.child b).m := by
  cases b
  · simpa [child] using F.m_le_leftChild
  · simpa [child] using F.m_le_rightChild

/-- The smaller product is nondecreasing along every finite Farey path. -/
theorem m_le_walk : ∀ (l : List Bool) (F : Farey),
    F.m ≤ (F.walk l).m := by
  intro l
  induction l with
  | nil =>
      intro F
      simp [walk]
  | cons b l ih =>
      intro F
      rw [walk_cons]
      exact (m_le_child F b).trans (ih (F.child b))

/-- The smaller product of a left child is exactly the parent's left product. -/
theorem leftChild_m_eq_p (F : Farey) :
    F.leftChild.m = F.p := by
  change min F.p F.D = F.p
  exact min_eq_left F.p_lt_D.le

/-- The smaller product of a right child is exactly the parent's right product. -/
theorem rightChild_m_eq_q (F : Farey) :
    F.rightChild.m = F.q := by
  change min F.D F.q = F.q
  exact min_eq_right F.q_lt_D.le

/--
At a node with m(F) ≤ P < M(F), precisely one child remains in the
low-product region.  Its direction is the unique child preserving m(F).
-/
theorem lowProductCutoff_children
    (F : Farey) (P : ℕ)
    (hLow : F.m ≤ P) (hHigh : P < F.M) :
    (F.p ≤ F.q ∧ F.leftChild.m ≤ P ∧ P < F.rightChild.m) ∨
      (F.q < F.p ∧ F.rightChild.m ≤ P ∧ P < F.leftChild.m) := by
  by_cases hpq : F.p ≤ F.q
  · have hM : F.M = F.q := by
      simp [M, max_eq_right hpq]
    have hqHigh : P < F.q := by
      simpa [hM] using hHigh
    have hleft : F.leftChild.m ≤ P := by
      rw [F.leftChild_m hpq]
      exact hLow
    have hright : P < F.rightChild.m := by
      rw [F.rightChild_m_eq_q]
      exact hqHigh
    exact Or.inl ⟨hpq, hleft, hright⟩
  · have hqp : F.q < F.p := by omega
    have hM : F.M = F.p := by
      simp [M, max_eq_left hqp.le]
    have hpHigh : P < F.p := by
      simpa [hM] using hHigh
    have hright : F.rightChild.m ≤ P := by
      rw [F.rightChild_m (le_of_lt hqp)]
      exact hLow
    have hleft : P < F.leftChild.m := by
      rw [F.leftChild_m_eq_p]
      exact hpHigh
    exact Or.inr ⟨hqp, hright, hleft⟩

end Farey

/-- Appending a suffix to a Farey path cannot decrease its smaller product. -/
theorem nodeF_mono_append (s : ℕ) (pre suffix : List Bool) :
    (nodeF (s, pre)).m ≤ (nodeF (s, pre ++ suffix)).m := by
  simpa [nodeF, Farey.walk_append] using
    (Farey.m_le_walk suffix ((rootS s).walk pre))

/-- A path belongs to the low-product source forest at cutoff P. -/
def lowProductPath (P : ℕ) (x : ℕ × List Bool) : Prop :=
  (nodeF x).m ≤ P

/--
The low-product source forest is ancestor-closed: if a path endpoint is
below the cutoff, then every prefix of that path is below the cutoff.
-/
theorem lowProductPath_ancestor_closed
    (P s : ℕ) (pre suffix : List Bool)
    (h : lowProductPath P (s, pre ++ suffix)) :
    lowProductPath P (s, pre) := by
  change (nodeF (s, pre ++ suffix)).m ≤ P at h
  change (nodeF (s, pre)).m ≤ P
  exact (nodeF_mono_append s pre suffix).trans h

/--
For an actual branch of the source recursion, if its parent lies below P
but its larger Farey product exceeds P, exactly one actual child lies
below P.  This transfers the Farey cutoff rule to the recursion tree.
-/
theorem step_branch_cutoff_children
    (n C P : ℕ) (N L R : Node) (w : ℕ)
    (hstep : step n C N = .branch w L R)
    (hLow : N.F.m ≤ P) (hHigh : P < N.F.M) :
    (N.F.p ≤ N.F.q ∧ L.F.m ≤ P ∧ P < R.F.m) ∨
      (N.F.q < N.F.p ∧ R.F.m ≤ P ∧ P < L.F.m) := by
  obtain ⟨hL, hR⟩ := step_branch_F n C N L R w hstep
  rcases N.F.lowProductCutoff_children P hLow hHigh with hcase | hcase
  · rcases hcase with ⟨hpq, hLlow, hRhigh⟩
    exact Or.inl ⟨hpq, by simpa only [hL] using hLlow,
      by simpa only [hR] using hRhigh⟩
  · rcases hcase with ⟨hqp, hRlow, hLhigh⟩
    exact Or.inr ⟨hqp, by simpa only [hR] using hRlow,
      by simpa only [hL] using hLhigh⟩


/--
At every Farey node, exactly one child preserves the smaller product.
The other child's smaller product is the larger product of the parent.
This is the local combinatorial split into a maximal smaller-product
spine and the head of the next spine.
-/
theorem Farey.m_children_partition (F : Farey) (hp : 0 < F.p) :
    (F.p < F.q ∧ F.leftChild.m = F.m ∧ F.rightChild.m = F.M) ∨
      (F.q < F.p ∧ F.rightChild.m = F.m ∧ F.leftChild.m = F.M) := by
  have hne : F.p ≠ F.q := F.p_ne_q hp
  by_cases hpq : F.p ≤ F.q
  · have hpq' : F.p < F.q := by omega
    have hM : F.M = F.q := by
      simp [M, max_eq_right hpq]
    exact Or.inl ⟨hpq', F.leftChild_m hpq, by
      rw [F.rightChild_m_eq_q, hM]⟩
  · have hqp : F.q ≤ F.p := by omega
    have hM : F.M = F.p := by
      simp [M, max_eq_left hqp]
    exact Or.inr ⟨by omega, F.rightChild_m hqp, by
      rw [F.leftChild_m_eq_p, hM]⟩

/--
The slot in spineIdx is the direction of the smaller-product child.
After taking either child, that direction becomes the preserving direction
at the child.
-/
theorem spineIdx_child_slot (F : Farey) (b : Bool) :
    (spineIdx (F.child b)).2 = b := by
  cases b with
  | false =>
      simp only [Farey.child]
      unfold spineIdx
      rw [Farey.leftChild_p, Farey.leftChild_q]
      have hpd : F.p ≤ F.D := by
        rw [F.D_eq]
        omega
      simp [hpd]
  | true =>
      simp only [Farey.child]
      unfold spineIdx
      rw [Farey.rightChild_p, Farey.rightChild_q]
      have hDq : ¬ F.D ≤ F.q := not_le_of_gt F.q_lt_D
      simp [hDq]


/--
Complete low-cutoff transition rule. If F is retained, its smaller-product
child is always retained; the other child is retained exactly when the
parent's larger product is still at most P. This characterizes the induced
low-m source forest without making any cardinality claim about its cut
boundary.
-/
theorem lowProductChild_iff_spineOrLowMax
    (F : Farey) (P : ℕ) (hp : 0 < F.p) (hLow : F.m ≤ P)
    (b : Bool) :
    (F.child b).m ≤ P ↔ (spineIdx F).2 = b ∨ F.M ≤ P := by
  rcases F.m_children_partition hp with h | h
  · rcases h with ⟨hpq, hL, hR⟩
    have hslot : (spineIdx F).2 = false := by
      simp [spineIdx, hpq.le]
    cases b with
    | false =>
        simpa [Farey.child, hL, hLow, hslot]
    | true =>
        simpa [Farey.child, hR, hslot]
  · rcases h with ⟨hqp, hR, hL⟩
    have hslot : (spineIdx F).2 = true := by
      have hpq : ¬ F.p ≤ F.q := by omega
      simp [spineIdx, hpq]
    cases b with
    | false =>
        simpa [Farey.child, hL, hslot]
    | true =>
        simpa [Farey.child, hR, hLow, hslot]


/-- The canonical source root has smaller product exactly s. -/
theorem nodeF_root_m_eq (s : ℕ) :
    (nodeF (s, [])).m = s := by
  change min ((s + 1) * 1) (s * 1) = s
  simp only [Nat.mul_one]
  exact min_eq_right (Nat.le_succ s)

/-- The root belongs to the low-product forest exactly for indices s ≤ P. -/
theorem lowProductPath_root_iff (P s : ℕ) :
    lowProductPath P (s, []) ↔ s ≤ P := by
  change (nodeF (s, [])).m ≤ P ↔ s ≤ P
  rw [nodeF_root_m_eq]

/--
A one-edge extension is in the low-product forest iff both its parent and
the new child are in it. The parent condition is redundant when the child
is low, by monotonicity, but is useful for the recursive tree invariant.
-/
theorem lowProductPath_append_single_iff
    (P s : ℕ) (pre : List Bool) (b : Bool) :
    lowProductPath P (s, pre ++ [b]) ↔
      lowProductPath P (s, pre) ∧
        ((nodeF (s, pre)).child b).m ≤ P := by
  have hPath : nodeF (s, pre ++ [b]) =
      (nodeF (s, pre)).child b := by
    change (rootS s).walk (pre ++ [b]) =
      ((rootS s).walk pre).child b
    rw [Farey.walk_append]
    simp [Farey.walk_cons]
  constructor
  · intro h
    constructor
    · exact lowProductPath_ancestor_closed P s pre [b] h
    · change (nodeF (s, pre ++ [b])).m ≤ P at h
      rw [hPath] at h
      exact h
  · rintro ⟨_, hb⟩
    change (nodeF (s, pre ++ [b])).m ≤ P
    rw [hPath]
    exact hb

/-- On an already-retained path, retention of the next edge is purely local. -/
theorem lowProductPath_child_iff
    (P s : ℕ) (pre : List Bool) (b : Bool)
    (hpre : lowProductPath P (s, pre)) :
    lowProductPath P (s, pre ++ [b]) ↔
      ((nodeF (s, pre)).child b).m ≤ P := by
  rw [lowProductPath_append_single_iff]
  constructor
  · exact And.right
  · intro hb
    exact ⟨hpre, hb⟩

/--
At a retained nonempty source node, the next path edge remains low exactly
when it continues the current smaller-product spine, or when the off-spine
child still has smaller product at most P.
-/
theorem lowProductPath_child_iff_spineOrLowMax
    (P s : ℕ) (pre : List Bool) (b : Bool)
    (hp : 0 < (nodeF (s, pre)).p)
    (hpre : lowProductPath P (s, pre)) :
    lowProductPath P (s, pre ++ [b]) ↔
      (spineIdx (nodeF (s, pre))).2 = b ∨
        (nodeF (s, pre)).M ≤ P := by
  rw [lowProductPath_child_iff P s pre b hpre]
  exact lowProductChild_iff_spineOrLowMax (nodeF (s, pre)) P hp
    (by simpa [lowProductPath] using hpre) b


/--
A child edge continues the current smaller-product spine exactly when its
direction agrees with the slot stored by spineIdx.
-/
theorem Farey.child_m_eq_iff_spineIdx
    (F : Farey) (hp : 0 < F.p) (b : Bool) :
    (F.child b).m = F.m ↔ (spineIdx F).2 = b := by
  rcases F.m_children_partition hp with h | h
  · rcases h with ⟨hpq, hL, hR⟩
    have hm : F.m = F.p := by
      unfold Farey.m
      exact min_eq_left hpq.le
    have hM : F.M = F.q := by
      simp [M, max_eq_right hpq.le]
    have hne : F.M ≠ F.m := by
      rw [hM, hm]
      omega
    have hslot : (spineIdx F).2 = false := by
      simp [spineIdx, hpq.le]
    cases b <;> simp [Farey.child, hL, hR, hne, hslot]
  · rcases h with ⟨hqp, hR, hL⟩
    have hm : F.m = F.q := by
      unfold Farey.m
      exact min_eq_right hqp.le
    have hM : F.M = F.p := by
      simp [M, max_eq_left hqp.le]
    have hne : F.M ≠ F.m := by
      rw [hM, hm]
      omega
    have hslot : (spineIdx F).2 = true := by
      have hpq : ¬ F.p ≤ F.q := by omega
      simp [spineIdx, hpq]
    cases b <;> simp [Farey.child, hL, hR, hne, hslot]

/--
At every nonempty walk endpoint, the spine slot records the last edge
direction. Equivalently, the edge direction just taken is the unique
smaller-product-preserving direction at the new node.
-/
theorem spineIdx_walk_last :
    ∀ (F : Farey) (l : List Bool) (b : Bool),
      l.getLast? = some b → (spineIdx (F.walk l)).2 = b := by
  intro F l
  induction l generalizing F with
  | nil =>
      intro b h
      simp at h
  | cons a l ih =>
      intro b h
      cases l with
      | nil =>
          simp at h
          subst b
          simpa [Farey.walk_cons] using (spineIdx_child_slot F a)
      | cons c rest =>
          rw [Farey.walk_cons]
          exact ih (F.child a) b (by simpa using h)

/--
Appending one edge to a nonempty Farey path preserves the smaller product
exactly when the new edge has the same direction as the previous edge.
Thus the maximal smaller-product spines along a path are precisely its
maximal constant-direction runs, after the initial root slot.
-/
theorem walk_append_preserves_m_iff_last
    (F : Farey) (l : List Bool) (b : Bool)
    (hp : 0 < (F.walk l).p)
    (hlast : ∃ a, l.getLast? = some a) :
    (F.walk (l ++ [b])).m = (F.walk l).m ↔
      l.getLast? = some b := by
  rw [Farey.walk_append]
  change ((F.walk l).child b).m = (F.walk l).m ↔
    l.getLast? = some b
  rw [Farey.child_m_eq_iff_spineIdx (F.walk l) hp b]
  constructor
  · intro h
    obtain ⟨a, ha⟩ := hlast
    have hslot := spineIdx_walk_last F l a ha
    have hab : a = b := by
      rw [hslot] at h
      exact h
    simpa [hab] using ha
  · intro h
    exact spineIdx_walk_last F l b h

/--
If the next edge turns away from the previous edge, then the smaller
product increases strictly. This is the exact path-local spine-head test.
-/
theorem walk_append_increases_m_iff_turn
    (F : Farey) (l : List Bool) (b : Bool)
    (hp : 0 < (F.walk l).p)
    (hlast : ∃ a, l.getLast? = some a) :
    (F.walk l).m < (F.walk (l ++ [b])).m ↔
      ¬ l.getLast? = some b := by
  have hle : (F.walk l).m ≤ (F.walk (l ++ [b])).m := by
    rw [Farey.walk_append]
    change (F.walk l).m ≤ ((F.walk l).child b).m
    exact Farey.m_le_child (F.walk l) b
  have heq := walk_append_preserves_m_iff_last F l b hp hlast
  constructor
  · intro h hlastb
    have hsame := heq.mpr hlastb
    omega
  · intro hturn
    have hne : (F.walk l).m ≠ (F.walk (l ++ [b])).m := by
      intro hsame
      exact hturn (heq.mp hsame.symm)
    omega

/--
Once a path has entered a smaller-product spine, every repeated edge in
that direction preserves m. This packages the local edge criterion into
an arbitrary finite constant-direction suffix.
-/
theorem walk_replicate_preserves_m :
    ∀ (k : ℕ) (F : Farey) (b : Bool),
      0 < F.p → (spineIdx F).2 = b →
        (F.walk (List.replicate k b)).m = F.m := by
  intro k
  induction k with
  | zero =>
      intro F b hp hslot
      simp
  | succ k ih =>
      intro F b hp hslot
      rw [List.replicate_succ, Farey.walk_cons]
      have hpChild : 0 < (F.child b).p := by
        cases b with
        | false =>
            simpa [Farey.child, Farey.leftChild_p] using hp
        | true =>
            simpa [Farey.child, Farey.rightChild_p] using
              (lt_trans hp F.p_lt_D)
      calc
        ((F.child b).walk (List.replicate k b)).m =
            (F.child b).m :=
          ih (F.child b) b hpChild (spineIdx_child_slot F b)
        _ = F.m :=
          (Farey.child_m_eq_iff_spineIdx F hp b).2 hslot

/-- The standard root family starts with a right smaller-product spine. -/
theorem rootS_spineIdx_slot (s : ℕ) :
    (spineIdx (rootS s)).2 = true := by
  simp [spineIdx, rootS, Farey.p, Farey.q]

/--
The Farey label of a source path splits exactly at a path concatenation:
the suffix is a walk from the Farey node at the prefix.
-/
theorem nodeF_append (s : ℕ) (pre suffix : List Bool) :
    nodeF (s, pre ++ suffix) =
      (nodeF (s, pre)).walk suffix := by
  change (rootS s).walk (pre ++ suffix) =
    ((rootS s).walk pre).walk suffix
  exact Farey.walk_append (rootS s) pre suffix


/--
For a source path whose prefix ends in direction b, appending any number
of further b-edges stays on the same smaller-product spine.
-/
theorem nodeF_append_replicate_preserves_m
    (s : ℕ) (pre : List Bool) (b : Bool) (k : ℕ)
    (hp : 0 < (nodeF (s, pre)).p)
    (hlast : pre.getLast? = some b) :
    (nodeF (s, pre ++ List.replicate k b)).m =
      (nodeF (s, pre)).m := by
  rw [nodeF_append]
  exact walk_replicate_preserves_m k (nodeF (s, pre)) b hp
    (spineIdx_walk_last (rootS s) pre b hlast)

/-- The canonical root's initial smaller-product spine is the right spine. -/
theorem nodeF_root_right_spine_m_eq (s k : ℕ) :
    (nodeF (s, List.replicate k true)).m = s := by
  have hp : 0 < (rootS s).p := by
    simp [rootS, Farey.p]
  have hwalk := walk_replicate_preserves_m k (rootS s) true hp
    (rootS_spineIdx_slot s)
  change ((rootS s).walk (List.replicate k true)).m = s
  rw [hwalk]
  simp [rootS, Farey.m, Farey.p, Farey.q]


/--
The actual recursion children inherit the same smaller-product partition
as their Farey pairs: one child continues the current spine, the other
starts a new spine at the parent's larger product.
-/
theorem step_branch_smallProduct_partition
    (n C : ℕ) (N L R : Node) (w : ℕ) (hp : 0 < N.F.p)
    (hstep : step n C N = .branch w L R) :
    (N.F.p < N.F.q ∧ L.F.m = N.F.m ∧ R.F.m = N.F.M) ∨
      (N.F.q < N.F.p ∧ R.F.m = N.F.m ∧ L.F.m = N.F.M) := by
  obtain ⟨hL, hR⟩ := step_branch_F n C N L R w hstep
  rcases N.F.m_children_partition hp with h | h
  · rcases h with ⟨hpq, hmL, hMR⟩
    exact Or.inl ⟨hpq, by rw [hL]; exact hmL, by rw [hR]; exact hMR⟩
  · rcases h with ⟨hqp, hmR, hML⟩
    exact Or.inr ⟨hqp, by rw [hR]; exact hmR, by rw [hL]; exact hML⟩

/--
The same retention criterion holds for the actual children emitted by
step: the branch's left/right Farey labels are exactly the corresponding
Farey children of the parent.
-/
theorem step_branch_lowProductChild_iff
    (n C P : ℕ) (N L R : Node) (w : ℕ)
    (hp : 0 < N.F.p) (hLow : N.F.m ≤ P)
    (hstep : step n C N = .branch w L R) (b : Bool) :
    (if b then R.F else L.F).m ≤ P ↔
      (spineIdx N.F).2 = b ∨ N.F.M ≤ P := by
  obtain ⟨hL, hR⟩ := step_branch_F n C N L R w hstep
  have hchild : (if b then R.F else L.F) = N.F.child b := by
    cases b with
    | false => simpa [Farey.child] using hL
    | true => simpa [Farey.child] using hR
  rw [hchild]
  exact lowProductChild_iff_spineOrLowMax N.F P hp hLow b

end Sladkey
end DirichletDivisor
