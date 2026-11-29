import DirichletDivisor.Sladkey.Recursion
import DirichletDivisor.Sladkey.UpperSL

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: linking the real recursion tree to `fallback_sum_bound`

* `pathNode n C N l`   : the node reached from `N` by the path `l` (`false` = left child),
  `none` if the path runs through a leaf.
* `pathNode_F`         : the Farey pair of that node is `N.F.walk l`.
* `antiCh_of_leaves`   : any set of `(root, path)` pairs that land on leaves is an antichain.
* `fallback_run_bound` : the cost of any finite set of fallback leaves is
  `≤ 9.6/(c√7) · t · (1 + ln n / 6)`, given (DL) and (SL) on those leaves.
  Here (SL) is stated about the *real* post-strip axis (`w` for a left child, `h` otherwise).
-/

namespace DirichletDivisor
namespace Sladkey

/-- Node reached from `N` by the path `l` (`false` = left child, `true` = right child). -/
def pathNode (n C : ℕ) : Node → List Bool → Option Node
  | N, [] => some N
  | N, x :: l =>
    match step n C N with
    | .leaf _ _ => none
    | .branch _ L R => pathNode n C (cond x R L) l

theorem pathNode_nil (n C : ℕ) (N : Node) : pathNode n C N [] = some N := by
  simp [pathNode]

theorem pathNode_cons_leaf (n C : ℕ) (N : Node) (x : Bool) (l : List Bool)
    (k : LeafKind) (w : ℕ) (hs : step n C N = .leaf k w) :
    pathNode n C N (x :: l) = none := by
  simp [pathNode, hs]

theorem pathNode_cons_branch (n C : ℕ) (N L R : Node) (x : Bool) (l : List Bool) (w : ℕ)
    (hs : step n C N = .branch w L R) :
    pathNode n C N (x :: l) = pathNode n C (cond x R L) l := by
  simp [pathNode, hs]

/-- The Farey pair of a path node is the corresponding walk from the start node. -/
theorem pathNode_F (n C : ℕ) : ∀ (l : List Bool) (N M : Node),
    pathNode n C N l = some M → M.F = N.F.walk l := by
  intro l
  induction l with
  | nil =>
    intro N M h
    rw [pathNode_nil] at h
    cases h
    rfl
  | cons x l ih =>
    intro N M h
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rw [pathNode_cons_leaf n C N x l k w hs] at h
      cases h
    · rw [pathNode_cons_branch n C N L R x l w hs] at h
      obtain ⟨hL, hR⟩ := step_branch_F n C N L R w hs
      cases x
      · have := ih L M h
        rw [this, hL]
        rfl
      · have := ih R M h
        rw [this, hR]
        rfl

/-- For a root family with `(root s).F = rootS s`, path nodes have `F = nodeF (s, l)`. -/
theorem pathNode_nodeF (n C : ℕ) (root : ℕ → Node) (hroot : ∀ s, (root s).F = rootS s)
    (x : ℕ × List Bool) (M : Node) (h : pathNode n C (root x.1) x.2 = some M) :
    M.F = nodeF x := by
  rw [pathNode_F n C x.2 _ M h, hroot]
  rfl

theorem pathNode_append (n C : ℕ) : ∀ (l l' : List Bool) (N M : Node),
    pathNode n C N l = some M → pathNode n C N (l ++ l') = pathNode n C M l' := by
  intro l l'
  induction l with
  | nil =>
    intro N M h
    rw [pathNode_nil] at h
    cases h
    rfl
  | cons x l ih =>
    intro N M h
    rw [List.cons_append]
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rw [pathNode_cons_leaf n C N x l k w hs] at h
      cases h
    · rw [pathNode_cons_branch n C N L R x l w hs] at h
      rw [pathNode_cons_branch n C N L R x (l ++ l') w hs]
      exact ih _ M h

/-- A leaf has no strict descendants. -/
theorem pathNode_leaf_ext (n C : ℕ) (N M : Node) (l : List Bool)
    (h : pathNode n C N l = some M) (k : LeafKind) (w : ℕ) (hs : step n C M = .leaf k w)
    (x : Bool) (l' : List Bool) : pathNode n C N (l ++ x :: l') = none := by
  rw [pathNode_append n C l (x :: l') N M h, pathNode_cons_leaf n C M x l' k w hs]

/-- A set of `(root, path)` pairs, all landing on leaves of the tree, is an antichain. -/
theorem antiCh_of_leaves (n C : ℕ) (root : ℕ → Node) (S : Finset (ℕ × List Bool))
    (hS : ∀ x ∈ S, ∃ M k w, pathNode n C (root x.1) x.2 = some M ∧ step n C M = .leaf k w) :
    AntiCh S := by
  intro x hx y hy hxy hpre
  obtain ⟨M, k, w, hM, hs⟩ := hS x hx
  obtain ⟨M', k', w', hM', _⟩ := hS y hy
  obtain ⟨r, hr⟩ := hpre
  rcases r with _ | ⟨b, r'⟩
  · apply Prod.ext hxy
    rw [← hr]
    simp
  · exfalso
    have hnone : pathNode n C (root y.1) y.2 = none := by
      rw [← hr, ← hxy]
      exact pathNode_leaf_ext n C _ M x.2 hM k w hs b r'
    rw [hnone] at hM'
    cases hM'

/-- Work charged to a leaf (the `work` field of the outcome). -/
def leafWork : Outcome → ℕ
  | .leaf _ w => w
  | .branch w _ _ => w

/-- Work of the node `x = (s, path)` of the tree rooted at `root s` (`0` off the tree). -/
def nodeWork (n C : ℕ) (root : ℕ → Node) (x : ℕ × List Bool) : ℕ :=
  match pathNode n C (root x.1) x.2 with
  | some M => leafWork (step n C M)
  | none => 0

/-- The post-strip axis controlled by the span law: `w` for a left child, `h` otherwise. -/
def kpost (l : List Bool) (P : Node) : ℕ :=
  if l.getLast? = some false then P.w else P.h

/-- **Upper bound for any finite set of fallback leaves of the real tree.** -/
theorem fallback_run_bound (n C : ℕ) (hC : C = 10) (root : ℕ → Node)
    (S : Finset (ℕ × List Bool)) (hs : ∀ x ∈ S, 1 ≤ x.1)
    (hfb : ∀ x ∈ S, ∃ M r w, pathNode n C (root x.1) x.2 = some M ∧
      step n C M = .leaf (.fallback r) w)
    (Nn : ℕ) (t c : ℝ) (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (hc : 0 < c) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn) (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hDL : ∀ x ∈ S, c * t < ((nodeF x).D : ℝ))
    (hSL : ∀ x ∈ S, ∀ M, pathNode n C (root x.1) x.2 = some M →
      (kpost x.2 (postStrip n M) : ℝ) < mstar n (nodeF x) + 1) :
    (∑ x ∈ S, (nodeWork n C root x : ℝ)) ≤
      9.6 / (c * Real.sqrt 7) * t * (1 + Real.log n / 6) := by
  have hAnti : AntiCh S := by
    apply antiCh_of_leaves n C root S
    intro x hx
    obtain ⟨M, r, w, hM, hst⟩ := hfb x hx
    exact ⟨M, _, w, hM, hst⟩
  refine fallback_sum_bound S hAnti hs (nodeWork n C root) n Nn t c hn ht hc hN hNn hNn2 hDL ?_
  intro x hx
  obtain ⟨M, r, w, hM, hst⟩ := hfb x hx
  obtain ⟨hw, hw1, hw2⟩ := step_fallback n C M r w hst
  refine ⟨kpost x.2 (postStrip n M), ?_, hSL x hx M hM, ?_⟩
  · unfold kpost
    split_ifs <;> omega
  · have hwork : nodeWork n C root x = w := by
      unfold nodeWork
      rw [hM]
      simp [hst, leafWork]
    rw [hwork]
    unfold kpost
    split_ifs <;> omega

end Sladkey
end DirichletDivisor
