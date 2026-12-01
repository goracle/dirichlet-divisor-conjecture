import DirichletDivisor.Sladkey.Fold
import DirichletDivisor.Sladkey.Chain
import DirichletDivisor.Sladkey.Spine

set_option linter.style.whitespace false

/-!
# Sladkey: fuel (step 3 of the `hex` plan)

* `fbP_of_path` : a fallback leaf reached by a path of length `< fuel` is listed in `fbP n C fuel`
  (converse of `fbP_mem`);
* `child_D_gt`, `walk_D_ge` : one step strictly increases `D`, so the depth of a node is at most
  its `D` (`(F.walk l).D ≥ F.D + l.length`);
* `fbP_of_path_D` : a fallback leaf with `D ≤ F` (hence depth `≤ D ≤ F`, strictly below `F` once
  `D < F`) is in `fbP`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem fbP_of_path (n C : ℕ) : ∀ (l : List Bool) (fuel : ℕ) (N M : Node) (r : FallbackReason)
    (w : ℕ), l.length < fuel → pathNode n C N l = some M →
    step n C M = .leaf (.fallback r) w → l ∈ fbP n C fuel N := by
  intro l
  induction l with
  | nil =>
    intro fuel N M r w hlen h hs
    rw [pathNode_nil] at h
    cases h
    cases fuel with
    | zero => exact absurd hlen (by simp)
    | succ f => simp [fbP, hs]
  | cons x l ih =>
    intro fuel N M r w hlen h hs
    cases fuel with
    | zero => exact absurd hlen (by simp)
    | succ f =>
      have hlen' : l.length < f := by simpa using hlen
      rcases hN : step n C N with ⟨k, w'⟩ | ⟨w', L, R⟩
      · rw [pathNode_cons_leaf n C N x l k w' hN] at h
        cases h
      · rw [pathNode_cons_branch n C N L R x l w' hN] at h
        have key := ih f (cond x R L) M r w hlen' h hs
        simp only [fbP, hN, List.mem_append, List.mem_map]
        cases x
        · exact Or.inl ⟨l, key, rfl⟩
        · exact Or.inr ⟨l, key, rfl⟩

theorem child_D_gt (F : Farey) (x : Bool) : F.D < (F.child x).D := by
  have hK := F.K_pos
  cases x
  · show F.D < F.leftChild.D
    rw [Farey.leftChild_D, Farey.D_eq]; omega
  · show F.D < F.rightChild.D
    rw [Farey.rightChild_D, Farey.D_eq]; omega

theorem walk_D_ge : ∀ (l : List Bool) (F : Farey), F.D + l.length ≤ (F.walk l).D := by
  intro l
  induction l with
  | nil => intro F; simp
  | cons x l ih =>
    intro F
    rw [Farey.walk_cons]
    have h1 := ih (F.child x)
    have h2 := child_D_gt F x
    simp only [List.length_cons]
    omega

/-- A fallback leaf of `root s`, with `D < fuel`, is listed in `fbP n C fuel (root s)`. -/
theorem fbP_of_path_D (n C : ℕ) (root : ℕ → Node) (s : ℕ)
    (l : List Bool) (fuel : ℕ) (M : Node) (r : FallbackReason) (w : ℕ)
    (hD : (nodeF (s, l)).D < fuel) (h : pathNode n C (root s) l = some M)
    (hs : step n C M = .leaf (.fallback r) w) : l ∈ fbP n C fuel (root s) := by
  apply fbP_of_path n C l fuel (root s) M r w _ h hs
  have h1 := walk_D_ge l (rootS s)
  have h2 : (nodeF (s, l)).D = ((rootS s).walk l).D := rfl
  omega

end Sladkey
end DirichletDivisor
