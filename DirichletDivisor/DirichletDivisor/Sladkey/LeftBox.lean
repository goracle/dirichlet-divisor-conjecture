import DirichletDivisor.Sladkey.SpanLaw
import DirichletDivisor.Sladkey.SpineEntry

set_option linter.style.whitespace false

/-!
# Sladkey: `g_w ≤ 0` at every left child (span_law Prop. 2, `g_{w,L} = θ − 1`)

The width half of the span-law box invariant is **free at a left child**: the child's column range
ends at `⌊T⌋ = u₄raw`, `T = (K+2p)√(n/D)`, and `q_L = D`, `K_L = K + 2p`, so

`q_L (w_L + c₁)² = D · u₄raw² ≤ (K+2p)² n = n K_L²`

is just `Nat.sqrt` of a floor-quotient.  Strips leave `w + c₁` alone, so the box survives `postStrip`.

* `u4Raw_box`            : `D · u₄raw² ≤ (K+2p)² n`;
* `boxAt_child1`         : `BoxAt` for `child1 u₄ v₆` when `u₄ + c₁ = u₄raw`;
* `boxAt_postStrip`      : `BoxAt` is invariant under `postStrip` (when `1 ≤ w`);
* `boxAt_left_child`     : `BoxAt` for the left child `L` of any branch, and for `postStrip n L`;
* `Box2'`, `TreeSpan'`, `treeSpan_of_treeSpan'` : `TreeSpan` with the left-child `BoxAt` discharged.
  What is left in `TreeSpan'` is exactly: `g ≤ 0` (`BoxAt'`) at every node, and `g_w ≤ 0` at roots
  and right children (right_chain_strips Thm 10/11).
-/

namespace DirichletDivisor
namespace Sladkey

theorem u4Raw_box (n : ℕ) (N2 : Node) :
    N2.F.D * (N2.u4Raw n) ^ 2 ≤ (N2.F.K + 2 * N2.F.p) ^ 2 * n := by
  unfold Node.u4Raw
  refine le_trans (Nat.mul_le_mul_left _ (Nat.sqrt_le' _)) ?_
  first
  | exact Nat.mul_div_le _ _
  | (rw [mul_comm]; exact Nat.div_mul_le_self _ _)

theorem boxAt_child1 (n : ℕ) (N2 : Node) (u4 v6 : ℕ) (h : u4 + N2.c1 = N2.u4Raw n) :
    BoxAt n (N2.child1 u4 v6) := by
  have key := u4Raw_box n N2
  have key' : (N2.F.D : ℤ) * (N2.u4Raw n : ℤ) ^ 2 ≤
      ((N2.F.K : ℤ) + 2 * (N2.F.p : ℤ)) ^ 2 * (n : ℤ) := by exact_mod_cast key
  have hu : (u4 : ℤ) + (N2.c1 : ℤ) = (N2.u4Raw n : ℤ) := by exact_mod_cast h
  unfold BoxAt
  simp only [Node.child1, Farey.leftChild_q, Farey.leftChild_K]
  push_cast
  rw [hu]
  nlinarith [key']

theorem boxAt_strip1 (n : ℕ) (N : Node) : BoxAt n (strip1 n N) ↔ BoxAt n N := by
  unfold strip1
  split_ifs <;> exact Iff.rfl

theorem boxAt_strip2 (n : ℕ) (N : Node) (hw : 1 ≤ N.w) :
    BoxAt n (strip2 n N) ↔ BoxAt n N := by
  unfold strip2
  split_ifs
  · have e : ((N.w - 1 : ℕ) : ℤ) + ((N.c1 + 1 : ℕ) : ℤ) = (N.w : ℤ) + (N.c1 : ℤ) := by omega
    unfold BoxAt
    simp only [e]
  · exact Iff.rfl

theorem boxAt_postStrip (n : ℕ) (N : Node) (hw : 1 ≤ N.w) :
    BoxAt n (postStrip n N) ↔ BoxAt n N := by
  unfold postStrip
  rw [boxAt_strip2 n _ (by rw [strip1_w]; exact hw), boxAt_strip1]

/-- **`g_w ≤ 0` at every left child** (box form), before and after its strips. -/
theorem boxAt_left_child (n C : ℕ) (P L R : Node) (w : ℕ) (h : step n C P = .branch w L R) :
    BoxAt n L ∧ BoxAt n (postStrip n L) := by
  obtain ⟨v4, -, hu, hL, -⟩ := step_branch_L_le n C P L R w h
  have hB : BoxAt n L := by
    rw [hL]
    exact boxAt_child1 n _ _ _ hu
  have hw : 1 ≤ L.w := by
    have := (step_branch_pos n C P L R w h).1
    omega
  exact ⟨hB, (boxAt_postStrip n L hw).2 hB⟩

/-- `Box2` with the width half waived at left children (`b = true`). -/
def Box2' (n : ℕ) (b : Bool) (N2 : Node) : Prop :=
  (b = true ∨ BoxAt n N2) ∧ BoxAt' n N2

/-- `TreeSpan` with the flag `b` = "this node is a left child". -/
def TreeSpan' (n C : ℕ) : ℕ → Bool → Node → Prop
  | 0, _, _ => True
  | fuel + 1, b, N =>
    match step n C N with
    | .leaf (.fallback _) _ => Box2' n b (postStrip n N)
    | .leaf _ _ => True
    | .branch _ L R =>
        Box2' n b (postStrip n N) ∧ TreeSpan' n C fuel true L ∧ TreeSpan' n C fuel false R

theorem box2_of_box2' (n : ℕ) (b : Bool) (M : Node) (hb : b = true → BoxAt n M)
    (h : Box2' n b M) : Box2 n M := by
  obtain ⟨h1, h2⟩ := h
  refine ⟨?_, h2⟩
  rcases h1 with h1 | h1
  · exact hb h1
  · exact h1

theorem treeSpan_of_treeSpan' (n C : ℕ) : ∀ (fuel : ℕ) (b : Bool) (N : Node),
    (b = true → BoxAt n (postStrip n N)) → TreeSpan' n C fuel b N → TreeSpan n C fuel N := by
  intro fuel
  induction fuel with
  | zero => intro b N _ _; trivial
  | succ f ih =>
    intro b N hb hT
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rcases k with _ | _ | r
      · simp only [TreeSpan, hs]
      · simp only [TreeSpan, hs]
      · simp only [TreeSpan, TreeSpan', hs] at hT ⊢
        exact box2_of_box2' n b _ hb hT
    · simp only [TreeSpan, TreeSpan', hs] at hT ⊢
      refine ⟨box2_of_box2' n b _ hb hT.1, ?_, ?_⟩
      · exact ih true L (fun _ => (boxAt_left_child n C N L R w hs).2) hT.2.1
      · exact ih false R (fun h => absurd h (by simp)) hT.2.2

end Sladkey
end DirichletDivisor
