import DirichletDivisor.Sladkey.Total

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: the weighted span budget (research note §5), control-flow part

* `spanX N = b₂ w + b₁ h`.
* `stepCore_span` / `step_span` : at a branch, `X_L + X_R + b₂ ≤ X` (exact identity
  `X − X_L − X_R = b₂ + b₁ (v₄ − v₅)`), given the *monotonicity* `v₅ ≤ v₄` (`MonoAt`, a cited
  hypothesis — the "positive Farey branch is monotone" convention of the note).
* strips only decrease `X`.
* `frontier_span` : over any tree with `TreeMono`, `∑_{frontier} X + #branches ≤ X(root)`.
-/

namespace DirichletDivisor
namespace Sladkey

def spanX (N : Node) : ℕ := N.F.b2 * N.w + N.F.b1 * N.h

/-- The tangent column `u₄` of a post-strip node. -/
def u4of (n : ℕ) (N2 : Node) : ℕ := (((N2.u4Raw n : ℕ) : ℤ) - (N2.c1 : ℤ)).toNat

/-- Monotonicity at the chop: `v₅ ≤ v₄` (cited convention). -/
def MonoAt (n : ℕ) (N2 : Node) : Prop :=
  N2.Vfloor n (u4of n N2 + 1) ≤ N2.Vfloor n (u4of n N2)

theorem farey_b2_pos (F : Farey) : 0 < F.b2 := by
  rcases Nat.eq_zero_or_pos F.b2 with h0 | h0
  · have h := F.det
    rw [h0, Nat.mul_zero] at h
    exact absurd h.symm (Nat.succ_ne_zero _)
  · exact h0

theorem span_arith (b1 b2 w h u4 v4 v5 : ℕ) (hv : v5 ≤ v4) (hw : u4 + 1 + v5 < w)
    (hh : u4 + v4 < h) :
    (b1 + b2) * u4 + b1 * (h - (u4 + v4)) + (b2 * (w - (u4 + 1 + v5)) + (b1 + b2) * v5) + b2
      ≤ b2 * w + b1 * h := by
  obtain ⟨d, rfl⟩ : ∃ d, h = u4 + v4 + d := ⟨h - (u4 + v4), by omega⟩
  obtain ⟨e, rfl⟩ : ∃ e, w = u4 + 1 + v5 + e := ⟨w - (u4 + 1 + v5), by omega⟩
  simp only [Nat.add_sub_cancel_left]
  have := Nat.mul_le_mul_left b1 hv
  nlinarith [this]

theorem child_span (N2 : Node) (u4 v4 v5 : ℕ) (hv : v5 ≤ v4) (hw : u4 + 1 + v5 < N2.w)
    (hh : u4 + v4 < N2.h) :
    spanX (N2.child1 u4 (u4 + v4)) + spanX (N2.child2 (u4 + 1 + v5) v5) + N2.F.b2
      ≤ spanX N2 := by
  simp only [spanX, Node.child1, Node.child2, Farey.leftChild, Farey.rightChild]
  exact span_arith N2.F.b1 N2.F.b2 N2.w N2.h u4 v4 v5 hv hw hh

theorem stepCore_span (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) (hm : MonoAt n N2) :
    spanX L + spanX R + N2.F.b2 ≤ spanX N2 := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  unfold MonoAt u4of at hm
  refine child_span N2 _ _ _ ?_ ?_ ?_
  · exact Int.toNat_le_toNat hm
  · omega
  · omega

theorem strip1_span_le (n : ℕ) (N : Node) : spanX (strip1 n N) ≤ spanX N := by
  unfold strip1
  split_ifs
  · show N.F.b2 * N.w + N.F.b1 * (N.h - 1) ≤ N.F.b2 * N.w + N.F.b1 * N.h
    exact Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.sub_le _ _)) _
  · exact le_refl _

theorem strip2_span_le (n : ℕ) (N : Node) : spanX (strip2 n N) ≤ spanX N := by
  unfold strip2
  split_ifs
  · show N.F.b2 * (N.w - 1) + N.F.b1 * N.h ≤ N.F.b2 * N.w + N.F.b1 * N.h
    exact Nat.add_le_add_right (Nat.mul_le_mul_left _ (Nat.sub_le _ _)) _
  · exact le_refl _

theorem postStrip_span_le (n : ℕ) (N : Node) : spanX (postStrip n N) ≤ spanX N :=
  le_trans (strip2_span_le n _) (strip1_span_le n N)

theorem step_span (n C : ℕ) (N L R : Node) (w : ℕ)
    (h : step n C N = .branch w L R) (hm : MonoAt n (postStrip n N)) :
    spanX L + spanX R + N.F.b2 ≤ spanX N := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  have h1 := stepCore_span n C _ L R w h hm
  rw [postStrip_F n N] at h1
  exact le_trans h1 (postStrip_span_le n N)

/-- Monotonicity (`MonoAt`) at every branch node of the fuel-`fuel` tree. -/
def TreeMono (n C : ℕ) : ℕ → Node → Prop
  | 0, _ => True
  | fuel + 1, N =>
    match step n C N with
    | .leaf _ _ => True
    | .branch _ L R => MonoAt n (postStrip n N) ∧ TreeMono n C fuel L ∧ TreeMono n C fuel R

/-- The nodes at the frontier: leaves, and fuel-exhausted stubs. -/
def leafNodes (n C : ℕ) : ℕ → Node → List Node
  | 0, N => [N]
  | fuel + 1, N =>
    match step n C N with
    | .leaf _ _ => [N]
    | .branch _ L R => leafNodes n C fuel L ++ leafNodes n C fuel R

def brCount (n C : ℕ) : ℕ → Node → ℕ
  | 0, _ => 0
  | fuel + 1, N =>
    match step n C N with
    | .leaf _ _ => 0
    | .branch _ L R => 1 + brCount n C fuel L + brCount n C fuel R

/-- **Span budget**: frontier spans plus branch count are at most the root span. -/
theorem frontier_span (n C : ℕ) : ∀ (fuel : ℕ) (N : Node), TreeMono n C fuel N →
    ((leafNodes n C fuel N).map spanX).sum + brCount n C fuel N ≤ spanX N := by
  intro fuel
  induction fuel with
  | zero => intro N _; simp [leafNodes, brCount]
  | succ f ih =>
    intro N hT
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · simp [leafNodes, brCount, hs]
    · simp only [TreeMono, hs] at hT
      obtain ⟨hm, hL, hR⟩ := hT
      have h1 := step_span n C N L R w hs hm
      have h2 := ih L hL
      have h3 := ih R hR
      have h4 := farey_b2_pos N.F
      simp only [leafNodes, brCount, hs, List.map_append, List.sum_append]
      omega

end Sladkey
end DirichletDivisor
