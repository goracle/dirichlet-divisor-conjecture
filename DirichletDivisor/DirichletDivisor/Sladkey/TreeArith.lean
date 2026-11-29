import DirichletDivisor.Sladkey.RootSpan
import DirichletDivisor.Sladkey.FloorMono

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: `TreeMono` from two integer inequalities per branch node

`ArithAt n N2` is the pair of integer conditions at `t = u₄ + c₁` of `FloorMono`:

* `4 p n ≤ t²`            (radicals real),
* `q (t+1)² ≤ n K²`       (branch still decreasing at `t + 1`),

plus `b₁ > 0` (so `p = a₁ b₁ > 0`; `a₁ > 0` and `K > 0` follow from the Farey determinant).
`TreeArith` asks `ArithAt` of the post-strip node at every branch of the fuel-`fuel` tree, and
`treeMono_of_treeArith` turns it into `TreeMono`.  `total_work_upper_final'` is
`total_work_upper_final` with the cited `TreeMono` hypothesis replaced by `TreeArith`.
-/

namespace DirichletDivisor
namespace Sladkey

def ArithAt (n : ℕ) (N2 : Node) : Prop :=
  0 < N2.F.b1 ∧
  4 * (N2.F.p : ℤ) * (n : ℤ) ≤ ((u4of n N2 : ℤ) + (N2.c1 : ℤ)) ^ 2 ∧
  (N2.F.q : ℤ) * (((u4of n N2 : ℤ) + (N2.c1 : ℤ)) + 1) ^ 2 ≤ (n : ℤ) * (N2.F.K : ℤ) ^ 2

theorem farey_a1_pos (F : Farey) : 0 < F.a1 := by
  rcases Nat.eq_zero_or_pos F.a1 with h0 | h0
  · have h := F.det
    rw [h0, Nat.zero_mul] at h
    omega
  · exact h0

theorem farey_K_pos (F : Farey) : 0 < F.K := by
  have h := F.det
  unfold Farey.K
  nlinarith [Nat.zero_le (F.a2 * F.b1)]

theorem monoAt_of_arithAt (n : ℕ) (N2 : Node) (h : ArithAt n N2) : MonoAt n N2 := by
  obtain ⟨hb1, hD, hq⟩ := h
  have hp : 0 < N2.F.p := Nat.mul_pos (farey_a1_pos N2.F) hb1
  exact MonoAt_of_arith n N2 (farey_K_pos N2.F) hp hD hq

/-- `ArithAt` at the post-strip node of every branch of the fuel-`fuel` tree. -/
def TreeArith (n C : ℕ) : ℕ → Node → Prop
  | 0, _ => True
  | fuel + 1, N =>
    match step n C N with
    | .leaf _ _ => True
    | .branch _ L R => ArithAt n (postStrip n N) ∧ TreeArith n C fuel L ∧ TreeArith n C fuel R

theorem treeMono_of_treeArith (n C : ℕ) : ∀ (fuel : ℕ) (N : Node),
    TreeArith n C fuel N → TreeMono n C fuel N := by
  intro fuel
  induction fuel with
  | zero => intro N _; trivial
  | succ f ih =>
    intro N hT
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · simp only [TreeMono, hs]
    · simp only [TreeArith, hs] at hT
      obtain ⟨ha, hL, hR⟩ := hT
      simp only [TreeMono, hs]
      exact ⟨monoAt_of_arithAt n _ ha, ih L hL, ih R hR⟩

/-- **Total work upper bound**, with monotonicity discharged to the two integer inequalities. -/
theorem total_work_upper_final' (n C F : ℕ) (hC : 1 ≤ C) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (W H C1 C2 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ) (hrs : rs0 ⊆ Finset.Icc 1 R)
    (t c' : ℝ) (hn : (n : ℝ) = t ^ 3) (hn0 : 0 < n) (ht : 0 < t)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (hWH : ∀ s ∈ rs0, W s + H s + (Nat.sqrt (n / (s + 1)) + 1) = Nat.sqrt (n / s))
    (hT : ∀ s ∈ rs0, 0 < W s → 0 < H s →
      TreeArith n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)))
    (Ub : ℝ)
    (hfb : (∑ s ∈ rs0.filter (fun s => 0 < W s ∧ 0 < H s),
      (runFb n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) : ℝ)) ≤ Ub) :
    (∑ s ∈ rs0, ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) + Ub :=
  total_work_upper_final n C F hC hF hF1 W H C1 C2 rs0 R hrs t c' hn hn0 ht hR0 hRt hWH
    (fun s hs hw hh => treeMono_of_treeArith n C F _ (hT s hs hw hh)) Ub hfb

end Sladkey
end DirichletDivisor
