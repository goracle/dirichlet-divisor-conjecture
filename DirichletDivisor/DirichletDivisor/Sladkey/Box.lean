import DirichletDivisor.Sladkey.Offset

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: `TreeHq` from the span-law box invariant

The cited input `TreeHq` (branch still decreasing at `t + 1`) is a consequence of the **span law**
`g_w ≤ 0` (right_chain_strips Thm 11, via span_law Prop. 1), the same source as the per-leaf
hypothesis (SL):

`BoxAt n N2 : q (w + c₁)² ≤ n K²`,   i.e. `w + c₁ ≤ K √(n/q)`.

At a post-strip branch node the code's test `u₄ < w` gives `⌊T⌋ + 1 = u₄ + c₁ + 1 ≤ w + c₁`, hence
`q (⌊T⌋+1)² ≤ q (w+c₁)² ≤ n K²`, which is `HqAt`.

* `step_branch_u4_lt`  : at a branch node, `u₄Raw < w + c₁` for the post-strip node;
* `hqAt_of_box`        : `BoxAt` + the two branch facts ⇒ `HqAt`;
* `TreeBox`, `treeHq_of_treeBox` : the tree version;
* `total_work_upper_final_box` : `total_work_upper_final_off` with `TreeHq` replaced by `TreeBox`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- The span-law box invariant at a (post-strip) node: `g_w ≤ 0`, i.e. `q (w + c₁)² ≤ n K²`. -/
def BoxAt (n : ℕ) (N2 : Node) : Prop :=
  (N2.F.q : ℤ) * ((N2.w : ℤ) + (N2.c1 : ℤ)) ^ 2 ≤ (n : ℤ) * (N2.F.K : ℤ) ^ 2

theorem step_branch_u4_lt (n C : ℕ) (N L R : Node) (w : ℕ) (h : step n C N = .branch w L R) :
    (postStrip n N).u4Raw n < (postStrip n N).w + (postStrip n N).c1 := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  omega

theorem hqAt_of_box (n : ℕ) (N2 : Node) (hbox : BoxAt n N2) (h1 : N2.c1 ≤ N2.u4Raw n)
    (h2 : N2.u4Raw n < N2.w + N2.c1) : HqAt n N2 := by
  unfold HqAt
  have hu : ((u4of n N2 : ℕ) : ℤ) + (N2.c1 : ℤ) = (N2.u4Raw n : ℤ) := by
    unfold u4of
    have h0 : (0 : ℤ) ≤ (N2.u4Raw n : ℤ) - (N2.c1 : ℤ) := by omega
    rw [Int.toNat_of_nonneg h0]
    ring
  rw [hu]
  have hle : (N2.u4Raw n : ℤ) + 1 ≤ (N2.w : ℤ) + (N2.c1 : ℤ) := by omega
  have hq : (0 : ℤ) ≤ (N2.F.q : ℤ) := Int.natCast_nonneg _
  have h0 : (0 : ℤ) ≤ (N2.u4Raw n : ℤ) + 1 := by positivity
  calc (N2.F.q : ℤ) * ((N2.u4Raw n : ℤ) + 1) ^ 2
      ≤ (N2.F.q : ℤ) * ((N2.w : ℤ) + (N2.c1 : ℤ)) ^ 2 :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ h0 hle 2) hq
    _ ≤ (n : ℤ) * (N2.F.K : ℤ) ^ 2 := hbox

/-- `BoxAt` at the post-strip node of every branch of the fuel-`fuel` tree. -/
def TreeBox (n C : ℕ) : ℕ → Node → Prop
  | 0, _ => True
  | fuel + 1, N =>
    match step n C N with
    | .leaf _ _ => True
    | .branch _ L R => BoxAt n (postStrip n N) ∧ TreeBox n C fuel L ∧ TreeBox n C fuel R

theorem treeHq_of_treeBox (n C : ℕ) : ∀ (fuel : ℕ) (N : Node),
    TreeBox n C fuel N → TreeHq n C fuel N := by
  intro fuel
  induction fuel with
  | zero => intro N _; trivial
  | succ f ih =>
    intro N hB
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · simp only [TreeHq, hs]
    · simp only [TreeBox, hs] at hB
      obtain ⟨hb, hL, hR⟩ := hB
      simp only [TreeHq, hs]
      have hc := step_branch_c1_lt n C N L R w hs
      have hu := step_branch_u4_lt n C N L R w hs
      exact ⟨hqAt_of_box n _ hb (by omega) hu, ih L hL, ih R hR⟩

/-- **Total work upper bound**, with `TreeHq` replaced by the span-law box invariant. -/
theorem total_work_upper_final_box (n C F : ℕ) (hC : 1 ≤ C) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (W H C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ) (hrs : rs0 ⊆ Finset.Icc 1 R)
    (t c' : ℝ) (hn : (n : ℝ) = t ^ 3) (hn0 : 0 < n) (ht : 0 < t)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hX2pos : ∀ s ∈ rs0, 0 < X2 s)
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0, Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : ∀ s ∈ rs0, C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s)
    (hC2 : ∀ s ∈ rs0, C2 s = s * X2 s + Y2 s)
    (hW : ∀ s ∈ rs0, (W s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (H s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (hT : ∀ s ∈ rs0, 0 < W s → 0 < H s →
      TreeBox n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)))
    (Ub : ℝ)
    (hfb : (∑ s ∈ rs0.filter (fun s => 0 < W s ∧ 0 < H s),
      (runFb n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) : ℝ)) ≤ Ub) :
    (∑ s ∈ rs0, ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) + Ub :=
  total_work_upper_final_off n C F hC hF hF1 W H C1 C2 X2 Y2 Y5 rs0 R hrs t c' hn hn0 ht hR0 hRt
    hX2 hX2pos hY2 hY5 hC1 hC2 hW hH
    (fun s hs hw hh => treeHq_of_treeBox n C F _ (hT s hs hw hh)) Ub hfb

end Sladkey
end DirichletDivisor
