import DirichletDivisor.Sladkey.TreeArith

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: the two integer inequalities of `ArithAt` from a size condition

At a branch node (post-strip) with `T = K + 2p`, the tangent column is `t = ⌊T √(n/D)⌋`
(`u4Raw`), and `T² = 4pD + 1`.  Writing `t² D ≤ T² n < (t+1)² D`:

* `4 p n ≤ t²`        follows from `D (2t+1) ≤ n`,
* `q (t+1)² ≤ n K²`   follows from `q D (2t+1) ≤ n (p + K)`.

(Both are "the node is small relative to `n`": `D t ≲ n`, i.e. roughly `D^(3/2) ≲ √n`.)
`SizeAt` packages these; `treeArith_of_treeSize` and `total_work_upper_final''` discharge the
`TreeArith` hypothesis of `total_work_upper_final'` to `SizeAt` at every branch node.
The condition `c₁ ≤ u₄Raw` needed to unfold `u4of` is automatic at a branch (`step_branch_c1`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem arith_core (p q K D t n : ℤ) (hK2 : K ^ 2 = 4 * p * q + 1) (hD : D = p + q + K)
    (hDpos : 0 < D) (hq0 : 0 ≤ q)
    (hA : t * t * D ≤ (K + 2 * p) ^ 2 * n) (hB : (K + 2 * p) ^ 2 * n < (t + 1) * (t + 1) * D)
    (hs1 : D * (2 * t + 1) ≤ n) (hs2 : q * D * (2 * t + 1) ≤ n * (p + K)) :
    4 * p * n ≤ t ^ 2 ∧ q * (t + 1) ^ 2 ≤ n * K ^ 2 := by
  have hT : (K + 2 * p) ^ 2 = 4 * p * D + 1 := by
    rw [hD]; nlinarith [hK2]
  rw [hT] at hA hB
  constructor
  · have key : D * (4 * p * n) < D * t ^ 2 := by nlinarith [hB, hs1]
    exact le_of_lt (lt_of_mul_lt_mul_left key hDpos.le)
  · have h1 : q * (t * t * D) ≤ q * ((4 * p * D + 1) * n) := mul_le_mul_of_nonneg_left hA hq0
    have hDn : D * n = (p + q + K) * n := by rw [hD]
    have hnK : n * K ^ 2 = n * (4 * p * q + 1) := by rw [hK2]
    have key : D * (q * (t + 1) ^ 2) ≤ D * (n * (4 * p * q + 1)) := by
      nlinarith [h1, hs2, hDn]
    rw [hnK]
    exact le_of_mul_le_mul_left key hDpos

/-- The size condition at a post-strip branch node (with `t = u4Raw`). -/
def SizeAt (n : ℕ) (N2 : Node) : Prop :=
  0 < N2.F.b1 ∧
  N2.F.D * (2 * N2.u4Raw n + 1) ≤ n ∧
  N2.F.q * N2.F.D * (2 * N2.u4Raw n + 1) ≤ n * (N2.F.p + N2.F.K)

theorem arithAt_of_size (n : ℕ) (N2 : Node) (hc1 : N2.c1 ≤ N2.u4Raw n) (h : SizeAt n N2) :
    ArithAt n N2 := by
  obtain ⟨hb1, hs1, hs2⟩ := h
  have hK2 : N2.F.K ^ 2 = 4 * N2.F.p * N2.F.q + 1 := N2.F.K_sq
  have hDe : N2.F.D = N2.F.p + N2.F.q + N2.F.K := N2.F.D_eq
  have hKpos : 0 < N2.F.K := farey_K_pos N2.F
  have hDpos : 0 < N2.F.D := by rw [hDe]; omega
  have ht : N2.u4Raw n = Nat.sqrt ((N2.F.K + 2 * N2.F.p) ^ 2 * n / N2.F.D) := rfl
  have h1 : N2.u4Raw n * N2.u4Raw n ≤ (N2.F.K + 2 * N2.F.p) ^ 2 * n / N2.F.D := by
    rw [ht]; exact Nat.sqrt_le _
  have h2 : (N2.F.K + 2 * N2.F.p) ^ 2 * n / N2.F.D <
      (N2.u4Raw n + 1) * (N2.u4Raw n + 1) := by
    rw [ht]; exact Nat.lt_succ_sqrt _
  have hA : N2.u4Raw n * N2.u4Raw n * N2.F.D ≤ (N2.F.K + 2 * N2.F.p) ^ 2 * n :=
    le_trans (Nat.mul_le_mul_right _ h1) (Nat.div_mul_le_self _ _)
  have hB : (N2.F.K + 2 * N2.F.p) ^ 2 * n < (N2.u4Raw n + 1) * (N2.u4Raw n + 1) * N2.F.D :=
    (Nat.div_lt_iff_lt_mul hDpos).mp h2
  have hAz : ((N2.u4Raw n : ℕ) : ℤ) * (N2.u4Raw n : ℕ) * (N2.F.D : ℤ) ≤
      ((N2.F.K : ℤ) + 2 * (N2.F.p : ℤ)) ^ 2 * (n : ℤ) := by exact_mod_cast hA
  have hBz : ((N2.F.K : ℤ) + 2 * (N2.F.p : ℤ)) ^ 2 * (n : ℤ) <
      (((N2.u4Raw n : ℕ) : ℤ) + 1) * (((N2.u4Raw n : ℕ) : ℤ) + 1) * (N2.F.D : ℤ) := by
    exact_mod_cast hB
  have hs1z : (N2.F.D : ℤ) * (2 * ((N2.u4Raw n : ℕ) : ℤ) + 1) ≤ (n : ℤ) := by
    exact_mod_cast hs1
  have hs2z : (N2.F.q : ℤ) * (N2.F.D : ℤ) * (2 * ((N2.u4Raw n : ℕ) : ℤ) + 1) ≤
      (n : ℤ) * ((N2.F.p : ℤ) + (N2.F.K : ℤ)) := by exact_mod_cast hs2
  have hK2z : (N2.F.K : ℤ) ^ 2 = 4 * (N2.F.p : ℤ) * (N2.F.q : ℤ) + 1 := by exact_mod_cast hK2
  have hDez : (N2.F.D : ℤ) = (N2.F.p : ℤ) + (N2.F.q : ℤ) + (N2.F.K : ℤ) := by
    exact_mod_cast hDe
  have hDposz : (0 : ℤ) < (N2.F.D : ℤ) := by exact_mod_cast hDpos
  have core := arith_core (N2.F.p : ℤ) (N2.F.q : ℤ) (N2.F.K : ℤ) (N2.F.D : ℤ)
    ((N2.u4Raw n : ℕ) : ℤ) (n : ℤ) hK2z hDez hDposz (Nat.cast_nonneg _) hAz hBz hs1z hs2z
  have h0 : (0 : ℤ) ≤ ((N2.u4Raw n : ℕ) : ℤ) - (N2.c1 : ℤ) := by
    have : (N2.c1 : ℤ) ≤ ((N2.u4Raw n : ℕ) : ℤ) := by exact_mod_cast hc1
    linarith
  have hu : ((u4of n N2 : ℕ) : ℤ) + (N2.c1 : ℤ) = ((N2.u4Raw n : ℕ) : ℤ) := by
    unfold u4of
    rw [Int.toNat_of_nonneg h0]
    ring
  refine ⟨hb1, ?_, ?_⟩
  · rw [hu]; exact core.1
  · rw [hu]; exact core.2

theorem step_branch_c1 (n C : ℕ) (N L R : Node) (w : ℕ) (h : step n C N = .branch w L R) :
    (postStrip n N).c1 ≤ (postStrip n N).u4Raw n := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  omega

/-- `SizeAt` at the post-strip node of every branch of the fuel-`fuel` tree. -/
def TreeSize (n C : ℕ) : ℕ → Node → Prop
  | 0, _ => True
  | fuel + 1, N =>
    match step n C N with
    | .leaf _ _ => True
    | .branch _ L R => SizeAt n (postStrip n N) ∧ TreeSize n C fuel L ∧ TreeSize n C fuel R

theorem treeArith_of_treeSize (n C : ℕ) : ∀ (fuel : ℕ) (N : Node),
    TreeSize n C fuel N → TreeArith n C fuel N := by
  intro fuel
  induction fuel with
  | zero => intro N _; trivial
  | succ f ih =>
    intro N hT
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · simp only [TreeArith, hs]
    · simp only [TreeSize, hs] at hT
      obtain ⟨ha, hL, hR⟩ := hT
      simp only [TreeArith, hs]
      exact ⟨arithAt_of_size n _ (step_branch_c1 n C N L R w hs) ha, ih L hL, ih R hR⟩

/-- **Total work upper bound**, with monotonicity discharged to the size condition `SizeAt`. -/
theorem total_work_upper_final'' (n C F : ℕ) (hC : 1 ≤ C) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (W H C1 C2 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ) (hrs : rs0 ⊆ Finset.Icc 1 R)
    (t c' : ℝ) (hn : (n : ℝ) = t ^ 3) (hn0 : 0 < n) (ht : 0 < t)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (hWH : ∀ s ∈ rs0, W s + H s + (Nat.sqrt (n / (s + 1)) + 1) = Nat.sqrt (n / s))
    (hT : ∀ s ∈ rs0, 0 < W s → 0 < H s →
      TreeSize n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)))
    (Ub : ℝ)
    (hfb : (∑ s ∈ rs0.filter (fun s => 0 < W s ∧ 0 < H s),
      (runFb n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) : ℝ)) ≤ Ub) :
    (∑ s ∈ rs0, ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) + Ub :=
  total_work_upper_final' n C F hC hF hF1 W H C1 C2 rs0 R hrs t c' hn hn0 ht hR0 hRt hWH
    (fun s hs hw hh => treeArith_of_treeSize n C F _ (hT s hs hw hh)) Ub hfb

end Sladkey
end DirichletDivisor
