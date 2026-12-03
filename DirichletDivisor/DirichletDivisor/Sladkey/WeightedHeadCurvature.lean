import DirichletDivisor.Sladkey.SurvEndpoint
import DirichletDivisor.Sladkey.LeftChainSurvive
import DirichletDivisor.Sladkey.Prop6Big
import DirichletDivisor.Sladkey.TreeSpan3RootWide
import DirichletDivisor.Sladkey.SurvBlockRight
import DirichletDivisor.Sladkey.WeightedRightBlockBand

set_option linter.style.whitespace false

/-!
# Sladkey (weighted): standard 2/5-curvature of a branching parent  (WP1 (a))

`leftStart_weightedEntryBounds` / `rightStart_weightedEntryBounds` need, for the parent `P` of a chain head,

    (P.F.D : ℝ) ≤ (2/5) * sqrt (n / P.F.D)            -- i.e. 25 D³ ≤ 4 n.

A branching `P` is a wide root, a left child, or a right child.

* `rootDataWide_curvature` : wide root, `D = 4 s + 2 ≤ (2/5) t`.
* `left_child_curvature_of_branch` : a left child `L` of a branch `P` that itself branches.  No `1000 p ≤ D`
  or `400 ≤ D` side condition is needed: `left_block_node` gives `16 q² D < n`, `left_child_K_small` gives
  `1560 p q² ≤ n`, and `leftCurv_arith` shows `max (16 q² D) (1560 p q²) ≥ (25/4) D³` for every Farey
  triple with `1 ≤ p`, `p + 1 ≤ q` (numerically the worst ratio over all Farey pairs with a, b < 60 is 0.60).
* `left_head_curvature_of_right_parent`: `P` a right child whose *left* child is wide (`11 ≤ L.w`):
  `left_child_B` (`1560 p_P D_P² ≤ n`) plus `q ≤ p` (so `D ≤ 5p`) gives the standard curvature.
* `right_head_curvature_of_right_parent`: the remaining head = right child of a right child case.
  Combining the right-block inequality with `right_child_K_small` gives the weaker `5/12` curvature
  (the weighted entry lemmas have already been weakened to accept this).
-/

namespace DirichletDivisor
namespace Sladkey

/-- Pure arithmetic: for a left-child Farey triple (`p < q`), the two survival/block bounds force the
2/5 curvature. -/
theorem leftCurv_arith (p q K D n : ℝ) (hp1 : 1 ≤ p) (hpq : p + 1 ≤ q) (hK0 : 0 ≤ K)
    (hK : K ^ 2 = 4 * p * q + 1) (hD : D = p + q + K)
    (hA : 16 * q ^ 2 * D ≤ n) (hB : 1560 * p * q ^ 2 ≤ n) :
    25 * D ^ 3 ≤ 4 * n := by
  have hq1 : 1 ≤ q := by linarith
  have hp0 : 0 < p := by linarith
  have hq0 : 0 < q := by linarith
  have hpq1 : 1 ≤ p * q := by nlinarith
  have hD0 : 0 < D := by rw [hD]; linarith
  have hK2q : K ≤ 2 * q := by
    by_contra hc
    push_neg at hc
    have h1 := mul_self_lt_mul_self (by linarith : (0 : ℝ) ≤ 2 * q) hc
    nlinarith [mul_le_mul_of_nonneg_left (show p ≤ q - 1 by linarith) hq0.le]
  have hDq : D ≤ 4 * q := by rw [hD]; linarith
  have hkey : D ^ 2 ≤ 5 / 4 * p ^ 2 + 5 / 4 * q ^ 2 + 45 / 2 * p * q + 5 := by
    have h1 : 2 * K * (p + q) ≤ 4 * K ^ 2 + (p + q) ^ 2 / 4 := by
      nlinarith [sq_nonneg (2 * K - (p + q) / 2)]
    have h2 : D ^ 2 = (p + q) ^ 2 + 2 * K * (p + q) + K ^ 2 := by rw [hD]; ring
    nlinarith [h1, h2, hK]
  have hpp : p ^ 2 ≤ p * q := by nlinarith
  have hkey2 : D ^ 2 ≤ 32 / 25 * q ^ 2 + 156 / 5 * p * q := by
    nlinarith [hkey, hpp, hpq1, sq_nonneg q]
  by_cases hc : 25 * D ^ 2 ≤ 32 * q ^ 2
  · have h1 := mul_le_mul_of_nonneg_left hc hD0.le
    nlinarith [h1, hA, mul_nonneg (sq_nonneg q) hD0.le]
  · push_neg at hc
    have h1 : D * (25 * D ^ 2 - 32 * q ^ 2) ≤ 4 * q * (25 * D ^ 2 - 32 * q ^ 2) :=
      mul_le_mul_of_nonneg_right hDq (by linarith)
    have h2 : 4 * q * (25 * D ^ 2 - 32 * q ^ 2) ≤ 4 * q * (780 * p * q) :=
      mul_le_mul_of_nonneg_left (by nlinarith [hkey2]) (by linarith)
    nlinarith [h1, h2, hA, hB]

/-- **Curvature of a branching left child.**  `L` is the left child of the branch `P`, and `L` itself
branches (so `11 ≤ L.w`, non-terminal post-strip). -/
theorem left_child_curvature_of_branch (n : ℕ) (P L R : Node) (w : ℕ)
    (hP : step n 10 P = .branch w L R) (hI : OffInv n P) (hp : 0 < P.F.p)
    (hn6 : 1000000 ≤ n) (w' : ℕ) (L' R' : Node) (hL : step n 10 L = .branch w' L' R') :
    (L.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (L.F.D : ℝ)) := by
  have hn : 0 < n := by omega
  obtain ⟨v4, -, -, hLe⟩ := step_branch_L n 10 P L R w hP
  have hLp : L.F.p = P.F.p := by
    rw [hLe]
    simp only [Node.child1, Farey.leftChild_p]
    rw [postStrip_F]
  have hLq : L.F.q = P.F.D := by
    rw [hLe]
    simp only [Node.child1, Farey.leftChild_q]
    rw [postStrip_F]
  have hLp0 : 0 < L.F.p := by rw [hLp]; exact hp
  have hdim := step_branch_dims n 10 L L' R' w' hL
  have hwle := postStrip_w_le n L
  have hL11 : 10 + 1 ≤ L.w := by omega
  have hw1 : 1 ≤ L.w := by omega
  have hqn : 1000000 ≤ P.F.p * n := by
    have h1 : 1 * n ≤ P.F.p * n := Nat.mul_le_mul (Nat.succ_le_of_lt hp) le_rfl
    omega
  have key := left_child_K_small n 10 hn P L R w hP hp hI 10 hL11 le_rfl hqn
  have hgw : gwOf n (postStrip n L) ≤ 0 := by
    rw [gwOf_postStrip n L hw1]
    exact (step_branch_gw_left n 10 P L R w hP hp).2
  have hcore : stepCore n 10 (postStrip n L) = .branch w' L' R' := by
    rw [← step_eq_core n 10 L hdim.1 hdim.2]
    exact hL
  have hq0N : 0 < L.F.q := by
    rw [hLq]
    exact lt_of_lt_of_le hp P.F.p_lt_D.le
  have hA0 := left_block_node n 10 (postStrip n L) L' R' w'
    (by rw [postStrip_F]; exact hLp0) (by rw [postStrip_F]; exact hq0N) hn hgw hcore
  rw [postStrip_F] at hA0
  have hpR : (1 : ℝ) ≤ (L.F.p : ℝ) := by exact_mod_cast hLp0
  have hpqN : L.F.p + 1 ≤ L.F.q := by
    rw [hLp, hLq]
    exact P.F.p_lt_D
  have hpqR : (L.F.p : ℝ) + 1 ≤ (L.F.q : ℝ) := by exact_mod_cast hpqN
  have hKR : (L.F.K : ℝ) ^ 2 = 4 * (L.F.p : ℝ) * (L.F.q : ℝ) + 1 := by
    exact_mod_cast L.F.K_sq
  have hDR : (L.F.D : ℝ) = (L.F.p : ℝ) + (L.F.q : ℝ) + (L.F.K : ℝ) := by
    exact_mod_cast L.F.D_eq
  have hB : 1560 * (L.F.p : ℝ) * (L.F.q : ℝ) ^ 2 ≤ (n : ℝ) := by
    have hp0 : (0 : ℝ) < (L.F.p : ℝ) := by linarith
    have hq0 : (0 : ℝ) < (L.F.q : ℝ) := by linarith
    have hPp : (L.F.p : ℝ) = (P.F.p : ℝ) := by exact_mod_cast hLp
    push_cast at key
    have h4 : (L.F.K : ℝ) ^ 4 = (4 * (L.F.p : ℝ) * (L.F.q : ℝ) + 1) ^ 2 := by
      rw [show (L.F.K : ℝ) ^ 4 = ((L.F.K : ℝ) ^ 2) ^ 2 by ring, hKR]
    have h5 : 16 * (L.F.p : ℝ) ^ 2 * (L.F.q : ℝ) ^ 2 ≤ (L.F.K : ℝ) ^ 4 := by
      rw [h4]
      nlinarith [mul_pos hp0 hq0]
    rw [← hPp] at key
    by_contra hc
    push_neg at hc
    have h6 := mul_lt_mul_of_pos_left hc hp0
    nlinarith [h5, key, h6]
  have hA : 16 * (L.F.q : ℝ) ^ 2 * (L.F.D : ℝ) ≤ (n : ℝ) := hA0.le
  have h25 := leftCurv_arith (L.F.p : ℝ) (L.F.q : ℝ) (L.F.K : ℝ) (L.F.D : ℝ) (n : ℝ)
    hpR hpqR (Nat.cast_nonneg _) hKR hDR hA hB
  have hDpos : (0 : ℝ) < (L.F.D : ℝ) := by
    have h1 := Nat.cast_nonneg (α := ℝ) L.F.K
    have h2 := Nat.cast_nonneg (α := ℝ) L.F.q
    rw [hDR]
    linarith
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  exact hk_of_cube (L.F.D : ℝ) (n : ℝ) (2 / 5) hDpos hnpos (by norm_num) (by nlinarith [h25])

/-- Pure arithmetic: if `q ≤ p` (so `D ≤ 5 p`) and `1560 p D² ≤ n`, then `25 D³ ≤ 4 n`. -/
theorem leftHeadCurv_arith (p q K D n : ℝ) (hp1 : 1 ≤ p) (hq0 : 0 ≤ q) (hqp : q ≤ p)
    (hK0 : 0 ≤ K) (hK : K ^ 2 = 4 * p * q + 1) (hD : D = p + q + K)
    (hB : 1560 * p * D ^ 2 ≤ n) : 25 * D ^ 3 ≤ 4 * n := by
  have hp0 : 0 < p := by linarith
  have hK3 : K ≤ 3 * p := by
    by_contra hc
    push_neg at hc
    have h1 := mul_self_lt_mul_self (by linarith : (0 : ℝ) ≤ 3 * p) hc
    nlinarith [mul_le_mul_of_nonneg_left hqp hp0.le,
      mul_nonneg (sub_nonneg.2 hp1) (sub_nonneg.2 hp1)]
  have hD5 : D ≤ 5 * p := by rw [hD]; linarith
  have h1 : D * D ^ 2 ≤ 5 * p * D ^ 2 := mul_le_mul_of_nonneg_right hD5 (sq_nonneg D)
  nlinarith [h1, hB, mul_nonneg hp0.le (sq_nonneg D)]

/-- **Left child survival, in terms of the parent.**  If `L` is the left child of the branch `P` and
`L.w ≥ 11`, then `1560 · p_P · D_P² ≤ n` (`left_child_K_small` with `C = 10`, `K_L² = 4 p_P D_P + 1`). -/
theorem left_child_B (n : ℕ) (P L R : Node) (w : ℕ)
    (hP : step n 10 P = .branch w L R) (hI : OffInv n P) (hp : 0 < P.F.p)
    (hn6 : 1000000 ≤ n) (hL11 : 10 + 1 ≤ L.w) :
    1560 * (P.F.p : ℝ) * (P.F.D : ℝ) ^ 2 ≤ (n : ℝ) := by
  have hn : 0 < n := by omega
  have hLF := (step_branch_F n 10 P L R w hP).1
  have hLp : L.F.p = P.F.p := by simp [hLF, Farey.leftChild_p]
  have hLq : L.F.q = P.F.D := by simp [hLF, Farey.leftChild_q]
  have hqn : 1000000 ≤ P.F.p * n := by
    have h1 : 1 * n ≤ P.F.p * n := Nat.mul_le_mul (Nat.succ_le_of_lt hp) le_rfl
    omega
  have key := left_child_K_small n 10 hn P L R w hP hp hI 10 hL11 le_rfl hqn
  have hp0 : (0 : ℝ) < (P.F.p : ℝ) := by exact_mod_cast hp
  have hD0 : (0 : ℝ) < (P.F.D : ℝ) := by
    have : 0 < P.F.D := lt_of_lt_of_le hp P.F.p_lt_D.le
    exact_mod_cast this
  have hLpR : (L.F.p : ℝ) = (P.F.p : ℝ) := by exact_mod_cast hLp
  have hLqR : (L.F.q : ℝ) = (P.F.D : ℝ) := by exact_mod_cast hLq
  have hKR : (L.F.K : ℝ) ^ 2 = 4 * (L.F.p : ℝ) * (L.F.q : ℝ) + 1 := by
    exact_mod_cast L.F.K_sq
  rw [hLpR, hLqR] at hKR
  push_cast at key
  have h4 : (L.F.K : ℝ) ^ 4 = (4 * (P.F.p : ℝ) * (P.F.D : ℝ) + 1) ^ 2 := by
    rw [show (L.F.K : ℝ) ^ 4 = ((L.F.K : ℝ) ^ 2) ^ 2 by ring, hKR]
  have h5 : 16 * (P.F.p : ℝ) ^ 2 * (P.F.D : ℝ) ^ 2 ≤ (L.F.K : ℝ) ^ 4 := by
    rw [h4]
    nlinarith [mul_pos hp0 hD0]
  by_contra hc
  push_neg at hc
  have h6 := mul_lt_mul_of_pos_left hc hp0
  nlinarith [h5, key, h6]

/-- **Curvature of a branching parent with `q ≤ p`, whose left child is wide.** -/
theorem left_head_curvature_of_qle (n : ℕ) (P L R : Node) (w : ℕ)
    (hP : step n 10 P = .branch w L R) (hI : OffInv n P) (hp : 0 < P.F.p)
    (hqp : P.F.q ≤ P.F.p) (hn6 : 1000000 ≤ n) (hL11 : 10 + 1 ≤ L.w) :
    (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) := by
  have hn : 0 < n := by omega
  have hB := left_child_B n P L R w hP hI hp hn6 hL11
  have hpR : (1 : ℝ) ≤ (P.F.p : ℝ) := by exact_mod_cast hp
  have hqpR : (P.F.q : ℝ) ≤ (P.F.p : ℝ) := by exact_mod_cast hqp
  have hKR : (P.F.K : ℝ) ^ 2 = 4 * (P.F.p : ℝ) * (P.F.q : ℝ) + 1 := by
    exact_mod_cast P.F.K_sq
  have hDR : (P.F.D : ℝ) = (P.F.p : ℝ) + (P.F.q : ℝ) + (P.F.K : ℝ) := by
    exact_mod_cast P.F.D_eq
  have h25 := leftHeadCurv_arith (P.F.p : ℝ) (P.F.q : ℝ) (P.F.K : ℝ) (P.F.D : ℝ) (n : ℝ)
    hpR (Nat.cast_nonneg _) hqpR (Nat.cast_nonneg _) hKR hDR hB
  have hDpos : (0 : ℝ) < (P.F.D : ℝ) := by
    have h1 := Nat.cast_nonneg (α := ℝ) P.F.K
    have h2 := Nat.cast_nonneg (α := ℝ) P.F.q
    rw [hDR]
    linarith
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  exact hk_of_cube (P.F.D : ℝ) (n : ℝ) (2 / 5) hDpos hnpos (by norm_num) (by nlinarith [h25])

/-- A right child `P` of `PP` has `q ≤ p` (`p = D_PP`, `q = q_PP`). -/
theorem rightChild_q_le_p (n C : ℕ) (PP L P : Node) (w : ℕ)
    (h : step n C PP = .branch w L P) : P.F.q ≤ P.F.p := by
  have hF := (step_branch_F n C PP L P w h).2
  have hD := PP.F.D_eq
  have e1 : P.F.q = PP.F.q := by simp [hF]
  have e2 : P.F.p = PP.F.D := by simp [hF, Farey.rightChild_p]
  omega

/-- **Curvature of a branching right child `P` whose left child `L` is wide** (`11 ≤ L.w`).
This is the right-child case of WP1 (a) for a *left* child head of `P` (start of a right chain).
(The case where the head is the right child of a right child is the one still open.) -/
theorem left_head_curvature_of_right_parent (n : ℕ) (PP L0 P L R : Node) (w0 w : ℕ)
    (hPP : step n 10 PP = .branch w0 L0 P) (hP : step n 10 P = .branch w L R)
    (hI : OffInv n P) (hp : 0 < P.F.p) (hn6 : 1000000 ≤ n) (hL11 : 10 + 1 ≤ L.w) :
    (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) :=
  left_head_curvature_of_qle n P L R w hP hI hp (rightChild_q_le_p n 10 PP L0 P w0 hPP) hn6 hL11


/-- The right-child K-survival estimate, expressed in the parent's coordinates. -/
theorem right_child_B (n : ℕ) (P L R : Node) (w : ℕ)
    (hP : step n 10 P = .branch w L R)
    (hI : OffInv n P) (hp : 0 < P.F.p) (hq : 0 < P.F.q)
    (hn6 : 1000000 ≤ n) (hBox : BoxAt n (postStrip n P))
    (hR11 : 11 ≤ R.h) :
    1560 * (P.F.q : ℝ) * (P.F.D : ℝ) ^ 2 ≤ (n : ℝ) := by
  have hn : 0 < n := by omega
  have hqn : 1000000 ≤ P.F.q * n := by
    have hq1 : 1 ≤ P.F.q := Nat.succ_le_of_lt hq
    have hqmul : 1 * n ≤ P.F.q * n := Nat.mul_le_mul hq1 le_rfl
    omega
  have key := right_child_K_small n 10 hn P L R w hP hp hI hBox 10 (by omega) le_rfl hqn
  have hF := (step_branch_F n 10 P L R w hP).2
  have hKnat : R.F.K ^ 2 = 4 * P.F.D * P.F.q + 1 := by
    have hK : R.F.K = P.F.K + 2 * P.F.q := by
      rw [hF]
      simp [Farey.rightChild_K]
    rw [hK]
    nlinarith [P.F.K_sq, P.F.D_eq]
  have hKR : (R.F.K : ℝ) ^ 2 =
      4 * (P.F.D : ℝ) * (P.F.q : ℝ) + 1 := by exact_mod_cast hKnat
  have hD0 : (0 : ℝ) ≤ (P.F.D : ℝ) := Nat.cast_nonneg _
  have hq0 : (0 : ℝ) ≤ (P.F.q : ℝ) := Nat.cast_nonneg _
  have h4 : (R.F.K : ℝ) ^ 4 =
      (4 * (P.F.D : ℝ) * (P.F.q : ℝ) + 1) ^ 2 := by
    rw [show (R.F.K : ℝ) ^ 4 = ((R.F.K : ℝ) ^ 2) ^ 2 by ring, hKR]
  have h5 : 16 * (P.F.D : ℝ) ^ 2 * (P.F.q : ℝ) ^ 2 ≤ (R.F.K : ℝ) ^ 4 := by
    rw [h4]
    nlinarith [mul_nonneg hD0 hq0]
  have hKey : 390 * (R.F.K : ℝ) ^ 4 ≤ 4 * (P.F.q : ℝ) * (n : ℝ) := by
    norm_num at key
    exact key
  have h6 := mul_le_mul_of_nonneg_left h5 (by norm_num : (0 : ℝ) ≤ 390)
  have hmul :
      (P.F.q : ℝ) * (1560 * (P.F.q : ℝ) * (P.F.D : ℝ) ^ 2) ≤ (P.F.q : ℝ) * (n : ℝ) := by
    nlinarith [h6, hKey]
  have hqR : (0 : ℝ) < (P.F.q : ℝ) := by exact_mod_cast hq
  exact le_of_mul_le_mul_left hmul hqR


/--
Curvature for the outstanding right-of-right head case.  Here P is the
right child of PP, and its right child R is itself wide enough to begin
a nontrivial left spine.  The block estimate at P and the K-survival
estimate at R together give the weaker 5/12 curvature needed by the
weighted child-entry bounds.
-/
theorem right_head_curvature_of_right_parent
    (n : ℕ) (PP L0 P L R : Node) (w0 w : ℕ)
    (hPP : step n 10 PP = .branch w0 L0 P)
    (hP : step n 10 P = .branch w L R)
    (hPPinv : OffInv n PP) (hpp : 0 < PP.F.p) (hqpp : 0 < PP.F.q)
    (hBoxP : BoxAt n (postStrip n P))
    (hR11 : 11 ≤ R.h)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ)) :
    (P.F.D : ℝ) ≤ (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) := by
  have hn6 : 1000000 ≤ n := by
    have h : (1000000 : ℝ) ≤ (n : ℝ) := by nlinarith [hBig]
    exact_mod_cast h
  have hn : 0 < n := by omega
  have hI : OffInv n P :=
    (step_branch_inv n 10 PP L0 P w0 hPP hPPinv hpp).2
  have hFP := (step_branch_F n 10 PP L0 P w0 hPP).2
  have hp : 0 < P.F.p := by
    rw [hFP, Farey.rightChild_p]
    exact lt_of_lt_of_le hpp PP.F.p_lt_D.le
  have hq : 0 < P.F.q := by
    rw [hFP, Farey.rightChild_q]
    exact hqpp
  have hB := right_child_B n P L R w hP hI hp hq hn6 hBoxP hR11
  obtain ⟨v5, -, hu, hPchild⟩ := step_branch_R n 10 PP L0 P w0 hPP
  have hpPPPost : 0 < (postStrip n PP).F.p := by
    rw [postStrip_F]
    exact hpp
  have hg0 := g_right_child_lt_eps1 n (postStrip n PP) hpPPPost
    (u4of n (postStrip n PP)) v5 hu
  rw [← hPchild] at hg0
  have hdimP := step_branch_dims n 10 P L R w hP
  have hpostP := postStrip_h_le n P
  have hhP : 1 ≤ P.h := by omega
  have hg : gOf n (postStrip n P) < eps1 n (postStrip n P) - 1 := by
    rw [gOf_postStrip n P hhP, eps1_post_exact]
    have hite : (0 : ℝ) ≤ (if FireCol n P then 1 else 0) := by split_ifs <;> norm_num
    linarith [hg0, hite]
  have hcore : stepCore n 10 (postStrip n P) = .branch w L R := by
    rw [← step_eq_core n 10 P hdimP.1 hdimP.2]
    exact hP
  have hq0 : (0 : ℝ) < (P.F.q : ℝ) := by exact_mod_cast hq
  have hDpos : (0 : ℝ) < (P.F.D : ℝ) := by
    have : 0 < P.F.D := lt_of_lt_of_le hp P.F.p_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hcube : (P.F.D : ℝ) ^ 3 ≤ (5 / 12 : ℝ) ^ 2 * (n : ℝ) := by
    by_cases hc : 270 * P.F.q ≤ P.F.D
    · have hblock := right_block_kappa_band n 10 (postStrip n P) L R w (postStrip_inv n P hI)
        (by rw [postStrip_F]; exact hp) (by rw [postStrip_F]; exact hq) hn hg
        (by rw [postStrip_F]; exact hc) hcore
      rw [postStrip_F] at hblock
      nlinarith [hblock]
    · push_neg at hc
      have hcR : (P.F.D : ℝ) < 270 * (P.F.q : ℝ) := by exact_mod_cast hc
      have h1 : (P.F.D : ℝ) * (P.F.D : ℝ) ^ 2 ≤ 270 * (P.F.q : ℝ) * (P.F.D : ℝ) ^ 2 :=
        mul_le_mul_of_nonneg_right hcR.le (sq_nonneg _)
      nlinarith [h1, hB, mul_pos hq0 (pow_pos hDpos 2)]
  exact hk_of_cube (P.F.D : ℝ) (n : ℝ) (5 / 12) hDpos hnpos (by norm_num) hcube


/--
Curvature of a right-child parent when either child supplies the relevant
wide direction.  A wide left child gives the stronger 2/5 bound; a right
child with height at least 11 gives the 5/12 bound from the block estimate.
-/
theorem right_parent_curvature_of_wide_child
    (n : ℕ) (PP L0 P L R : Node) (w0 w : ℕ)
    (hPP : step n 10 PP = .branch w0 L0 P)
    (hP : step n 10 P = .branch w L R)
    (hPPinv : OffInv n PP) (hpp : 0 < PP.F.p) (hqpp : 0 < PP.F.q)
    (hBoxP : BoxAt n (postStrip n P))
    (hWide : 11 ≤ L.w ∨ 11 ≤ R.h)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ)) :
    (P.F.D : ℝ) ≤ (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) := by
  rcases hWide with hL | hR
  · have hn6 : 1000000 ≤ n := by
      have h : (1000000 : ℝ) ≤ (n : ℝ) := by nlinarith [hBig]
      exact_mod_cast h
    have hI : OffInv n P :=
      (step_branch_inv n 10 PP L0 P w0 hPP hPPinv hpp).2
    have hFP := (step_branch_F n 10 PP L0 P w0 hPP).2
    have hp : 0 < P.F.p := by
      rw [hFP, Farey.rightChild_p]
      exact lt_of_lt_of_le hpp PP.F.p_lt_D.le
    have hCurv := left_head_curvature_of_right_parent
      n PP L0 P L R w0 w hPP hP hI hp hn6 hL
    exact curv_two_fifths_le_five_twelfths _ _
      (Real.sqrt_nonneg _) hCurv
  · exact right_head_curvature_of_right_parent
      n PP L0 P L R w0 w hPP hP hPPinv hpp hqpp hBoxP hR hBig

/-- **Curvature of a wide root**: `D = 4 s + 2 ≤ (2/5) t`. -/
theorem rootDataWide_curvature (n : ℕ) (N0 : Node) (h : RootDataWide n N0) :
    (N0.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (N0.F.D : ℝ)) := by
  obtain ⟨s, w0, h', c1, c2, Y5, X2, Y2, t, hs, ht, hn, hst, -, -, -, -, -, -, -, -, -, -, -, hN⟩ := h
  subst hN
  have hDn : (mkRoot s w0 h' c1 c2).F.D = 4 * s + 2 := by
    simp only [mkRoot, rootS, Farey.D]
    ring
  have hDR : ((mkRoot s w0 h' c1 c2).F.D : ℝ) = 4 * (s : ℝ) + 2 := by
    rw [hDn]
    push_cast
    ring
  have ht0 : 0 < t := by linarith
  have hs1 : (1 : ℝ) ≤ s := by exact_mod_cast hs
  have hDt : 4 * (s : ℝ) + 2 ≤ 2 / 5 * t := by linarith
  have hDpos : (0 : ℝ) < 4 * (s : ℝ) + 2 := by linarith
  have hnR : (0 : ℝ) < (n : ℝ) := by
    rw [hn]
    positivity
  rw [hDR]
  refine hk_of_cube _ _ _ hDpos hnR (by norm_num) ?_
  rw [hn]
  have h3 : (4 * (s : ℝ) + 2) ^ 3 ≤ (2 / 5 * t) ^ 3 := pow_le_pow_left₀ hDpos.le hDt 3
  nlinarith [h3, pow_pos ht0 3]

end Sladkey
end DirichletDivisor
