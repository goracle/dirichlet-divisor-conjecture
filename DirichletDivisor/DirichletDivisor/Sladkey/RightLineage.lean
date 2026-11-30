import DirichletDivisor.Sladkey.Lemma9

set_option linter.style.whitespace false

/-!
# Sladkey: few survivors on a right lineage  (right_chain_strips Lemma 9, consequence)

A right lineage is `N 0, N 1, …, N m` with `step n C (N j) = .branch (w j) (L j) (N (j+1))`
(each `N (j+1)` the right child of `N j`).  Along it `q` is constant and `K_j = K₀ + 2 q j`.

* `right_child_K_small` : Lemma 9 at the right child `R` of a branch `P`, from `BoxAt` at `P`
  (post-strip) and the offset invariant;
* `right_chain_qK`      : `q_j = q₀` and `K_j = K₀ + 2 q₀ j`;
* `right_chain_count`   : every `N j` (`1 ≤ j ≤ m`) with `h_j ≥ 11` satisfies `1560 q₀³ j⁴ ≤ n`
  (the note's `j < 0.1613 X`, `X = (n/q³)^{1/4}`, in polynomial form).
-/

namespace DirichletDivisor
namespace Sladkey

theorem right_child_K_small (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (hs : step n C P = .branch w L R) (hp : 0 < P.F.p) (hI : OffInv n P)
    (hbox : BoxAt n (postStrip n P)) (Cc : ℕ) (hC : Cc + 1 ≤ R.h) (hC10 : Cc ≤ 10)
    (hqn : 1000000 ≤ P.F.q * n) :
    (39 / 10 : ℝ) * (Cc : ℝ) ^ 2 * (R.F.K : ℝ) ^ 4 ≤ 4 * (P.F.q : ℝ) * (n : ℝ) := by
  obtain ⟨v5, hv, hu, hR, -⟩ := step_branch_R_le n C P L R w hs
  have hlt := step_branch_u4_lt n C P L R w hs
  have hc1 : (postStrip n P).c1 ≤ (postStrip n P).u4Raw n := by omega
  have hHq := hqAt_of_box n (postStrip n P) hbox hc1 hlt
  have hp2 : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
  have hoff := (postStrip_inv n P hI).2
  have hRh : R.h = v5 := by rw [hR]; rfl
  have hRK : R.F.K = (postStrip n P).F.K + 2 * (postStrip n P).F.q := by
    rw [hR]; simp only [Node.child2, Farey.rightChild_K]
  have hqeq : (postStrip n P).F.q = P.F.q := by rw [postStrip_F]
  have hC' : Cc + 1 ≤ v5 := by rw [← hRh]; exact hC
  have hqn' : 1000000 ≤ (postStrip n P).F.q * n := by rw [hqeq]; exact hqn
  have key := right_K_small n hn (postStrip n P) hp2 hoff _ v5 hu hv hHq Cc hC' hC10 hqn'
  rw [hRK, ← hqeq]
  push_cast
  exact key

theorem right_chain_qK (n C : ℕ) (N L : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hs : ∀ j, j < m → step n C (N j) = .branch (w j) (L j) (N (j + 1))) :
    ∀ j, j ≤ m → (N j).F.q = (N 0).F.q ∧ (N 0).F.K + 2 * (N 0).F.q * j = (N j).F.K := by
  intro j
  induction j with
  | zero => intro _; exact ⟨rfl, by simp⟩
  | succ j ih =>
    intro hj
    obtain ⟨ihq, ihK⟩ := ih (by omega)
    have hF := (step_branch_F n C (N j) (L j) (N (j + 1)) (w j) (hs j (by omega))).2
    rw [hF]
    simp only [Farey.rightChild_q, Farey.rightChild_K]
    refine ⟨ihq, ?_⟩
    rw [← ihK, ihq]
    ring

theorem offInv_chain (n C : ℕ) (N L : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hs : ∀ j, j < m → step n C (N j) = .branch (w j) (L j) (N (j + 1)))
    (hp : ∀ j, j < m → 0 < (N j).F.p) (hI0 : OffInv n (N 0)) :
    ∀ j, j ≤ m → OffInv n (N j) := by
  intro j
  induction j with
  | zero => intro _; exact hI0
  | succ j ih =>
    intro hj
    exact (step_branch_inv n C (N j) (L j) (N (j + 1)) (w j) (hs j (by omega))
      (ih (by omega)) (hp j (by omega))).2

theorem right_chain_count (n C : ℕ) (hn : 0 < n) (N L : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hs : ∀ j, j < m → step n C (N j) = .branch (w j) (L j) (N (j + 1)))
    (hp : ∀ j, j < m → 0 < (N j).F.p) (hI0 : OffInv n (N 0))
    (hbox : ∀ j, j < m → BoxAt n (postStrip n (N j)))
    (hh : ∀ j, 1 ≤ j → j ≤ m → 11 ≤ (N j).h)
    (hqn : 1000000 ≤ (N 0).F.q * n) :
    ∀ j, 1 ≤ j → j ≤ m → 1560 * ((N 0).F.q : ℝ) ^ 3 * (j : ℝ) ^ 4 ≤ (n : ℝ) := by
  intro j hj1 hjm
  obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
  have hI := offInv_chain n C N L w m hs hp hI0
  obtain ⟨hq1, hK1⟩ := right_chain_qK n C N L w m hs (j' + 1) hjm
  obtain ⟨hq0, hK0⟩ := right_chain_qK n C N L w m hs j' (by omega)
  have hqn' : 1000000 ≤ (N j').F.q * n := by rw [hq0]; exact hqn
  have key := right_child_K_small n C hn (N j') (L j') (N (j' + 1)) (w j')
    (hs j' (by omega)) (hp j' (by omega)) (hI j' (by omega)) (hbox j' (by omega)) 10
    (by have := hh (j' + 1) hj1 hjm; omega) le_rfl hqn'
  rw [hq0] at key
  have hq0pos : (0 : ℝ) < ((N 0).F.q : ℝ) := by
    have : 0 < (N 0).F.q := by
      rcases Nat.eq_zero_or_pos (N 0).F.q with h0 | h0
      · rw [h0] at hqn; simp at hqn
      · exact h0
    exact_mod_cast this
  have hKge : 2 * ((N 0).F.q : ℝ) * ((j' : ℝ) + 1) ≤ ((N (j' + 1)).F.K : ℝ) := by
    have : 2 * (N 0).F.q * (j' + 1) ≤ (N (j' + 1)).F.K := by
      rw [← hK1]; omega
    exact_mod_cast this
  have hK0' : (0 : ℝ) ≤ 2 * ((N 0).F.q : ℝ) * ((j' : ℝ) + 1) := by positivity
  have h4 := pow_le_pow_left₀ hK0' hKge 4
  push_cast at key ⊢
  have h5 : (0 : ℝ) ≤ 39 / 10 * 10 ^ 2 := by norm_num
  have h6 := mul_le_mul_of_nonneg_left h4 h5
  have h7 : ((N 0).F.q : ℝ) * (1560 * ((N 0).F.q : ℝ) ^ 3 * ((j' : ℝ) + 1) ^ 4) ≤
      ((N 0).F.q : ℝ) * n := by nlinarith [h6, key]
  exact le_of_mul_le_mul_left h7 hq0pos

end Sladkey
end DirichletDivisor
