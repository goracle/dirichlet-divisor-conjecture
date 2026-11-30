import DirichletDivisor.Sladkey.RightLineage
import DirichletDivisor.Sladkey.SpineEntry

set_option linter.style.whitespace false

/-!
# Sladkey: few survivors on a left lineage  (left_chain_strips Lemma 1, consequence)

A left lineage is `N 0, N 1, …, N m` with `step n C (N j) = .branch (w j) (N (j+1)) (R j)`
(each `N (j+1)` the left child of `N j`).  Along it `p` is constant and `K_j = K₀ + 2 p j`.

Unlike the right-lineage version, no box hypothesis is needed: the width of the left child is
`u₄ = ⌊T⌋ − c₁`, `T = (K+2p)σ`, and the offset invariant `4pn < (c₁+1)²` is all `K_small_real` uses.

* `left_K_small`       : `3.9 · C² · (K+2p)⁴ ≤ 4 p n` when `u₄ ≥ C + 1`   (`K_small_real`, `q ↦ p`,
                         `c₂ ↦ c₁`, `v₅ ↦ u₄`);
* `left_child_K_small` : the same at the left child `L` of a branch `P`;
* `left_chain_qK`      : `p_j = p₀` and `K_j = K₀ + 2 p₀ j`;
* `left_chain_count`   : every `N j` (`1 ≤ j ≤ m`) with `w_j ≥ 11` satisfies `1560 p₀³ j⁴ ≤ n`
                         (the note's `j < 0.1613 X`, `X = (n/p³)^{1/4}`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_K_small (n : ℕ) (hn : 0 < n) (N2 : Node) (hp : 0 < N2.F.p)
    (hoff : 4 * N2.F.p * n < (N2.c1 + 1) ^ 2) (u4 : ℕ)
    (hu : u4 + N2.c1 = N2.u4Raw n)
    (C : ℕ) (hC : C + 1 ≤ u4) (hC10 : C ≤ 10) (hqn : 1000000 ≤ N2.F.p * n) :
    (39 / 10 : ℝ) * (C : ℝ) ^ 2 * ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) ^ 4 ≤
      4 * (N2.F.p : ℝ) * (n : ℝ) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  obtain ⟨-, hM2, hnσ⟩ := sigma_facts N2.F (n : ℝ) hp hnR.le
  obtain ⟨b1, -⟩ := u4Raw_bounds n N2 hD
  have hc : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu
  have hsS : (u4 : ℝ) + N2.c1 ≤
      ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := by
    rw [hc]; exact b1
  set σ : ℝ := Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) with hσdef
  have hσ : 0 < σ := Real.sqrt_pos.2 (div_pos hnR hDR)
  have hoffR : 4 * (N2.F.p : ℝ) * (n : ℝ) < ((N2.c1 : ℝ) + 1) ^ 2 := by exact_mod_cast hoff
  have hCR : (C : ℝ) + 1 ≤ (u4 : ℝ) := by exact_mod_cast hC
  by_cases hM : 10 ≤ N2.F.K + 2 * N2.F.p
  swap
  · have h9 : N2.F.K + 2 * N2.F.p ≤ 9 := by omega
    have h9R : (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) ≤ 9 := by exact_mod_cast h9
    have hM0 : (0 : ℝ) ≤ (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) := by positivity
    have h94 := pow_le_pow_left₀ hM0 h9R 4
    have hC10R : (C : ℝ) ≤ 10 := by exact_mod_cast hC10
    have hC0 : (0 : ℝ) ≤ C := Nat.cast_nonneg _
    have hC2 : (C : ℝ) ^ 2 ≤ 100 := by nlinarith
    have hqnR : (1000000 : ℝ) ≤ (N2.F.p : ℝ) * (n : ℝ) := by exact_mod_cast hqn
    have := mul_le_mul hC2 h94 (pow_nonneg hM0 4) (by norm_num)
    nlinarith
  have hMR : (10 : ℝ) ≤ (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) := by exact_mod_cast hM
  exact K_small_real (N2.F.p : ℝ) (N2.F.D : ℝ) (n : ℝ) σ _ (N2.c1 : ℝ) (u4 : ℝ) (C : ℝ)
    (Nat.cast_nonneg _) hDR hσ hnσ hM2 hMR (Nat.cast_nonneg _) hoffR hsS hCR (Nat.cast_nonneg _)

theorem left_child_K_small (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (hs : step n C P = .branch w L R) (hp : 0 < P.F.p) (hI : OffInv n P)
    (Cc : ℕ) (hC : Cc + 1 ≤ L.w) (hC10 : Cc ≤ 10) (hqn : 1000000 ≤ P.F.p * n) :
    (39 / 10 : ℝ) * (Cc : ℝ) ^ 2 * (L.F.K : ℝ) ^ 4 ≤ 4 * (P.F.p : ℝ) * (n : ℝ) := by
  obtain ⟨v4, hv, hu, hL, hle⟩ := step_branch_L_le n C P L R w hs
  have hoff := (postStrip_inv n P hI).1
  have hp2 : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
  have hLw : L.w = u4of n (postStrip n P) := by rw [hL]; rfl
  have hLK : L.F.K = (postStrip n P).F.K + 2 * (postStrip n P).F.p := by
    rw [hL]; simp only [Node.child1, Farey.leftChild_K]
  have hpe : (postStrip n P).F.p = P.F.p := by rw [postStrip_F]
  have hqn' : 1000000 ≤ (postStrip n P).F.p * n := by rw [hpe]; exact hqn
  have key := left_K_small n hn (postStrip n P) hp2 hoff _ hu Cc
    (by rw [← hLw]; exact hC) hC10 hqn'
  rw [hLK, ← hpe]
  push_cast
  exact key

theorem left_chain_qK (n C : ℕ) (N R : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hs : ∀ j, j < m → step n C (N j) = .branch (w j) (N (j + 1)) (R j)) :
    ∀ j, j ≤ m → (N j).F.p = (N 0).F.p ∧ (N 0).F.K + 2 * (N 0).F.p * j = (N j).F.K := by
  intro j
  induction j with
  | zero => intro _; exact ⟨rfl, by simp⟩
  | succ j ih =>
    intro hj
    obtain ⟨ihp, ihK⟩ := ih (by omega)
    have hF := (step_branch_F n C (N j) (N (j + 1)) (R j) (w j) (hs j (by omega))).1
    rw [hF]
    simp only [Farey.leftChild_p, Farey.leftChild_K]
    refine ⟨ihp, ?_⟩
    rw [← ihK, ihp]
    ring

theorem offInv_chain_left (n C : ℕ) (N R : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hs : ∀ j, j < m → step n C (N j) = .branch (w j) (N (j + 1)) (R j))
    (hp : ∀ j, j < m → 0 < (N j).F.p) (hI0 : OffInv n (N 0)) :
    ∀ j, j ≤ m → OffInv n (N j) := by
  intro j
  induction j with
  | zero => intro _; exact hI0
  | succ j ih =>
    intro hj
    exact (step_branch_inv n C (N j) (N (j + 1)) (R j) (w j) (hs j (by omega))
      (ih (by omega)) (hp j (by omega))).1

theorem left_chain_count (n C : ℕ) (hn : 0 < n) (N R : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hs : ∀ j, j < m → step n C (N j) = .branch (w j) (N (j + 1)) (R j))
    (hp : ∀ j, j < m → 0 < (N j).F.p) (hI0 : OffInv n (N 0))
    (hh : ∀ j, 1 ≤ j → j ≤ m → 11 ≤ (N j).w)
    (hqn : 1000000 ≤ (N 0).F.p * n) :
    ∀ j, 1 ≤ j → j ≤ m → 1560 * ((N 0).F.p : ℝ) ^ 3 * (j : ℝ) ^ 4 ≤ (n : ℝ) := by
  intro j hj1 hjm
  obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
  have hI := offInv_chain_left n C N R w m hs hp hI0
  obtain ⟨hq1, hK1⟩ := left_chain_qK n C N R w m hs (j' + 1) hjm
  obtain ⟨hq0, hK0⟩ := left_chain_qK n C N R w m hs j' (by omega)
  have hqn' : 1000000 ≤ (N j').F.p * n := by rw [hq0]; exact hqn
  have key := left_child_K_small n C hn (N j') (N (j' + 1)) (R j') (w j')
    (hs j' (by omega)) (hp j' (by omega)) (hI j' (by omega)) 10
    (by have := hh (j' + 1) hj1 hjm; omega) le_rfl hqn'
  rw [hq0] at key
  have hq0pos : (0 : ℝ) < ((N 0).F.p : ℝ) := by
    have : 0 < (N 0).F.p := by
      rcases Nat.eq_zero_or_pos (N 0).F.p with h0 | h0
      · rw [h0] at hqn; simp at hqn
      · exact h0
    exact_mod_cast this
  have hKge : 2 * ((N 0).F.p : ℝ) * ((j' : ℝ) + 1) ≤ ((N (j' + 1)).F.K : ℝ) := by
    have : 2 * (N 0).F.p * (j' + 1) ≤ (N (j' + 1)).F.K := by
      rw [← hK1]; omega
    exact_mod_cast this
  have hK0' : (0 : ℝ) ≤ 2 * ((N 0).F.p : ℝ) * ((j' : ℝ) + 1) := by positivity
  have h4 := pow_le_pow_left₀ hK0' hKge 4
  push_cast at key ⊢
  have h5 : (0 : ℝ) ≤ 39 / 10 * 10 ^ 2 := by norm_num
  have h6 := mul_le_mul_of_nonneg_left h4 h5
  have h7 : ((N 0).F.p : ℝ) * (1560 * ((N 0).F.p : ℝ) ^ 3 * ((j' : ℝ) + 1) ^ 4) ≤
      ((N 0).F.p : ℝ) * n := by nlinarith [h6, key]
  exact le_of_mul_le_mul_left h7 hq0pos

end Sladkey
end DirichletDivisor
