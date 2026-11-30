import DirichletDivisor.Sladkey.Prop6Left
import DirichletDivisor.Sladkey.EntryBounds

set_option linter.style.whitespace false

/-!
# Sladkey: the `ε` bounds feeding the size lemma  (`h1_removed` Lemma 3, Prop. 5)

* `step_branch_R_eps1_le_five` / `step_branch_L_eps2_le_five` : entry bound `≤ 5` (`k = 2/5`, `c = 2`);
* `left_eps1_post_le`  : on a left spine `ε₁(postStrip N_j) ≤ ε₁(N₀) + 1`;
* `right_eps2_post_le` : on a right spine `ε₂(postStrip N_j) ≤ ε₂(N₀) + 1`.

With the entry bound `≤ 5`, `B = 6` feeds `left_width_succ` / `right_height_succ`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- Right child of a branch: `ε₁ ≤ 5` (pre-strip). -/
theorem step_branch_R_eps1_le_five (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (hs : step n C P = .branch w L R) (hI : OffInv n P) (hp : 0 < P.F.p)
    (hk : (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ))) :
    eps1 n R ≤ 5 := by
  obtain ⟨v5, hv, hu, hR⟩ := step_branch_R n C P L R w hs
  have hp2 : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
  rw [hR]
  exact eps1_child2_le_five n _ (postStrip_inv n P hI) hp2 hn _ v5
    (step_branch_c1_lt n C P L R w hs) hu hv (by rw [postStrip_F]; exact hk)

/-- Left child of a branch: `ε₂ ≤ 5` (pre-strip). -/
theorem step_branch_L_eps2_le_five (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (hs : step n C P = .branch w L R) (hI : OffInv n P) (hp : 0 < P.F.p)
    (hk : (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ))) :
    eps2 n L ≤ 5 := by
  obtain ⟨v4, hv, hu, hL⟩ := step_branch_L n C P L R w hs
  have hp2 : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
  rw [hL]
  exact eps2_child1_le_five n _ (postStrip_inv n P hI) hp2 hn _ v4
    (step_branch_c1_lt n C P L R w hs) hu hv (by rw [postStrip_F]; exact hk)

/-- On a left spine, the post-strip `ε₁` exceeds the entry value by at most `1`. -/
theorem left_eps1_post_le (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ)))
    (j : ℕ) (hj : j < m) :
    eps1 n (postStrip n (N j)) ≤ eps1 n (N 0) + 1 := by
  obtain ⟨_, _, _, hN⟩ := S.step j hj
  have h1 := (left_spine_one_strip n hn N S e0 g0 hup hK hA (j + 1) (by omega)).1
  have h2 : eps1 n (N (j + 1)) = eps1 n (postStrip n (N j)) := by
    rw [hN, eps1_left]
  rw [← h2]
  rcases h1 with h | h <;> linarith

/-- On a right spine, the post-strip `ε₂` exceeds the entry value by at most `1`. -/
theorem right_eps2_post_le (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) → UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ)))
    (j : ℕ) (hj : j < m) :
    eps2 n (postStrip n (N j)) ≤ eps2 n (N 0) + 1 := by
  obtain ⟨_, _, _, hN⟩ := S.step j hj
  have h1 := (right_spine_one_strip n hn N S e0 g0 hup hK hA (j + 1) (by omega)).1
  have h2 : eps2 n (N (j + 1)) = eps2 n (postStrip n (N j)) := by
    rw [hN, eps2_right]
  rw [← h2]
  rcases h1 with h | h <;> linarith

end Sladkey
end DirichletDivisor
