import DirichletDivisor.Sladkey.SpineArith

set_option linter.style.whitespace false

/-!
# Sladkey: Prop. 5 with the size hypotheses derived from entry data

`SpineArith` turns the three per-node size conditions `m ≤ t/10000`, `m·ℓ ≥ 50`, `ℓ³ ≤ (4/25) n`
into `hK` and `hA`.  Here those three conditions are themselves derived from

* the entry node `N 0` (`m ≤ t/10000`, `50 ≤ m·ℓ`), since `m` is constant and `ℓ` increases along
  the spine, and
* the curvature bound `D_j ≤ (2/5)·√(n/D_j)` at every node, which gives `ℓ_j³ ≤ D_j³ ≤ (4/25) n`.

The outputs `left_eps1_post_le'` and `right_eps2_post_le'` no longer take `hK`, `hA`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_q_ge (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m) :
    ∀ j, j ≤ m → (N 0).F.q ≤ (N j).F.q := by
  intro j
  induction j with
  | zero => intro _; exact le_rfl
  | succ j ih =>
    intro hj
    have ih' := ih (by omega)
    obtain ⟨u, v, hv, hN⟩ := S.step j (by omega)
    have hF : (N (j + 1)).F = (N j).F.leftChild := by
      rw [hN]; simp only [Node.child1, postStrip_F]
    rw [hF, Farey.leftChild_q]
    exact ih'.trans (N j).F.q_lt_D.le

theorem right_p_ge (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m) :
    ∀ j, j ≤ m → (N 0).F.p ≤ (N j).F.p := by
  intro j
  induction j with
  | zero => intro _; exact le_rfl
  | succ j ih =>
    intro hj
    have ih' := ih (by omega)
    obtain ⟨u, v, hu, hN⟩ := S.step j (by omega)
    have hF : (N (j + 1)).F = (N j).F.rightChild := by
      rw [hN]; simp only [Node.child2, postStrip_F]
    rw [hF, Farey.rightChild_p]
    exact ih'.trans (N j).F.p_lt_D.le

/-- `hK`, `hA` on a left spine from entry data and the curvature bound. -/
theorem left_hKA_entry (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ))
    (hk : ∀ j, j ≤ m →
      ((N j).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ))) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ))) := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  refine left_hKA n N S t ht ht3 ?_ ?_ ?_
  · intro j hj
    rw [(left_K_ge n N S j hj).1]; exact hpt0
  · intro j hj
    rw [(left_K_ge n N S j hj).1]
    have hq : ((N 0).F.q : ℝ) ≤ ((N j).F.q : ℝ) := by
      exact_mod_cast left_q_ge n N S j hj
    have hp0 : (0 : ℝ) ≤ ((N 0).F.p : ℝ) := Nat.cast_nonneg _
    nlinarith [mul_le_mul_of_nonneg_left hq hp0]
  · intro j hj
    have hp : 0 < (N j).F.p := S.hp j hj
    have hD : (0 : ℝ) < ((N j).F.D : ℝ) := by
      have := (N j).F.p_lt_D
      exact_mod_cast (by omega : 0 < (N j).F.D)
    have hc := cube_of_hk _ _ _ hD hnR (hk j hj)
    have hqD : ((N j).F.q : ℝ) ≤ ((N j).F.D : ℝ) := by
      exact_mod_cast (N j).F.q_lt_D.le
    have h3 : ((N j).F.q : ℝ) ^ 3 ≤ ((N j).F.D : ℝ) ^ 3 :=
      pow_le_pow_left₀ (Nat.cast_nonneg _) hqD 3
    have e : (2 / 5 : ℝ) ^ 2 = 4 / 25 := by norm_num
    rw [e] at hc
    linarith

/-- `hK`, `hA` on a right spine from entry data and the curvature bound. -/
theorem right_hKA_entry (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ))
    (hk : ∀ j, j ≤ m →
      ((N j).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ))) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ))) := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  refine right_hKA n N S t ht ht3 ?_ ?_ ?_
  · intro j hj
    rw [(right_K_ge n N S j hj).1]; exact hqt0
  · intro j hj
    rw [(right_K_ge n N S j hj).1]
    have hp : ((N 0).F.p : ℝ) ≤ ((N j).F.p : ℝ) := by
      exact_mod_cast right_p_ge n N S j hj
    have hq0 : (0 : ℝ) ≤ ((N 0).F.q : ℝ) := Nat.cast_nonneg _
    nlinarith [mul_le_mul_of_nonneg_left hp hq0]
  · intro j hj
    have hq : 0 < (N j).F.q := S.hq j hj
    have hD : (0 : ℝ) < ((N j).F.D : ℝ) := by
      have := (N j).F.q_lt_D
      exact_mod_cast (by omega : 0 < (N j).F.D)
    have hc := cube_of_hk _ _ _ hD hnR (hk j hj)
    have hpD : ((N j).F.p : ℝ) ≤ ((N j).F.D : ℝ) := by
      exact_mod_cast (N j).F.p_lt_D.le
    have h3 : ((N j).F.p : ℝ) ^ 3 ≤ ((N j).F.D : ℝ) ^ 3 :=
      pow_le_pow_left₀ (Nat.cast_nonneg _) hpD 3
    have e : (2 / 5 : ℝ) ^ 2 = 4 / 25 := by norm_num
    rw [e] at hc
    linarith

/-- **Prop. 5, left**: post-strip `ε₁ ≤ ε₁(N₀) + 1`, with `hK`, `hA` discharged. -/
theorem left_eps1_post_le' (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ))
    (hk : ∀ j, j ≤ m →
      ((N j).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ)))
    (j : ℕ) (hj : j < m) :
    eps1 n (postStrip n (N j)) ≤ eps1 n (N 0) + 1 := by
  obtain ⟨hK, hA⟩ := left_hKA_entry n hn N S t ht ht3 hpt0 hmo0 hk
  exact left_eps1_post_le n hn N S e0 g0 hup hK hA j hj

/-- **Prop. 5, right**: post-strip `ε₂ ≤ ε₂(N₀) + 1`, with `hK`, `hA` discharged. -/
theorem right_eps2_post_le' (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) → UpperOKRow n (N j))
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ))
    (hk : ∀ j, j ≤ m →
      ((N j).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ)))
    (j : ℕ) (hj : j < m) :
    eps2 n (postStrip n (N j)) ≤ eps2 n (N 0) + 1 := by
  obtain ⟨hK, hA⟩ := right_hKA_entry n hn N S t ht ht3 hqt0 hmo0 hk
  exact right_eps2_post_le n hn N S e0 g0 hup hK hA j hj


/--
The weighted left-spine estimates: same K bound as the source Prop. 5
argument, but the stronger 4/5 depth margin required by the weighted
post-strip boundary certificate.
-/
theorem left_hKA_entry_survival (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ))
    (hk : ∀ j, j ≤ m →
      ((N j).F.D : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ))) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 *
        Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  refine left_hKA_survival n N S t ht ht3 ?_ ?_ ?_
  · intro j hj
    rw [(left_K_ge n N S j hj).1]
    exact hpt0
  · intro j hj
    rw [(left_K_ge n N S j hj).1]
    have hq : ((N 0).F.q : ℝ) ≤ ((N j).F.q : ℝ) := by
      exact_mod_cast left_q_ge n N S j hj
    have hp0 : (0 : ℝ) ≤ ((N 0).F.p : ℝ) := Nat.cast_nonneg _
    nlinarith [mul_le_mul_of_nonneg_left hq hp0]
  · intro j hj
    have hp : 0 < (N j).F.p := S.hp j hj
    have hD : (0 : ℝ) < ((N j).F.D : ℝ) := by
      have := (N j).F.p_lt_D
      exact_mod_cast (by omega : 0 < (N j).F.D)
    have hc := cube_of_hk _ _ _ hD hnR (hk j hj)
    have hqD : ((N j).F.q : ℝ) ≤ ((N j).F.D : ℝ) := by
      exact_mod_cast (N j).F.q_lt_D.le
    have h3 : ((N j).F.q : ℝ) ^ 3 ≤ ((N j).F.D : ℝ) ^ 3 :=
      pow_le_pow_left₀ (Nat.cast_nonneg _) hqD 3
    have e : (2 / 5 : ℝ) ^ 2 = 4 / 25 := by norm_num
    rw [e] at hc
    linarith

/-- The mirrored weighted right-spine estimates. -/
theorem right_hKA_entry_survival (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ))
    (hk : ∀ j, j ≤ m →
      ((N j).F.D : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ))) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 *
        Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  refine right_hKA_survival n N S t ht ht3 ?_ ?_ ?_
  · intro j hj
    rw [(right_K_ge n N S j hj).1]
    exact hqt0
  · intro j hj
    rw [(right_K_ge n N S j hj).1]
    have hp : ((N 0).F.p : ℝ) ≤ ((N j).F.p : ℝ) := by
      exact_mod_cast right_p_ge n N S j hj
    have hq0 : (0 : ℝ) ≤ ((N 0).F.q : ℝ) := Nat.cast_nonneg _
    nlinarith [mul_le_mul_of_nonneg_left hp hq0]
  · intro j hj
    have hq : 0 < (N j).F.q := S.hq j hj
    have hD : (0 : ℝ) < ((N j).F.D : ℝ) := by
      have := (N j).F.q_lt_D
      exact_mod_cast (by omega : 0 < (N j).F.D)
    have hc := cube_of_hk _ _ _ hD hnR (hk j hj)
    have hpD : ((N j).F.p : ℝ) ≤ ((N j).F.D : ℝ) := by
      exact_mod_cast (N j).F.p_lt_D.le
    have h3 : ((N j).F.p : ℝ) ^ 3 ≤ ((N j).F.D : ℝ) ^ 3 :=
      pow_le_pow_left₀ (Nat.cast_nonneg _) hpD 3
    have e : (2 / 5 : ℝ) ^ 2 = 4 / 25 := by norm_num
    rw [e] at hc
    linarith


/-- Weighted left-spine hK,hA estimates from a wide-window entry node. -/
theorem left_hKA_entry_survival_wide (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hpt0 : ((N 0).F.p : ℝ) ≤ t / 4000)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ))
    (hk : ∀ j, j ≤ m →
      ((N j).F.D : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ))) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 23 / 100 *
        Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  refine left_hKA_survival_wide n N S t ht ht3 ?_ ?_ ?_
  · intro j hj
    rw [(left_K_ge n N S j hj).1]
    have hscale : t / 4000 ≤ t / 3500 := by nlinarith [ht]
    exact hpt0.trans hscale
  · intro j hj
    rw [(left_K_ge n N S j hj).1]
    have hq : ((N 0).F.q : ℝ) ≤ ((N j).F.q : ℝ) := by
      exact_mod_cast left_q_ge n N S j hj
    have hp0 : (0 : ℝ) ≤ ((N 0).F.p : ℝ) := Nat.cast_nonneg _
    nlinarith [mul_le_mul_of_nonneg_left hq hp0]
  · intro j hj
    have hp : 0 < (N j).F.p := S.hp j hj
    have hD : (0 : ℝ) < ((N j).F.D : ℝ) := by
      have := (N j).F.p_lt_D
      exact_mod_cast (by omega : 0 < (N j).F.D)
    have hc := cube_of_hk _ _ _ hD hnR (hk j hj)
    have hqD : ((N j).F.q : ℝ) ≤ ((N j).F.D : ℝ) := by
      exact_mod_cast (N j).F.q_lt_D.le
    have h3 : ((N j).F.q : ℝ) ^ 3 ≤ ((N j).F.D : ℝ) ^ 3 :=
      pow_le_pow_left₀ (Nat.cast_nonneg _) hqD 3
    have e : (2 / 5 : ℝ) ^ 2 = 4 / 25 := by norm_num
    rw [e] at hc
    linarith

/-- Weighted right-spine hK,hA estimates from a wide-window entry node. -/
theorem right_hKA_entry_survival_wide (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hqt0 : ((N 0).F.q : ℝ) ≤ t / 4000)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ))
    (hk : ∀ j, j ≤ m →
      ((N j).F.D : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ))) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 23 / 100 *
        Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  refine right_hKA_survival_wide n N S t ht ht3 ?_ ?_ ?_
  · intro j hj
    rw [(right_K_ge n N S j hj).1]
    have hscale : t / 4000 ≤ t / 3500 := by nlinarith [ht]
    exact hqt0.trans hscale
  · intro j hj
    rw [(right_K_ge n N S j hj).1]
    have hp : ((N 0).F.p : ℝ) ≤ ((N j).F.p : ℝ) := by
      exact_mod_cast right_p_ge n N S j hj
    have hq0 : (0 : ℝ) ≤ ((N 0).F.q : ℝ) := Nat.cast_nonneg _
    nlinarith [mul_le_mul_of_nonneg_left hp hq0]
  · intro j hj
    have hq : 0 < (N j).F.q := S.hq j hj
    have hD : (0 : ℝ) < ((N j).F.D : ℝ) := by
      have := (N j).F.q_lt_D
      exact_mod_cast (by omega : 0 < (N j).F.D)
    have hc := cube_of_hk _ _ _ hD hnR (hk j hj)
    have hpD : ((N j).F.p : ℝ) ≤ ((N j).F.D : ℝ) := by
      exact_mod_cast (N j).F.p_lt_D.le
    have h3 : ((N j).F.p : ℝ) ^ 3 ≤ ((N j).F.D : ℝ) ^ 3 :=
      pow_le_pow_left₀ (Nat.cast_nonneg _) hpD 3
    have e : (2 / 5 : ℝ) ^ 2 = 4 / 25 := by norm_num
    rw [e] at hc
    linarith

end Sladkey
end DirichletDivisor
