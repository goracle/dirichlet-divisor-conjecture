import DirichletDivisor.Sladkey.SpineEps
import DirichletDivisor.Sladkey.Prop6Big

set_option linter.style.whitespace false

/-!
# Sladkey: `hK`, `hA` on a spine up to the crossing

`left_hKA_entry` takes the curvature `D_j ≤ (2/5)√(n/D_j)` at *every* node `j ≤ m`, including the
endpoint.  At the crossing the endpoint violates it.  Here the curvature is only needed at the
nodes `j < m` (the parents) and the entry node `N 0` (stated directly as `q_0³ ≤ (4/25) n`, resp. `p_0³ ≤ (4/25) n`): the required `q_j³ ≤ (4/25) n` (resp. `p_j³ ≤ (4/25) n`)
follows since `q_{j+1} = D_j` on a left spine (resp. `p_{j+1} = D_j` on a right spine), and
`q_0 < D_0` (resp. `p_0 < D_0`).  Curvature `25 D³ < 4 n` is exactly `κ < 2/5`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem cube_le_of_le_D (n x D : ℕ) (hx : x ≤ D) (h : 25 * D ^ 3 < 4 * n) :
    (x : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ) := by
  have h1 : x ^ 3 ≤ D ^ 3 := Nat.pow_le_pow_left hx 3
  have h2 : 25 * x ^ 3 ≤ 4 * n := by linarith
  have h3 : (25 : ℝ) * (x : ℝ) ^ 3 ≤ 4 * (n : ℝ) := by exact_mod_cast h2
  linarith


/-- Curvature `25 D³ < 4 n` gives `D ≤ (2/5) √(n/D)`. -/
theorem hk_of_curv (n D : ℕ) (hD : 0 < D) (hn : 0 < n) (h : 25 * D ^ 3 < 4 * n) :
    (D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (D : ℝ)) := by
  have hDR : (0 : ℝ) < D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  refine hk_of_cube _ _ _ hDR hnR (by norm_num) ?_
  have h3 : (25 : ℝ) * (D : ℝ) ^ 3 < 4 * (n : ℝ) := by exact_mod_cast h
  have e : ((2 : ℝ) / 5) ^ 2 = 4 / 25 := by norm_num
  rw [e]
  linarith

/-- If `1000 p ≤ D = p + q + K` and `K² = 4pq + 1`, then `p q ≥ 50`. -/
theorem pq_ge_fifty (p q K D : ℕ) (hD : D = p + q + K) (hK : K ^ 2 = 4 * p * q + 1)
    (hp : 1 ≤ p) (h : 1000 * p ≤ D) : 50 ≤ p * q := by
  have hKle : K ≤ p + q := by
    by_contra hc
    have hc' : p + q + 1 ≤ K := by omega
    have h2 : (p + q + 1) ^ 2 ≤ K ^ 2 := Nat.pow_le_pow_left hc' 2
    have h3 : ((p : ℤ) + q + 1) ^ 2 ≤ (K : ℤ) ^ 2 := by exact_mod_cast h2
    have h4 : (K : ℤ) ^ 2 = 4 * p * q + 1 := by exact_mod_cast hK
    nlinarith [sq_nonneg ((p : ℤ) - q)]
  have hq : 499 * p ≤ q := by omega
  have h5 : p * (499 * p) ≤ p * q := Nat.mul_le_mul_left p hq
  have h6 : 1 ≤ p * p := Nat.mul_le_mul hp hp
  nlinarith [h5, h6]

theorem left_hKA_entry_cross (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ))
    (hq0 : ((N 0).F.q : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ))
    (hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ))) := by
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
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
    cases j with
    | zero => nlinarith [hq0, hnR]
    | succ j =>
      obtain ⟨u, v, hv, hN⟩ := S.step j (by omega)
      have hF : (N (j + 1)).F = (N j).F.leftChild := by
        rw [hN]; simp only [Node.child1, postStrip_F]
      rw [hF, Farey.leftChild_q]
      have hcube :
          ((N j).F.D : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ) := by
        exact cube_le_of_le_D n (N j).F.D (N j).F.D le_rfl
          (hDpar j (by omega))
      nlinarith [hcube, hnR]

theorem right_hKA_entry_cross (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ))
    (hp0 : ((N 0).F.p : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ))
    (hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ))) := by
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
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
    cases j with
    | zero => nlinarith [hp0, hnR]
    | succ j =>
      obtain ⟨u, v, hu, hN⟩ := S.step j (by omega)
      have hF : (N (j + 1)).F = (N j).F.rightChild := by
        rw [hN]; simp only [Node.child2, postStrip_F]
      rw [hF, Farey.rightChild_p]
      have hcube :
          ((N j).F.D : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ) := by
        exact cube_le_of_le_D n (N j).F.D (N j).F.D le_rfl
          (hDpar j (by omega))
      nlinarith [hcube, hnR]


/--
Weighted left-spine HKA estimates up to the first curvature crossing.
Only the parent nodes j < m need the strict curvature hypothesis; the
endpoint's small-axis cube bound is inherited from the final parent.
-/
theorem left_hKA_entry_cross_survival (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ))
    (hq0 : ((N 0).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ))
    (hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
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
    cases j with
    | zero => exact hq0
    | succ j =>
      obtain ⟨u, v, hv, hN⟩ := S.step j (by omega)
      have hF : (N (j + 1)).F = (N j).F.leftChild := by
        rw [hN]
        simp only [Node.child1, postStrip_F]
      rw [hF, Farey.leftChild_q]
      have hcube := cube_le_of_le_D n _ _ le_rfl (hDpar j (by omega))
      nlinarith [hcube]

/-- Weighted right-spine HKA estimates up to the first curvature crossing. -/
theorem right_hKA_entry_cross_survival (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ))
    (hp0 : ((N 0).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ))
    (hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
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
    cases j with
    | zero => exact hp0
    | succ j =>
      obtain ⟨u, v, hu, hN⟩ := S.step j (by omega)
      have hF : (N (j + 1)).F = (N j).F.rightChild := by
        rw [hN]
        simp only [Node.child2, postStrip_F]
      rw [hF, Farey.rightChild_p]
      have hcube := cube_le_of_le_D n _ _ le_rfl (hDpar j (by omega))
      nlinarith [hcube]

/--
Weighted left-spine HKA estimates when each parent only has the relaxed
5/12 curvature available at a right-child head.  Since
(5/12)^2 = 25/144, this gives exactly the cube bound consumed by
left_hKA_survival.
-/
theorem left_hKA_entry_cross_survival_five_twelfths (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ))
    (hq0 : ((N 0).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ))
    (hDpar : ∀ j, j < m →
      ((N j).F.D : ℝ) ≤
        (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ))) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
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
    cases j with
    | zero => exact hq0
    | succ j =>
      obtain ⟨u, v, hv, hN⟩ := S.step j (by omega)
      have hF : (N (j + 1)).F = (N j).F.leftChild := by
        rw [hN]
        simp only [Node.child1, postStrip_F]
      have hDpos : 0 < ((N j).F.D : ℝ) := by
        have hp := S.hp j (by omega)
        have hDnat : 0 < (N j).F.D :=
          lt_of_lt_of_le hp (N j).F.p_lt_D.le
        exact_mod_cast hDnat
      have hcube := cube_of_hk _ _ _ hDpos hnR (hDpar j (by omega))
      have hk2 : (5 / 12 : ℝ) ^ 2 = 25 / 144 := by norm_num
      rw [hk2] at hcube
      rw [hF, Farey.leftChild_q]
      exact hcube

/-- Mirrored weighted right-spine HKA estimates with 5/12 parent curvature. -/
theorem right_hKA_entry_cross_survival_five_twelfths (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ))
    (hp0 : ((N 0).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ))
    (hDpar : ∀ j, j < m →
      ((N j).F.D : ℝ) ≤
        (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ))) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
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
    cases j with
    | zero => exact hp0
    | succ j =>
      obtain ⟨u, v, hu, hN⟩ := S.step j (by omega)
      have hF : (N (j + 1)).F = (N j).F.rightChild := by
        rw [hN]
        simp only [Node.child2, postStrip_F]
      have hDpos : 0 < ((N j).F.D : ℝ) := by
        have hq := S.hq j (by omega)
        have hDnat : 0 < (N j).F.D :=
          lt_of_lt_of_le hq (N j).F.q_lt_D.le
        exact_mod_cast hDnat
      have hcube := cube_of_hk _ _ _ hDpos hnR (hDpar j (by omega))
      have hk2 : (5 / 12 : ℝ) ^ 2 = 25 / 144 := by norm_num
      rw [hk2] at hcube
      rw [hF, Farey.rightChild_p]
      exact hcube



/-- Wide-window weighted left-spine estimates through the first crossing. -/
theorem left_hKA_entry_cross_survival_wide (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hpt0 : ((N 0).F.p : ℝ) ≤ t / 4000)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ))
    (hq0 : ((N 0).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ))
    (hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  refine left_hKA_survival_wide n N S t ht ht3 ?_ ?_ ?_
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
    cases j with
    | zero => exact hq0
    | succ j =>
      obtain ⟨u, v, hv, hN⟩ := S.step j (by omega)
      have hF : (N (j + 1)).F = (N j).F.leftChild := by
        rw [hN]
        simp only [Node.child1, postStrip_F]
      rw [hF, Farey.leftChild_q]
      have hcube := cube_le_of_le_D n _ _ le_rfl (hDpar j (by omega))
      nlinarith [hcube]

/-- Wide-window weighted right-spine estimates through the first crossing. -/
theorem right_hKA_entry_cross_survival_wide (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hqt0 : ((N 0).F.q : ℝ) ≤ t / 4000)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ))
    (hp0 : ((N 0).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ))
    (hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  refine right_hKA_survival_wide n N S t ht ht3 ?_ ?_ ?_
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
    cases j with
    | zero => exact hp0
    | succ j =>
      obtain ⟨u, v, hu, hN⟩ := S.step j (by omega)
      have hF : (N (j + 1)).F = (N j).F.rightChild := by
        rw [hN]
        simp only [Node.child2, postStrip_F]
      rw [hF, Farey.rightChild_p]
      have hcube := cube_le_of_le_D n _ _ le_rfl (hDpar j (by omega))
      nlinarith [hcube]

end Sladkey
end DirichletDivisor
