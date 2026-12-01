import DirichletDivisor.Sladkey.SpineEps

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
    | zero => exact hq0
    | succ j =>
      obtain ⟨u, v, hv, hN⟩ := S.step j (by omega)
      have hF : (N (j + 1)).F = (N j).F.leftChild := by
        rw [hN]; simp only [Node.child1, postStrip_F]
      rw [hF, Farey.leftChild_q]
      exact cube_le_of_le_D n _ _ le_rfl (hDpar j (by omega))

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
    | zero => exact hp0
    | succ j =>
      obtain ⟨u, v, hu, hN⟩ := S.step j (by omega)
      have hF : (N (j + 1)).F = (N j).F.rightChild := by
        rw [hN]; simp only [Node.child2, postStrip_F]
      rw [hF, Farey.rightChild_p]
      exact cube_le_of_le_D n _ _ le_rfl (hDpar j (by omega))

end Sladkey
end DirichletDivisor
