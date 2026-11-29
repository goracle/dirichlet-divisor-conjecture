import DirichletDivisor.Sladkey.Offset

set_option linter.style.whitespace false

/-!
# Sladkey: the exact one-step recursions for `g` and `g_w`  (`h1_removed` Lemma 1)

With `ε₁ = c₁ + 1 − 2√(pn)`, `ε₂ = c₂ + 1 − 2√(qn)`,
`g = h + c₂ − K√(n/p)`, `g_w = w + c₁ − K√(n/q)`:

* left child  (`child1`): `g' = g + ε₁ − 1`;
* right child (`child2`): `g_w' = g_w + ε₂ − 1`.

Pure algebra on the node fields (no hypotheses beyond `v₆ ≤ h`, `u₇ ≤ w`, `p, q > 0`).
First block of the (DL) / `Surv` development (`h1_removed` Props 5, 6; `h0_proved` Prop. 3).
-/

namespace DirichletDivisor
namespace Sladkey

/-- `g = h + c₂ − K √(n/p)`. -/
noncomputable def gOf (n : ℕ) (N : Node) : ℝ :=
  (N.h : ℝ) + N.c2 - N.F.K * Real.sqrt ((n : ℝ) / N.F.p)

/-- `g_w = w + c₁ − K √(n/q)`. -/
noncomputable def gwOf (n : ℕ) (N : Node) : ℝ :=
  (N.w : ℝ) + N.c1 - N.F.K * Real.sqrt ((n : ℝ) / N.F.q)

/-- `ε₁ = c₁ + 1 − 2√(pn)`. -/
noncomputable def eps1 (n : ℕ) (N : Node) : ℝ :=
  (N.c1 : ℝ) + 1 - 2 * Real.sqrt ((N.F.p : ℝ) * n)

/-- `ε₂ = c₂ + 1 − 2√(qn)`. -/
noncomputable def eps2 (n : ℕ) (N : Node) : ℝ :=
  (N.c2 : ℝ) + 1 - 2 * Real.sqrt ((N.F.q : ℝ) * n)

theorem mul_sqrt_div (P n : ℝ) (hP : 0 < P) :
    P * Real.sqrt (n / P) = Real.sqrt (P * n) := by
  have h : P * n = P ^ 2 * (n / P) := by field_simp
  rw [h, Real.sqrt_mul (sq_nonneg P), Real.sqrt_sq hP.le]

/-- **Left child**: `g' = g + ε₁ − 1`. -/
theorem g_left (n : ℕ) (N : Node) (u4 v6 : ℕ) (hv : v6 ≤ N.h) (hp : 0 < N.F.p) :
    gOf n (N.child1 u4 v6) = gOf n N + eps1 n N - 1 := by
  have hs := mul_sqrt_div (N.F.p : ℝ) n (by exact_mod_cast hp)
  unfold gOf eps1
  simp only [Node.child1, Farey.leftChild_p, Farey.leftChild_K]
  push_cast [Nat.cast_sub hv]
  linear_combination (-2) * hs

/-- **Right child**: `g_w' = g_w + ε₂ − 1`. -/
theorem gw_right (n : ℕ) (N : Node) (u7 v5 : ℕ) (hu : u7 ≤ N.w) (hq : 0 < N.F.q) :
    gwOf n (N.child2 u7 v5) = gwOf n N + eps2 n N - 1 := by
  have hs := mul_sqrt_div (N.F.q : ℝ) n (by exact_mod_cast hq)
  unfold gwOf eps2
  simp only [Node.child2, Farey.rightChild_q, Farey.rightChild_K]
  push_cast [Nat.cast_sub hu]
  linear_combination (-2) * hs

/-- Inherited data of the left child (`c₁' = c₁`, `p' = p`). -/
theorem eps1_left (n : ℕ) (N : Node) (u4 v6 : ℕ) :
    eps1 n (N.child1 u4 v6) = eps1 n N := by
  simp [eps1, Node.child1]

/-- Inherited data of the right child (`c₂' = c₂`, `q' = q`). -/
theorem eps2_right (n : ℕ) (N : Node) (u7 v5 : ℕ) :
    eps2 n (N.child2 u7 v5) = eps2 n N := by
  simp [eps2, Node.child2]

/-- Positivity of `ε₁, ε₂` from the offset invariant. -/
theorem eps_pos_of_off (n : ℕ) (N : Node) (hI : OffInv n N) :
    0 < eps1 n N ∧ 0 < eps2 n N := by
  obtain ⟨h1, h2⟩ := hI
  have key : ∀ (P c : ℕ), 4 * P * n < (c + 1) ^ 2 →
      2 * Real.sqrt ((P : ℝ) * n) < (c : ℝ) + 1 := by
    intro P c h
    have hr : (0 : ℝ) ≤ (P : ℝ) * n := by positivity
    have h' : 4 * (P : ℝ) * n < ((c : ℝ) + 1) ^ 2 := by exact_mod_cast h
    have hs := Real.sq_sqrt hr
    have h0 := Real.sqrt_nonneg ((P : ℝ) * n)
    by_contra hcon
    push_neg at hcon
    have h3 := mul_self_le_mul_self (by positivity : (0 : ℝ) ≤ (c : ℝ) + 1) hcon
    nlinarith [h3, hs, h']
  constructor
  · unfold eps1; linarith [key _ _ h1]
  · unfold eps2; linarith [key _ _ h2]

end Sladkey
end DirichletDivisor
