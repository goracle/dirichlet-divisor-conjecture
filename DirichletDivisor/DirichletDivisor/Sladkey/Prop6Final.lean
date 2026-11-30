import DirichletDivisor.Sladkey.Prop6Eps

set_option linter.style.whitespace false

/-!
# Sladkey: the size lemma at a spine node, `Λ − 9`  (`h1_removed` Prop. 6)

For `N (i+1)` a child of the branch `N i` (the spine step), the entry bound `ε ≤ 5` plus one strip
(`+ 1`) gives `B = 6`, hence

* left spine height : `Λ − 9 < h(postStrip N_{i+1})`,
* right spine width : `Λ − 9 < w(postStrip N_{i+1})`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem eps2_post_le_succ (n : ℕ) (M : Node) : eps2 n (postStrip n M) ≤ eps2 n M + 1 := by
  rw [eps2_post_exact]
  split_ifs <;> linarith

/-- **Left spine, height**: `Λ − 9 < h`. -/
theorem left_height_final (n C : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (g0 : -3 < gOf n (N 0)) (i : ℕ) (hi : i + 1 ≤ m) (R : Node) (w : ℕ)
    (hs : step n C (N i) = .branch w (N (i + 1)) R)
    (hk : ((N i).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N i).F.D : ℝ)))
    (hpq : (N (i + 1)).F.p ≤ (N (i + 1)).F.q)
    (hΛ : 1 < LamOf n ((N (i + 1)).F.p : ℝ) ((N (i + 1)).F.q : ℝ) ((N (i + 1)).F.D : ℝ)) :
    LamOf n ((N (i + 1)).F.p : ℝ) ((N (i + 1)).F.q : ℝ) ((N (i + 1)).F.D : ℝ) - 9 <
      ((postStrip n (N (i + 1))).h : ℝ) := by
  have h5 := step_branch_L_eps2_le_five n C hn (N i) (N (i + 1)) R w hs (S.inv i (by omega)) (S.hp i (by omega)) hk
  have h6 := eps2_post_le_succ n (N (i + 1))
  have := left_height n hn N S g0 6 (i + 1) hi hpq hΛ (by linarith)
  linarith

/-- **Right spine, width**: `Λ − 9 < w`. -/
theorem right_width_final (n C : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (g0 : -3 < gwOf n (N 0)) (i : ℕ) (hi : i + 1 ≤ m) (L : Node) (w : ℕ)
    (hs : step n C (N i) = .branch w L (N (i + 1))) (hp : 0 < (N i).F.p)
    (hk : ((N i).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N i).F.D : ℝ)))
    (hqp : (N (i + 1)).F.q ≤ (N (i + 1)).F.p)
    (hΛ : 1 < LamOf n ((N (i + 1)).F.q : ℝ) ((N (i + 1)).F.p : ℝ) ((N (i + 1)).F.D : ℝ)) :
    LamOf n ((N (i + 1)).F.q : ℝ) ((N (i + 1)).F.p : ℝ) ((N (i + 1)).F.D : ℝ) - 9 <
      ((postStrip n (N (i + 1))).w : ℝ) := by
  have h5 := step_branch_R_eps1_le_five n C hn (N i) L (N (i + 1)) w hs (S.inv i (by omega)) hp hk
  have h6 := (postStrip_eps1 n (N (i + 1))).2
  have := right_width n hn N S g0 6 (i + 1) hi hqp hΛ (by linarith)
  linarith

end Sladkey
end DirichletDivisor
