import DirichletDivisor.Sladkey.Prop6
import DirichletDivisor.Sladkey.RightSpine

set_option linter.style.whitespace false

/-!
# Sladkey: the size lemma, right spine  (`h1_removed` Prop. 6, right; mirror of `Prop6`)

`Λ = √n / (4 γ D √q)` with `m = q` (here `LamOf n q p D`), `q ≤ p`.

* `right_K_ge`      : along a right spine `q_j = q₀`, `K_j = K₀ + 2 q j`;
* `right_two_q_j_le`: `2 q j ≤ K_j`;
* `right_width`     : `w(postStrip N_j) > Λ − 3 − B`, given `1 < Λ`, `ε₁,post ≤ B`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem right_K_ge (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m) :
    ∀ j, j ≤ m → (N j).F.q = (N 0).F.q ∧ (N j).F.K = (N 0).F.K + 2 * (N 0).F.q * j := by
  intro j
  induction j with
  | zero => intro _; simp
  | succ j ih =>
    intro hj
    have ih := ih (by omega)
    obtain ⟨u, v, hu, hN⟩ := S.step j (by omega)
    have hF : (N (j + 1)).F = (N j).F.rightChild := by
      rw [hN]; simp only [Node.child2, postStrip_F]
    rw [hF, Farey.rightChild_q, Farey.rightChild_K, ih.1, ih.2]
    refine ⟨rfl, by ring⟩

theorem right_two_q_j_le (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m) (j : ℕ)
    (hj : j ≤ m) :
    2 * (N j).F.q * j ≤ (N j).F.K := by
  obtain ⟨h1, h2⟩ := right_K_ge n N S j hj
  rw [h1, h2]
  exact Nat.le_add_left _ _

theorem F_p_lt_D (F : Farey) : F.p < F.D := by
  have := F.K_pos
  rw [F.D_eq]; omega

/-- **Width bound on a right spine.** -/
theorem right_width (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (g0 : -3 < gwOf n (N 0)) (B : ℝ) (j : ℕ) (hj : j ≤ m)
    (hqp : (N j).F.q ≤ (N j).F.p)
    (hΛ : 1 < LamOf n ((N j).F.q : ℝ) ((N j).F.p : ℝ) ((N j).F.D : ℝ))
    (hB : eps1 n (postStrip n (N j)) ≤ B) :
    LamOf n ((N j).F.q : ℝ) ((N j).F.p : ℝ) ((N j).F.D : ℝ) - 3 - B <
      ((postStrip n (N j)).w : ℝ) := by
  have hq := S.hq j hj
  have hp : 0 < (N j).F.p := lt_of_lt_of_le hq hqp
  have hpR : (0 : ℝ) < (N j).F.p := by exact_mod_cast hp
  have hqR : (0 : ℝ) < (N j).F.q := by exact_mod_cast hq
  have hKR : (0 : ℝ) < (N j).F.K := by exact_mod_cast (N j).F.K_pos
  have hK2 : ((N j).F.K : ℝ) ^ 2 = 4 * ((N j).F.q : ℝ) * ((N j).F.p : ℝ) + 1 := by
    have h : ((N j).F.K : ℝ) ^ 2 = 4 * ((N j).F.p : ℝ) * ((N j).F.q : ℝ) + 1 := by
      exact_mod_cast (N j).F.K_sq
    linarith
  have hpD : (((N j).F.p : ℕ) : ℝ) < ((N j).F.D : ℝ) := by exact_mod_cast F_p_lt_D _
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hM : (postStrip n (N j)).F = (N j).F := postStrip_F n _
  have hs := short_side_pq _ _ _ _ _ hqR hpR hKR hK2 hpD hnR
  have hjK := jbound_core _ _ _ ((N j).F.D : ℝ) _ (j : ℝ) hqR hpR hKR hK2 hpD.le
    (by exact_mod_cast right_two_q_j_le n N S j hj) (Nat.cast_nonneg _) hnR
  have hmhw : mhOf n (postStrip n (N j)) ≤ mwOf n (postStrip n (N j)) := by
    unfold mwOf mhOf
    rw [hM]
    have hsq : Real.sqrt ((n : ℝ) / (N j).F.p) ≤ Real.sqrt ((n : ℝ) / (N j).F.q) :=
      Real.sqrt_le_sqrt (div_le_div_of_nonneg_left hnR.le hqR (by exact_mod_cast hqp))
    exact div_le_div_of_nonneg_right hsq (by positivity)
  have hmw : mwOf n (postStrip n (N j)) = Real.sqrt ((n : ℝ) / (N j).F.q) /
      (((N j).F.K : ℝ) + Real.sqrt (((N j).F.K : ℝ) ^ 2 - 1)) := by
    unfold mwOf; rw [hM]
  have hmh : mhOf n (postStrip n (N j)) = Real.sqrt ((n : ℝ) / (N j).F.p) /
      (((N j).F.K : ℝ) + Real.sqrt (((N j).F.K : ℝ) ^ 2 - 1)) := by
    unfold mhOf; rw [hM]
  unfold LamOf at hΛ ⊢
  have hid := w_identity n (postStrip n (N j)) (by rw [hM]; exact hp) (by rw [hM]; exact hq)
  rw [gwOf_postStrip n _ (S.hpos j hj)] at hid
  have hg := right_gw_lower n N S g0 j hj
  exact size_core (mwOf n (postStrip n (N j))) _ (j : ℝ) (gwOf n (N j))
    (eps1 n (postStrip n (N j))) _ B hΛ (by rw [← hmh] at hs; linarith [hmhw, hs])
    (by rw [hmw]; exact hjK) hid hg hB

end Sladkey
end DirichletDivisor
