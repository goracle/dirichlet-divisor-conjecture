import DirichletDivisor.Sladkey.LeftSpine

set_option linter.style.whitespace false

/-!
# Sladkey: at most one row strip on a right spine  (`h1_removed` Prop. 5, right)

Mirror of `LeftSpine`: `N (j+1) = (postStrip n (N j)).child2 u v`, `ε₂`, `g_w`, `q`, row strip.
The row strip is the first strip of `postStrip`, so it acts on `N j` itself.
-/

namespace DirichletDivisor
namespace Sladkey

/-- The row strip fires at `M`. -/
def FireRow (n : ℕ) (M : Node) : Prop :=
  M.H M.w 1 ≤ (n : ℤ)

instance (n : ℕ) (M : Node) : Decidable (FireRow n M) := by
  unfold FireRow; infer_instance

/-- Upper-root exclusion for the row strip: `w + c₁ < t₊`. -/
def UpperOKRow (n : ℕ) (M : Node) : Prop :=
  ((M.w : ℝ) + M.c1) <
    ((M.F.K : ℝ) * ((M.c2 : ℝ) + 1) +
      Real.sqrt (((M.c2 : ℝ) + 1) ^ 2 - 4 * (M.F.q : ℝ) * n)) / (2 * (M.F.q : ℝ))

structure IsRightSpine (n : ℕ) (N : ℕ → Node) (m : ℕ) : Prop where
  step : ∀ j, j < m →
    ∃ u v, u ≤ (postStrip n (N j)).w ∧ N (j + 1) = (postStrip n (N j)).child2 u v
  inv : ∀ j, j ≤ m → OffInv n (N j)
  hpos : ∀ j, j ≤ m → 1 ≤ (N j).w
  hq : ∀ j, j ≤ m → 0 < (N j).F.q

theorem eps2_strip1_exact (n : ℕ) (N : Node) :
    eps2 n (strip1 n N) = eps2 n N + (if N.H N.w 1 ≤ (n : ℤ) then 1 else 0) := by
  unfold strip1
  split_ifs with h
  · unfold eps2
    dsimp only
    push_cast
    ring
  · simp

theorem eps2_post_exact (n : ℕ) (M : Node) :
    eps2 n (postStrip n M) = eps2 n M + (if FireRow n M then 1 else 0) := by
  unfold postStrip FireRow
  rw [eps2_strip2, eps2_strip1_exact]

theorem strip1_w (n : ℕ) (N : Node) : (strip1 n N).w = N.w := by
  unfold strip1
  split_ifs <;> rfl

theorem gwOf_strip1 (n : ℕ) (N : Node) : gwOf n (strip1 n N) = gwOf n N := by
  unfold strip1
  split_ifs
  · first | rfl | simp [gwOf]
  · rfl

theorem gwOf_strip2 (n : ℕ) (N : Node) (hh : 1 ≤ N.w) : gwOf n (strip2 n N) = gwOf n N := by
  unfold strip2
  split_ifs
  · unfold gwOf
    dsimp only
    push_cast [Nat.cast_sub hh]
    ring
  · rfl

theorem gwOf_postStrip (n : ℕ) (N : Node) (hh : 1 ≤ N.w) :
    gwOf n (postStrip n N) = gwOf n N := by
  unfold postStrip
  rw [gwOf_strip2 n _ (by rw [strip1_w]; exact hh), gwOf_strip1]

theorem right_gw_lower (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (g0 : -3 < gwOf n (N 0)) :
    ∀ j : ℕ, j ≤ m → -3 - (j : ℝ) < gwOf n (N j) := by
  intro j
  induction j with
  | zero => intro _; simpa using g0
  | succ j ih =>
    intro hj
    have ih' := ih (by omega)
    obtain ⟨u, v, hu, hN⟩ := S.step j (by omega)
    have hqP : 0 < (postStrip n (N j)).F.q := by rw [postStrip_F]; exact S.hq j (by omega)
    have hpe := (eps_pos_of_off n _ (postStrip_inv n _ (S.inv j (by omega)))).2
    rw [hN, gw_right n _ u v hu hqP, gwOf_postStrip n _ (S.hpos j (by omega))]
    push_cast
    linarith

theorem right_spine_one_strip (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) → UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ))) :
    ∀ j, j ≤ m → (eps2 n (N j) = eps2 n (N 0) ∨ eps2 n (N j) = eps2 n (N 0) + 1) ∧
      (FireRow n (N j) → eps2 n (N j) = eps2 n (N 0)) := by
  have hpos0 : 0 < eps2 n (N 0) := (eps_pos_of_off n _ (S.inv 0 (Nat.zero_le _))).2
  have hg := right_gw_lower n N S g0
  intro j
  induction j with
  | zero => intro _; exact ⟨Or.inl rfl, fun _ => rfl⟩
  | succ j ih =>
    intro hj
    obtain ⟨ih1, ih2⟩ := ih (by omega)
    obtain ⟨u, v, hu, hN⟩ := S.step j (by omega)
    have he : eps2 n (N (j + 1)) = eps2 n (N j) + (if FireRow n (N j) then 1 else 0) := by
      rw [hN, eps2_right, eps2_post_exact]
    have hfirst : eps2 n (N (j + 1)) = eps2 n (N 0) ∨ eps2 n (N (j + 1)) = eps2 n (N 0) + 1 := by
      by_cases hf : FireRow n (N j)
      · have := ih2 hf
        rw [he, if_pos hf, this]
        right; rfl
      · rw [he, if_neg hf, add_zero]
        exact ih1
    refine ⟨hfirst, ?_⟩
    intro hfire
    rcases hfirst with h | h
    · exact h
    · exfalso
      have hI2 := (S.inv (j + 1) hj).2
      have hcrit := strip1_gw_le n (N (j + 1)) (S.hq _ hj) hI2 hfire (hup (j + 1) hj hfire)
      exact no_second_strip n (N (j + 1)).F.q (N (j + 1)).F.K (eps2 n (N (j + 1))) ((j + 1 : ℕ) : ℝ)
        _ _ (S.hq _ hj) hn (by rw [h]; linarith) (by rw [h]; linarith) (hK _ hj) rfl (hA _ hj)
        (hg _ hj) hcrit

end Sladkey
end DirichletDivisor
