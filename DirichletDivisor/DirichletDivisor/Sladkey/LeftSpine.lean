import DirichletDivisor.Sladkey.Prop5Core

set_option linter.style.whitespace false

/-!
# Sladkey: at most one column strip on a left spine  (`h1_removed` Prop. 5, left)

A left spine is a sequence `N j` with `N (j+1) = (postStrip n (N j)).child1 u v`.

* `eps1_post_exact`  : `ε₁(postStrip M) = ε₁(M) + [column strip fires at M]`;
* `left_g_lower`     : `g_j > −3 − j` (from `g₀ > −3`, `g' = g + ε₁ − 1`, `ε₁ > 0`);
* `left_spine_one_strip` : for all `j`, `ε₁(N_j) ∈ {e₀, e₀ + 1}`, and the column strip fires at
  `N_j` only if `ε₁(N_j) = e₀`  (i.e. at most one firing).

Cited hypotheses (all explicit): `hup` (the upper-root exclusion, caveat 2 of the note),
`hK` (`ρ ≤ 0.078`), `hA` (`3 + j < 0.92 u^{3/4}`, from `spine_numeric`), the entry data
`ε₁(N₀) ≤ 13/2`, `g(N₀) > −3`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- The column strip fires at `M` (after its own row strip). -/
def FireCol (n : ℕ) (M : Node) : Prop :=
  (strip1 n M).H 1 (strip1 n M).h ≤ (n : ℤ)

instance (n : ℕ) (M : Node) : Decidable (FireCol n M) := by
  unfold FireCol; infer_instance

/-- Upper-root exclusion at `M`: `h + c₂ < s₊`. -/
def UpperOK (n : ℕ) (M : Node) : Prop :=
  ((M.h : ℝ) + M.c2) <
    ((M.F.K : ℝ) * ((M.c1 : ℝ) + 1) +
      Real.sqrt (((M.c1 : ℝ) + 1) ^ 2 - 4 * (M.F.p : ℝ) * n)) / (2 * (M.F.p : ℝ))

structure IsLeftSpine (n : ℕ) (N : ℕ → Node) (m : ℕ) : Prop where
  step : ∀ j, j < m →
    ∃ u v, v ≤ (postStrip n (N j)).h ∧ N (j + 1) = (postStrip n (N j)).child1 u v
  inv : ∀ j, j ≤ m → OffInv n (N j)
  hpos : ∀ j, j ≤ m → 1 ≤ (N j).h
  hp : ∀ j, j ≤ m → 0 < (N j).F.p

theorem eps1_strip2_exact (n : ℕ) (N1 : Node) :
    eps1 n (strip2 n N1) = eps1 n N1 + (if N1.H 1 N1.h ≤ (n : ℤ) then 1 else 0) := by
  unfold strip2
  split_ifs with h
  · unfold eps1
    dsimp only
    push_cast
    ring
  · simp

theorem eps1_post_exact (n : ℕ) (M : Node) :
    eps1 n (postStrip n M) = eps1 n M + (if FireCol n M then 1 else 0) := by
  unfold postStrip FireCol
  rw [eps1_strip2_exact, eps1_strip1]

theorem gOf_strip1 (n : ℕ) (N : Node) (hh : 1 ≤ N.h) : gOf n (strip1 n N) = gOf n N := by
  unfold strip1
  split_ifs
  · unfold gOf
    dsimp only
    push_cast [Nat.cast_sub hh]
    ring
  · rfl

theorem gOf_strip2 (n : ℕ) (N : Node) : gOf n (strip2 n N) = gOf n N := by
  unfold strip2
  split_ifs
  · first | rfl | simp [gOf]
  · rfl

theorem gOf_postStrip (n : ℕ) (N : Node) (hh : 1 ≤ N.h) :
    gOf n (postStrip n N) = gOf n N := by
  unfold postStrip
  rw [gOf_strip2, gOf_strip1 n N hh]

theorem left_g_lower (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (g0 : -3 < gOf n (N 0)) :
    ∀ j : ℕ, j ≤ m → -3 - (j : ℝ) < gOf n (N j) := by
  intro j
  induction j with
  | zero => intro _; simpa using g0
  | succ j ih =>
    intro hj
    have ih' := ih (by omega)
    obtain ⟨u, v, hv, hN⟩ := S.step j (by omega)
    have hpP : 0 < (postStrip n (N j)).F.p := by rw [postStrip_F]; exact S.hp j (by omega)
    have hpe := (eps_pos_of_off n _ (postStrip_inv n _ (S.inv j (by omega)))).1
    rw [hN, g_left n _ u v hv hpP, gOf_postStrip n _ (S.hpos j (by omega))]
    push_cast
    linarith

theorem left_spine_one_strip (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ))) :
    ∀ j, j ≤ m → (eps1 n (N j) = eps1 n (N 0) ∨ eps1 n (N j) = eps1 n (N 0) + 1) ∧
      (FireCol n (N j) → eps1 n (N j) = eps1 n (N 0)) := by
  have hpos0 : 0 < eps1 n (N 0) := (eps_pos_of_off n _ (S.inv 0 (Nat.zero_le _))).1
  have hg := left_g_lower n N S g0
  intro j
  induction j with
  | zero => intro _; exact ⟨Or.inl rfl, fun _ => rfl⟩
  | succ j ih =>
    intro hj
    obtain ⟨ih1, ih2⟩ := ih (by omega)
    obtain ⟨u, v, hv, hN⟩ := S.step j (by omega)
    have he : eps1 n (N (j + 1)) = eps1 n (N j) + (if FireCol n (N j) then 1 else 0) := by
      rw [hN, eps1_left, eps1_post_exact]
    have hfirst : eps1 n (N (j + 1)) = eps1 n (N 0) ∨ eps1 n (N (j + 1)) = eps1 n (N 0) + 1 := by
      by_cases hf : FireCol n (N j)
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
      have hp1 : 0 < (strip1 n (N (j + 1))).F.p := by rw [strip1_F]; exact S.hp _ hj
      have hI1 := (strip1_inv n _ (S.inv (j + 1) hj)).1
      have hcrit := strip2_g_le n (strip1 n (N (j + 1))) hp1 hI1 hfire (hup (j + 1) hj hfire)
      rw [gOf_strip1 n _ (S.hpos _ hj), strip1_F, eps1_strip1] at hcrit
      exact no_second_strip n (N (j + 1)).F.p (N (j + 1)).F.K (eps1 n (N (j + 1))) ((j + 1 : ℕ) : ℝ)
        _ _ (S.hp _ hj) hn (by rw [h]; linarith) (by rw [h]; linarith) (hK _ hj) rfl (hA _ hj)
        (hg _ hj) hcrit

end Sladkey
end DirichletDivisor
