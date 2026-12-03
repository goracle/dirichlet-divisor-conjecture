import DirichletDivisor.Sladkey.LeftSpine
import DirichletDivisor.Sladkey.RightSpine
import DirichletDivisor.Sladkey.Prop5Core

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
A left-spine one-strip theorem at the actual survival constant. The K and
depth estimates are requested only at an index where its own column strip
fires or where its next child fires (the latter uses the parent's estimate).

-/
theorem left_spine_one_strip_survival_wide_of_fireBounds
    (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ m →
      ((j < m ∧ FireCol n (N (j + 1))) ∨ FireCol n (N j)) →
      ((N j).F.K : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m →
      ((j < m ∧ FireCol n (N (j + 1))) ∨ FireCol n (N j)) → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) :
    ∀ j, j ≤ m →
      (eps1 n (N j) = eps1 n (N 0) ∨
        eps1 n (N j) = eps1 n (N 0) + 1) ∧
      (FireCol n (N j) → eps1 n (N j) = eps1 n (N 0)) := by
  have hpos0 : 0 < eps1 n (N 0) :=
    (eps_pos_of_off n _ (S.inv 0 (Nat.zero_le _))).1
  have hg := left_g_lower n N S g0
  intro j
  induction j with
  | zero =>
      intro _
      exact ⟨Or.inl rfl, fun _ => rfl⟩
  | succ j ih =>
      intro hj
      obtain ⟨ih1, ih2⟩ := ih (by omega)
      obtain ⟨u, v, hv, hN⟩ := S.step j (by omega)
      have he :
          eps1 n (N (j + 1)) =
            eps1 n (N j) + (if FireCol n (N j) then 1 else 0) := by
        rw [hN, eps1_left, eps1_post_exact]
      have hfirst :
          eps1 n (N (j + 1)) = eps1 n (N 0) ∨
            eps1 n (N (j + 1)) = eps1 n (N 0) + 1 := by
        by_cases hf : FireCol n (N j)
        · have h := ih2 hf
          rw [he, if_pos hf, h]
          right
          rfl
        · rw [he, if_neg hf, add_zero]
          exact ih1
      refine ⟨hfirst, ?_⟩
      intro hfire
      rcases hfirst with h | h
      · exact h
      · exfalso
        have hp1 : 0 < (strip1 n (N (j + 1))).F.p := by
          rw [strip1_F]
          exact S.hp _ hj
        have hI1 :=
          (strip1_inv n _ (S.inv (j + 1) hj)).1
        have hcrit :=
          strip2_g_le n (strip1 n (N (j + 1))) hp1 hI1 hfire
            (hup (j + 1) hj hfire)
        rw [gOf_strip1 n _ (S.hpos _ hj), strip1_F, eps1_strip1] at hcrit
        exact no_second_strip_survival_wide n (N (j + 1)).F.p
          (N (j + 1)).F.K (eps1 n (N (j + 1)))
          ((j + 1 : ℕ) : ℝ) _ _
          (S.hp _ hj) hn
          (by rw [h]; linarith)
          (by rw [h]; linarith)
          (hK _ hj (Or.inl ⟨by omega, hfire⟩)) rfl
          (hA _ hj (Or.inl ⟨by omega, hfire⟩)) (hg _ hj) hcrit

/--
Compatibility wrapper for callers that already have full spine HKA bounds.
The conditional theorem needs a node's bounds only when its own column strip
or its next child's column strip fires.
-/
theorem left_spine_one_strip_survival_wide
    (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) :
    ∀ j, j ≤ m →
      (eps1 n (N j) = eps1 n (N 0) ∨
        eps1 n (N j) = eps1 n (N 0) + 1) ∧
      (FireCol n (N j) → eps1 n (N j) = eps1 n (N 0)) := by
  exact left_spine_one_strip_survival_wide_of_fireBounds n hn N S e0 g0 hup
    (fun j hj _ => hK j hj) (fun j hj _ => hA j hj)

/--
The row-spine mirror of left_spine_one_strip_survival, using the same
uniform survival constant and depth margin.
-/
theorem right_spine_one_strip_survival_wide_of_fireBounds
    (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) → UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ m →
      ((j < m ∧ FireRow n (N (j + 1))) ∨ FireRow n (N j)) →
      ((N j).F.K : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m →
      ((j < m ∧ FireRow n (N (j + 1))) ∨ FireRow n (N j)) → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) :
    ∀ j, j ≤ m →
      (eps2 n (N j) = eps2 n (N 0) ∨
        eps2 n (N j) = eps2 n (N 0) + 1) ∧
      (FireRow n (N j) → eps2 n (N j) = eps2 n (N 0)) := by
  have hpos0 : 0 < eps2 n (N 0) :=
    (eps_pos_of_off n _ (S.inv 0 (Nat.zero_le _))).2
  have hg := right_gw_lower n N S g0
  intro j
  induction j with
  | zero =>
      intro _
      exact ⟨Or.inl rfl, fun _ => rfl⟩
  | succ j ih =>
      intro hj
      obtain ⟨ih1, ih2⟩ := ih (by omega)
      obtain ⟨u, v, hu, hN⟩ := S.step j (by omega)
      have he :
          eps2 n (N (j + 1)) =
            eps2 n (N j) + (if FireRow n (N j) then 1 else 0) := by
        rw [hN, eps2_right, eps2_post_exact]
      have hfirst :
          eps2 n (N (j + 1)) = eps2 n (N 0) ∨
            eps2 n (N (j + 1)) = eps2 n (N 0) + 1 := by
        by_cases hf : FireRow n (N j)
        · have h := ih2 hf
          rw [he, if_pos hf, h]
          right
          rfl
        · rw [he, if_neg hf, add_zero]
          exact ih1
      refine ⟨hfirst, ?_⟩
      intro hfire
      rcases hfirst with h | h
      · exact h
      · exfalso
        have hI2 := (S.inv (j + 1) hj).2
        have hcrit :=
          strip1_gw_le n (N (j + 1)) (S.hq _ hj) hI2 hfire
            (hup (j + 1) hj hfire)
        exact no_second_strip_survival_wide n (N (j + 1)).F.q
          (N (j + 1)).F.K (eps2 n (N (j + 1)))
          ((j + 1 : ℕ) : ℝ) _ _
          (S.hq _ hj) hn
          (by rw [h]; linarith)
          (by rw [h]; linarith)
          (hK _ hj (Or.inl ⟨by omega, hfire⟩)) rfl
          (hA _ hj (Or.inl ⟨by omega, hfire⟩)) (hg _ hj) hcrit

/--
Compatibility wrapper for callers that already have full spine HKA bounds.
The conditional theorem needs a node's bounds only when its own row strip
or its next child's row strip fires.
-/
theorem right_spine_one_strip_survival_wide
    (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) → UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) :
    ∀ j, j ≤ m →
      (eps2 n (N j) = eps2 n (N 0) ∨
        eps2 n (N j) = eps2 n (N 0) + 1) ∧
      (FireRow n (N j) → eps2 n (N j) = eps2 n (N 0)) := by
  exact right_spine_one_strip_survival_wide_of_fireBounds n hn N S e0 g0 hup
    (fun j hj _ => hK j hj) (fun j hj _ => hA j hj)

end Sladkey
end DirichletDivisor
