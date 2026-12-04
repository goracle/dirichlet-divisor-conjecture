import DirichletDivisor.Sladkey.SurvSpineNode
import DirichletDivisor.Sladkey.SpineStripSurvivalWide

set_option linter.style.whitespace false

/-!
# Sladkey: post-strip inputs from the wide spine-survival estimates

These wrappers carry the relaxed HKA bounds (curvature at most 2/5 of the
scale and depth coefficient 4/5) into the per-node epsilon and lineage
bounds. They parallel the narrow node-input proofs without changing them.
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_node_inputs_survival_wide (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ)))
    (j : ℕ) (hj : j ≤ m) :
    eps1 n (postStrip n (N j)) ≤ eps1 n (N 0) + 1 ∧
      -3 - (j : ℝ) < gOf n (postStrip n (N j)) := by
  obtain ⟨h1, h2⟩ :=
    left_spine_one_strip_survival_wide n hn N S e0 g0 hup hK hA j hj
  refine ⟨?_, ?_⟩
  · rw [eps1_post_exact]
    by_cases hf : FireCol n (N j)
    · have h3 := h2 hf
      rw [if_pos hf]
      linarith
    · rw [if_neg hf]
      rcases h1 with h | h <;> linarith
  · rw [gOf_postStrip n _ (S.hpos j hj)]
    exact left_g_lower n N S g0 j hj

theorem right_node_inputs_survival_wide (n : ℕ) (hn : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) → UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ)))
    (j : ℕ) (hj : j ≤ m) :
    eps2 n (postStrip n (N j)) ≤ eps2 n (N 0) + 1 ∧
      -3 - (j : ℝ) < gwOf n (postStrip n (N j)) := by
  obtain ⟨h1, h2⟩ :=
    right_spine_one_strip_survival_wide n hn N S e0 g0 hup hK hA j hj
  refine ⟨?_, ?_⟩
  · rw [eps2_post_exact]
    by_cases hf : FireRow n (N j)
    · have h3 := h2 hf
      rw [if_pos hf]
      linarith
    · rw [if_neg hf]
      rcases h1 with h | h <;> linarith
  · rw [gwOf_postStrip n _ (S.hpos j hj)]
    exact right_gw_lower n N S g0 j hj

end Sladkey
end DirichletDivisor
