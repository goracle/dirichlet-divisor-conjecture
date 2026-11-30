import DirichletDivisor.Sladkey.SurvJ
import DirichletDivisor.Sladkey.DLSpineEps

set_option linter.style.whitespace false

/-!
# Sladkey: post-strip inputs at *every* node `N j`, `j ≤ m`, of a spine

`left_eps1_post_le` / `right_eps2_post_le` only cover `j < m` (they go through `N (j+1)`).  The
survival step also needs the endpoint `j = m`, so here the bound is taken from
`left_spine_one_strip` and `eps1_post_exact` directly:

* `left_node_inputs`  : `ε₁(postStrip N_j) ≤ ε₁(N₀) + 1` and `−3 − j < g(postStrip N_j)`;
* `right_node_inputs` : `ε₂(postStrip N_j) ≤ ε₂(N₀) + 1` and `−3 − j < g_w(postStrip N_j)`.

These are the `ε₁` / `g > −3 − j` (left child) and `ε₂` / `g_w > −2 − j` (right child or root)
inputs of `stepCore_branch_left` / `stepCore_branch_right`, up to the entry constants.
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_node_inputs (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ)))
    (j : ℕ) (hj : j ≤ m) :
    eps1 n (postStrip n (N j)) ≤ eps1 n (N 0) + 1 ∧
      -3 - (j : ℝ) < gOf n (postStrip n (N j)) := by
  obtain ⟨h1, h2⟩ := left_spine_one_strip n hn N S e0 g0 hup hK hA j hj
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

theorem right_node_inputs (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) → UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ)))
    (j : ℕ) (hj : j ≤ m) :
    eps2 n (postStrip n (N j)) ≤ eps2 n (N 0) + 1 ∧
      -3 - (j : ℝ) < gwOf n (postStrip n (N j)) := by
  obtain ⟨h1, h2⟩ := right_spine_one_strip n hn N S e0 g0 hup hK hA j hj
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
