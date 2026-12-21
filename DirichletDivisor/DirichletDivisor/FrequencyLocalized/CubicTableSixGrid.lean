module

public import DirichletDivisor.FrequencyLocalized.CubicTableBudget

@[expose] public section

set_option linter.style.whitespace false

/-!
# The size of Hiary's six-variable table (arXiv 0711.5005, §4.4; WP C8)

Hiary's table `W(M, l, S; β₁, β₂, β₃, τ, ρ, γ)` (`M` the block length) is built on the grid
with ranges and spacings (read from the paper, Section 4.4):

| variable | range | spacing |
|---|---|---|
| `β₁, β₂, β₃` | `[0,1)` | `1/(16π M)`, `1/(16π M²)`, `1/(16π M³)` |
| `τ` | `[-N/M³, N/M³]` | `1/(16π M²)` |
| `ρ` | `[-1/M², 1/M²]` | `1/(16π N M)` |
| `γ` | `[-1/M², 1/M²]` | `M/(16π N)` |

For `1 ≤ M` and `M³ ≤ N` (the regime `M ≤ ν N^{1/9}` of the paper) the number of grid points is
at most `105⁶ N³ M`; with `M ≤ Λ N` and `N ≤ Λ K^μ` this is `≤ 105⁶ Λ⁵ (K^μ)⁴ = 105⁶ Λ⁵ K^{4μ}`,
the table size used in `CubicTableBudget`.  Each coordinate count is the `2B/w + 4` of
`grid_index_card_le` (a symmetric index box covering `[-B, B]` at spacing `w`).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem six_grid_factor_le (u : ℝ) (hu : 1 ≤ u) :
    32 * Real.pi * u + 4 ≤ 105 * u := by
  have hπ := Real.pi_lt_d2
  nlinarith [Real.pi_pos]

/-- **Grid count of the six-variable table.** -/
theorem six_grid_count_le (M N : ℝ) (hM : 1 ≤ M) (hMN : M ^ 3 ≤ N) :
    (2 * (1 / (1 / (16 * Real.pi * M))) + 4) *
      (2 * (1 / (1 / (16 * Real.pi * M ^ 2))) + 4) *
      (2 * (1 / (1 / (16 * Real.pi * M ^ 3))) + 4) *
      (2 * ((N / M ^ 3) / (1 / (16 * Real.pi * M ^ 2))) + 4) *
      (2 * ((1 / M ^ 2) / (1 / (16 * Real.pi * N * M))) + 4) *
      (2 * ((1 / M ^ 2) / (M / (16 * Real.pi * N))) + 4) ≤
    105 ^ 6 * N ^ 3 * M := by
  have hM0 : 0 < M := by linarith
  have hM3 : 1 ≤ M ^ 3 := one_le_pow₀ hM
  have hM2 : 1 ≤ M ^ 2 := one_le_pow₀ hM
  have hN0 : 0 < N := by linarith
  have hπ0 := Real.pi_pos
  have hNM : 1 ≤ N / M := by
    rw [le_div_iff₀ hM0]
    nlinarith [sq_nonneg M]
  have hNM3 : 1 ≤ N / M ^ 3 := by
    rw [le_div_iff₀ (by positivity)]
    linarith
  have f1 : 2 * (1 / (1 / (16 * Real.pi * M))) + 4 = 32 * Real.pi * M + 4 := by
    field_simp
    ring
  have f2 : 2 * (1 / (1 / (16 * Real.pi * M ^ 2))) + 4 = 32 * Real.pi * M ^ 2 + 4 := by
    field_simp
    ring
  have f3 : 2 * (1 / (1 / (16 * Real.pi * M ^ 3))) + 4 = 32 * Real.pi * M ^ 3 + 4 := by
    field_simp
    ring
  have f4 : 2 * ((N / M ^ 3) / (1 / (16 * Real.pi * M ^ 2))) + 4 =
      32 * Real.pi * (N / M) + 4 := by
    field_simp
    ring
  have f5 : 2 * ((1 / M ^ 2) / (1 / (16 * Real.pi * N * M))) + 4 =
      32 * Real.pi * (N / M) + 4 := by
    field_simp
    ring
  have f6 : 2 * ((1 / M ^ 2) / (M / (16 * Real.pi * N))) + 4 =
      32 * Real.pi * (N / M ^ 3) + 4 := by
    field_simp
    ring
  rw [f1, f2, f3, f4, f5, f6]
  have g1 := six_grid_factor_le M hM
  have g2 := six_grid_factor_le (M ^ 2) hM2
  have g3 := six_grid_factor_le (M ^ 3) hM3
  have g4 := six_grid_factor_le (N / M) hNM
  have g6 := six_grid_factor_le (N / M ^ 3) hNM3
  have p1 : 0 ≤ 32 * Real.pi * M + 4 := by positivity
  have p2 : 0 ≤ 32 * Real.pi * M ^ 2 + 4 := by positivity
  have p3 : 0 ≤ 32 * Real.pi * M ^ 3 + 4 := by positivity
  have p4 : 0 ≤ 32 * Real.pi * (N / M) + 4 := by positivity
  have p6 : 0 ≤ 32 * Real.pi * (N / M ^ 3) + 4 := by positivity
  have hprod :
      (32 * Real.pi * M + 4) * (32 * Real.pi * M ^ 2 + 4) * (32 * Real.pi * M ^ 3 + 4) *
        (32 * Real.pi * (N / M) + 4) * (32 * Real.pi * (N / M) + 4) *
        (32 * Real.pi * (N / M ^ 3) + 4) ≤
      (105 * M) * (105 * M ^ 2) * (105 * M ^ 3) * (105 * (N / M)) * (105 * (N / M)) *
        (105 * (N / M ^ 3)) := by
    gcongr
  refine le_trans hprod (le_of_eq ?_)
  field_simp
  ring

/-- **Table size against the budget.**  With `M ≤ Λ N` and `N ≤ Λ Kμ` (`Kμ = K^μ`), the
six-variable grid has at most `105⁶ Λ⁵ Kμ⁴ = 105⁶ Λ⁵ K^{4μ}` points. -/
theorem six_grid_count_budget (M N lam Kmu : ℝ) (hM : 1 ≤ M) (hMN : M ^ 3 ≤ N)
    (hlam : 1 ≤ lam) (hMl : M ≤ lam * N) (hNl : N ≤ lam * Kmu) :
    105 ^ 6 * N ^ 3 * M ≤ 105 ^ 6 * lam ^ 5 * Kmu ^ 4 := by
  have hN0 : 0 < N := by nlinarith [one_le_pow₀ (n := 3) hM]
  have hlam0 : 0 < lam := by linarith
  have hK0 : 0 ≤ Kmu := by
    by_contra h
    push Not at h
    nlinarith
  have h1 : N ^ 3 * M ≤ N ^ 3 * (lam * N) :=
    mul_le_mul_of_nonneg_left hMl (by positivity)
  have h2 : N ^ 4 ≤ (lam * Kmu) ^ 4 := pow_le_pow_left₀ hN0.le hNl 4
  have h3 : N ^ 3 * (lam * N) = lam * N ^ 4 := by ring
  have h4 : lam * N ^ 4 ≤ lam * (lam * Kmu) ^ 4 := mul_le_mul_of_nonneg_left h2 hlam0.le
  have h5 : lam * (lam * Kmu) ^ 4 = lam ^ 5 * Kmu ^ 4 := by ring
  have h6 : N ^ 3 * M ≤ lam ^ 5 * Kmu ^ 4 := by
    calc N ^ 3 * M ≤ N ^ 3 * (lam * N) := h1
      _ = lam * N ^ 4 := h3
      _ ≤ lam * (lam * Kmu) ^ 4 := h4
      _ = lam ^ 5 * Kmu ^ 4 := h5
  calc 105 ^ 6 * N ^ 3 * M = 105 ^ 6 * (N ^ 3 * M) := by ring
    _ ≤ 105 ^ 6 * (lam ^ 5 * Kmu ^ 4) := mul_le_mul_of_nonneg_left h6 (by positivity)
    _ = 105 ^ 6 * lam ^ 5 * Kmu ^ 4 := by ring

end ThreeTen
end DirichletDivisor
