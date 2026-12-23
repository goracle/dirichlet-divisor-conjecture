module

public import DirichletDivisor.FrequencyLocalized.MidHiaryTableBudget
public import DirichletDivisor.FrequencyLocalized.CubicTableFFTCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Shell aggregation of the Hiary table fill cost

`tableFill_le_sixGrid` bounds the fill of one shell's table by
`105^6 Nt^3 M * Φ` with `Φ = φ + 3T + 1`.  `mid_hiary_actual_six_grid_shell_sum_le` bounds the
sum of `105^6 Nt^3 M` over the shells by `N^{3/10}`.  This file multiplies the two: if every
shell's fill cost is at most `105^6 Nt^3 M * Φ` for a common `Φ ≥ 0`, the total fill cost is at
most `Φ * N^{3/10}`.  With `Φ` polylogarithmic in `N` (`T ≤ log₂ N + 6` since `M ≤ N`, and `φ`
supplied by the certified-arithmetic layer) this is the `N^{3/10+o(1)}` table-fill budget.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mid_hiary_fill_shell_sum_le
    (Cν : ℝ) (hCν : 0 ≤ Cν) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N J : ℕ, ∀ X ν K Q M Nt fill : ℕ → ℝ, ∀ Φ : ℝ,
        N₀ ≤ (N : ℝ) →
        (J : ℝ) ≤ (N : ℝ) ^ (4 / 15 : ℝ) →
        (∀ j, 2 ^ j * (N : ℝ) ^ (3 / 10 : ℝ) ≤ X j) →
        (∀ j ∈ Finset.range J,
          1 ≤ ν j ∧
            ν j ≤ Cν * (Real.log (N : ℝ) + 1) ^ 2) →
        (∀ j ∈ Finset.range J,
          1 < K j ∧
            0 ≤ Q j ∧
            Q j ≤ K j ∧
            Q j ≤ 2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j ∧
            ∃ μ : ℝ,
              0 ≤ μ ∧
                μ ≤ 1 ∧
                Q j ≤ (K j) ^ μ ∧
                (K j) ^ (4 * μ) = (max 1 (Q j)) ^ 4 ∧
                1 ≤ M j ∧
                (M j) ^ 3 ≤ Nt j ∧
                M j ≤ midHiaryLambda (ν j) * Nt j ∧
                Nt j ≤ midHiaryLambda (ν j) * (K j) ^ μ) →
        0 ≤ Φ →
        (∀ j ∈ Finset.range J, fill j ≤ 105 ^ 6 * (Nt j) ^ 3 * M j * Φ) →
        (∑ j ∈ Finset.range J, fill j) ≤ Φ * (N : ℝ) ^ (3 / 10 : ℝ) := by
  obtain ⟨N₀, hN₀, hsum⟩ := mid_hiary_actual_six_grid_shell_sum_le Cν hCν
  refine ⟨N₀, hN₀, ?_⟩
  intro N J X ν K Q M Nt fill Φ hN hJ hX hν htable hΦ hfill
  have hs := hsum N J X ν K Q M Nt hN hJ hX hν htable
  calc ∑ j ∈ Finset.range J, fill j
      ≤ ∑ j ∈ Finset.range J, 105 ^ 6 * (Nt j) ^ 3 * M j * Φ :=
        Finset.sum_le_sum hfill
    _ = (∑ j ∈ Finset.range J, 105 ^ 6 * (Nt j) ^ 3 * M j) * Φ := by
        rw [Finset.sum_mul]
    _ ≤ (N : ℝ) ^ (3 / 10 : ℝ) * Φ := mul_le_mul_of_nonneg_right hs hΦ
    _ = Φ * (N : ℝ) ^ (3 / 10 : ℝ) := by ring

end ThreeTen
end DirichletDivisor
