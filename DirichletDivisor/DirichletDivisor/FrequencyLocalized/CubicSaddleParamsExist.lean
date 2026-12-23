module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleParamsPolylog

@[expose] public section

set_option linter.style.whitespace false

/-!
# Existence of the saddle truncation parameters (Hiary Lemma 5.5, `β ≥ L` regime)

For `saddleTotalErr_le_closed_final` the truncation orders `n`, `nE` and the Gaussian exponent
`L` are free choices; the remaining hypotheses (`hD`, `hG`, `hT1`, `hpbK`, …) are lower bounds on
`β K`.  This file supplies orders and an exponent satisfying `hB`, `hE`, `hA`, `hC`, with
`n`, `nE` of logarithmic size.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem saddle_params_exist (i : ℕ) (c β K R ε : ℝ) (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K)
    (hR : 0 < R) :
    ∃ (n nE : ℕ) (L : ℝ), 1 ≤ n ∧ 1 ≤ nE ∧ 0 < L ∧
      24 ≤ ε * 2 ^ n ∧
      24 * ((2 * K) ^ i / (Real.pi * β * K)) ≤ ε * 2 ^ nE ∧
      (n : ℝ) ≤ max 0 (Real.logb 2 (24 / ε)) + 2 ∧
      (nE : ℝ) ≤ max 0 (Real.logb 2 (24 * ((2 * K) ^ i / (Real.pi * β * K)) / ε)) + 2 ∧
      Real.log (R ^ (i + 1) / (ε / 6)) ≤ L ∧
      Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤ 2 * L := by
  have hC0 : 0 < 24 * ((2 * K) ^ i / (Real.pi * β * K)) := by positivity
  obtain ⟨n, hn1, hn2, hn3⟩ := exists_trunc_order ε 24 hε (by norm_num)
  obtain ⟨nE, hE1, hE2, hE3⟩ := exists_trunc_order ε _ hε hC0
  refine ⟨n, nE, max 1 (max (Real.log (R ^ (i + 1) / (ε / 6)))
    (Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ)) / (ε / 6)) / 2)),
    hn1, hE1, lt_of_lt_of_le one_pos (le_max_left _ _), hn2, hE2, hn3, hE3, ?_, ?_⟩
  · exact le_trans (le_max_left _ _) (le_max_right _ _)
  · have h := le_trans (le_max_right _ _) (le_max_right (1 : ℝ) (max
      (Real.log (R ^ (i + 1) / (ε / 6)))
      (Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ)) / (ε / 6)) / 2)))
    linarith

end ThreeTen
end DirichletDivisor
