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

/-- In the Gaussian regime `β ≥ max 1 (L/π)`, `K ≥ 1`, `L ≥ 1`, the geometric hypotheses of
`saddleTotalErr_le_closed_final` hold automatically. -/
theorem saddle_regime_conditions (β K L : ℝ) (hL1 : 1 ≤ L) (hβ1 : 1 ≤ β)
    (hβL : L ≤ Real.pi * β) (hK : 1 ≤ K) :
    Real.sqrt (L / (Real.pi * β)) ≤ 1 ∧ 1 / Real.sqrt (8 * Real.pi * β) ≤ 1 ∧
      1 / Real.sqrt (8 * Real.pi * β) ≤ K ∧ 1 ≤ 2 * (2 * Real.pi * β) ∧
      1 ≤ 2 * (2 * Real.pi * β) * Real.sqrt (L / (Real.pi * β)) ∧ 1 ≤ Real.pi * β * K := by
  have hpi := Real.pi_gt_three
  have hu3 : 3 ≤ Real.pi * β := by nlinarith
  have hupos : 0 < Real.pi * β := by linarith
  have h8 : 1 ≤ Real.sqrt (8 * Real.pi * β) := by
    have h := Real.sqrt_le_sqrt (show (1 : ℝ) ≤ 8 * Real.pi * β by nlinarith)
    rwa [Real.sqrt_one] at h
  have h8pos : 0 < Real.sqrt (8 * Real.pi * β) := by linarith
  have hrec : 1 / Real.sqrt (8 * Real.pi * β) ≤ 1 := (div_le_one h8pos).2 h8
  refine ⟨?_, hrec, hrec.trans hK, by nlinarith, ?_, by nlinarith⟩
  · have h := Real.sqrt_le_sqrt ((div_le_one hupos).2 hβL)
    rwa [Real.sqrt_one] at h
  · set u : ℝ := Real.pi * β with hu
    set r : ℝ := Real.sqrt (L / u) with hr
    have hr0 : 0 ≤ r := Real.sqrt_nonneg _
    have hr2 : r ^ 2 = L / u := Real.sq_sqrt (by positivity)
    have hus : u * r ^ 2 = L := by rw [hr2]; field_simp
    have e : 2 * (2 * Real.pi * β) * r = 4 * (u * r) := by rw [hu]; ring
    rw [e]
    by_contra h
    push Not at h
    have h1 : u * r < 1 / 4 := by linarith
    have h0 : 0 ≤ u * r := by positivity
    have h2 : (u * r) ^ 2 < 1 / 16 := by nlinarith
    have h3 : (u * r) ^ 2 = u * L := by
      calc (u * r) ^ 2 = u * (u * r ^ 2) := by ring
        _ = u * L := by rw [hus]
    nlinarith

end ThreeTen
end DirichletDivisor
