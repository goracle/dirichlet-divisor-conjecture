import DirichletDivisor.FrequencyLocalized.SchedLeafOK

/-!
# `CoefWin` with a nominal window length

The coefficient bound `mordellAllCoeff_bits` uses the width `w` only as a witness for the cell
condition and `|β| w ≤ 1/20`; the coefficient itself does not depend on `w`.  Hence a nominal width
`w = min(edgeA σ/4, 1/20)/|β|` works for every start `u` with `|u| ≤ 1/2`, whatever the actual
(possibly clipped or empty) window length is.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem edgeCellL_nom (σ u ℓ : ℝ) (hσ : 0 < σ) (hu : |u| ≤ 1 / 2) (hℓ0 : 0 ≤ ℓ)
    (hℓ : ℓ ≤ edgeA σ / 4) : EdgeCellL σ u ℓ := by
  have ha : 0 < edgeA σ := by unfold edgeA; have := Real.sqrt_pos.2 hσ; positivity
  by_cases hc : |u| ≤ 1 / 4
  · exact Or.inl hc
  · right
    have hu' := abs_le.1 hu
    push_neg at hc
    rcases lt_or_ge u 0 with hn | hp
    · left
      refine ⟨hn, ?_⟩
      have : 1 / 4 < -u := by rw [abs_of_neg hn] at hc; exact hc
      unfold CellL
      by_cases hs : u + 1 / 2 ≤ edgeA σ
      · exact Or.inl ⟨hs, by linarith [hs]⟩
      · push_neg at hs
        exact Or.inr ⟨hs, by linarith⟩
    · right
      have hp' : 0 < u := by
        rcases hp.lt_or_eq with h | h
        · exact h
        · rw [← h] at hc; simp at hc; linarith
      refine ⟨hp', ?_⟩
      unfold CellL
      by_cases hs : -u + 1 / 2 ≤ edgeA σ
      · exact Or.inl ⟨hs, by linarith [hs]⟩
      · push_neg at hs
        exact Or.inr ⟨hs, by linarith⟩

theorem coefWin_nom (σ u β δ : ℝ) (q : ℕ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hu : |u| ≤ 1 / 2)
    (hβ : |β| ≤ 2 ^ q) (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    ∃ w : ℝ, CoefWin σ u β w δ (q + 7 + ⌈lgu σ⌉₊) := by
  have ha : 0 < edgeA σ := by unfold edgeA; have := Real.sqrt_pos.2 hσ; positivity
  by_cases hb0 : β = 0
  · refine ⟨1, ⟨hσ, hσ1, one_pos, hu, ?_, ?_, hδ, hδ1, ?_⟩⟩
    · unfold EdgeCell; rw [hb0]; simp
      exact edgeCellL_nom σ u 0 hσ hu le_rfl (by linarith)
    · rw [hb0]; simp
    · simpa using one_le_pow₀ (show (1 : ℝ) ≤ 2 by norm_num) (n := q + 7 + ⌈lgu σ⌉₊)
  · set ℓ := min (edgeA σ / 4) (1 / 20) with hℓ
    have hℓ0 : 0 < ℓ := lt_min (by linarith) (by norm_num)
    have hbpos : 0 < |β| := abs_pos.2 hb0
    refine ⟨ℓ / |β|, ⟨hσ, hσ1, by positivity, hu, ?_, ?_, hδ, hδ1, ?_⟩⟩
    · unfold EdgeCell
      rw [show |β| * (ℓ / |β|) = ℓ by field_simp]
      exact edgeCellL_nom σ u ℓ hσ hu hℓ0.le (min_le_left _ _)
    · rw [show |β| * (ℓ / |β|) = ℓ by field_simp]; exact (min_le_right _ _)
    · rw [one_div_div]
      have hs := T4 σ hσ hσ1
      have hsq := Real.sqrt_pos.2 hσ
      have h1 : 1 / ℓ ≤ 64 / Real.sqrt σ := by
        rw [div_le_div_iff₀ hℓ0 hsq, one_mul]
        have : ℓ * 64 ≥ Real.sqrt σ := by
          have hA : edgeA σ / 4 = Real.sqrt σ / 64 := by unfold edgeA; ring
          have h2 : ℓ = Real.sqrt σ / 64 ∨ ℓ = 1 / 20 := by
            rcases min_choice (edgeA σ / 4) (1 / 20) with h | h
            · left; rw [hℓ, h, hA]
            · right; rw [hℓ, h]
          have hs1 : Real.sqrt σ ≤ 1 := Real.sqrt_le_one.2 hσ1
          rcases h2 with h | h <;> rw [h] <;> nlinarith
        linarith
      have h2 : 64 / Real.sqrt σ ≤ 5 * (15 / Real.sqrt σ) := by
        rw [← mul_div_assoc]; exact div_le_div_of_nonneg_right (by norm_num) hsq.le
      have hq : |β| ≤ 2 ^ q := hβ
      calc |β| / ℓ = |β| * (1 / ℓ) := by ring
        _ ≤ 2 ^ q * (5 * 2 ^ (4 + ⌈lgu σ⌉₊)) :=
            mul_le_mul hq (h1.trans (h2.trans (by linarith))) (by positivity) (by positivity)
        _ ≤ 2 ^ (q + 7 + ⌈lgu σ⌉₊) := by
            have : (5 : ℝ) ≤ 8 := by norm_num
            have e : (2 : ℝ) ^ (q + 7 + ⌈lgu σ⌉₊) = 2 ^ q * (8 * 2 ^ (4 + ⌈lgu σ⌉₊)) := by
              rw [show q + 7 + ⌈lgu σ⌉₊ = q + (3 + (4 + ⌈lgu σ⌉₊)) by omega, pow_add, pow_add]; norm_num
            rw [e]
            apply mul_le_mul_of_nonneg_left _ (by positivity)
            nlinarith [pow_pos (by norm_num : (0 : ℝ) < 2) (4 + ⌈lgu σ⌉₊)]

end ThreeTen
end DirichletDivisor
