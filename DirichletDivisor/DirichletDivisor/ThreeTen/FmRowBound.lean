module

public import DirichletDivisor.ThreeTen.NonStationary

set_option linter.style.whitespace false

@[expose] public section

/-!
# The non-stationary half of a Poisson row

For the phase `FmR c k t = k t − c/t` (`c = nN ≥ 0`, `k ≥ 1`) on `[m, Y]` with `m > 0`:
`F' = k + c/t² ≥ k`, `F'' = −2c/t³`, and `nonstationary_bound` gives, for any amplitude with
`|A| ≤ B` and `|A'| ≤ D` there,

  `|∫_m^Y A e(kt − c/t)| ≤ 2B/(2πk) + (Y − m)(D/k + B · 2c/(m³k²))/(2π)`   (`fm_row_bound`).
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory

/-- The non-stationary phase `k t − c/t` (same as `RowSplit.FmR`, kept local to this
module). -/
noncomputable def phaseM (c k t : ℝ) : ℝ := k * t - c / t

theorem hasDerivAt_phaseM (c k : ℝ) {t : ℝ} (ht : t ≠ 0) :
    HasDerivAt (phaseM c k) (k + c / t ^ 2) t := by
  have h1 : HasDerivAt (fun y : ℝ => k * y) k t := by
    simpa using (hasDerivAt_id t).const_mul k
  have h2 : HasDerivAt (fun y : ℝ => c / y) (-c / t ^ 2) t := by
    have e1 : (fun y : ℝ => c / y) = fun y : ℝ => c * y⁻¹ := by
      funext y
      rw [div_eq_mul_inv]
    rw [e1, show -c / t ^ 2 = c * -(t ^ 2)⁻¹ by ring]
    exact (hasDerivAt_inv ht).const_mul c
  rw [show k + c / t ^ 2 = k - -c / t ^ 2 by ring]
  exact h1.sub h2

theorem hasDerivAt_phaseM1 (c k : ℝ) {t : ℝ} (ht : t ≠ 0) :
    HasDerivAt (fun y : ℝ => k + c / y ^ 2) (-2 * c / t ^ 3) t := by
  have h3 := (((hasDerivAt_pow 2 t).fun_inv (pow_ne_zero 2 ht)).const_mul c).const_add k
  have e2 : (fun y : ℝ => k + c / y ^ 2) = fun y : ℝ => k + c * (y ^ 2)⁻¹ := by
    funext y
    rw [div_eq_mul_inv]
  have e3 : -2 * c / t ^ 3 = c * (-(((2 : ℕ) : ℝ) * t ^ (2 - 1)) / (t ^ 2) ^ 2) := by
    first
      | (norm_num; field_simp; ring)
      | (field_simp; ring)
      | (norm_num; field_simp)
      | field_simp
  rw [e2, e3]
  exact h3

/-- **The non-stationary row bound.** -/
theorem fm_row_bound (A A' : ℝ → ℝ) (c k m Y B D : ℝ) (hc : 0 ≤ c) (hk : 0 < k)
    (hm : 0 < m) (hmY : m ≤ Y)
    (hA : ∀ t ∈ Set.Icc m Y, HasDerivAt A (A' t) t) (hA'c : ContinuousOn A' (Set.Icc m Y))
    (hAb : ∀ t ∈ Set.Icc m Y, |A t| ≤ B) (hA'b : ∀ t ∈ Set.Icc m Y, |A' t| ≤ D) :
    ‖∫ t in m..Y, (A t : ℂ) * eF (phaseM c k) t‖
      ≤ 2 * B / (2 * Real.pi * k)
        + (Y - m) * ((D / k + B * (2 * c / m ^ 3) / k ^ 2) / (2 * Real.pi)) := by
  have hπ : 0 < Real.pi := Real.pi_pos
  have h2π : 0 < 2 * Real.pi := mul_pos two_pos hπ
  have hpos : ∀ t ∈ Set.Icc m Y, 0 < t := fun t ht => lt_of_lt_of_le hm ht.1
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hAb m ⟨le_rfl, hmY⟩)
  have hF2c : ContinuousOn (fun t : ℝ => -2 * c / t ^ 3) (Set.Icc m Y) :=
    continuousOn_const.div (continuousOn_id.pow 3)
      (fun t ht => pow_ne_zero 3 (hpos t ht).ne')
  have hAc : ContinuousOn A (Set.Icc m Y) :=
    fun t ht => (hA t ht).continuousAt.continuousWithinAt
  have hns := nonstationary_bound (phaseM c k) (fun t => k + c / t ^ 2)
    (fun t => -2 * c / t ^ 3) A A' m Y k hmY hk
    (fun t ht => hasDerivAt_phaseM c k (hpos t ht).ne')
    (fun t ht => hasDerivAt_phaseM1 c k (hpos t ht).ne')
    hA hF2c hA'c
    (fun t ht => by
      have : 0 ≤ c / t ^ 2 := div_nonneg hc (pow_pos (hpos t ht) 2).le
      show k ≤ k + c / t ^ 2
      linarith)
  refine hns.trans (add_le_add ?_ ?_)
  · exact div_le_div_of_nonneg_right
      (by linarith [hAb m ⟨le_rfl, hmY⟩, hAb Y ⟨hmY, le_rfl⟩]) (mul_pos h2π hk).le
  · have hint1 : IntervalIntegrable
        (fun t => (|A' t| / k + |A t| * |(-2 * c / t ^ 3)| / k ^ 2) / (2 * Real.pi))
        volume m Y := by
      refine ContinuousOn.intervalIntegrable_of_Icc hmY ?_
      have a1 := continuous_abs.comp_continuousOn hA'c
      have a2 := continuous_abs.comp_continuousOn hAc
      have a3 := continuous_abs.comp_continuousOn hF2c
      exact ((a1.div_const k).add ((a2.mul a3).div_const (k ^ 2))).div_const (2 * Real.pi)
    have hpt : ∀ t ∈ Set.Icc m Y,
        (|A' t| / k + |A t| * |(-2 * c / t ^ 3)| / k ^ 2) / (2 * Real.pi)
          ≤ (D / k + B * (2 * c / m ^ 3) / k ^ 2) / (2 * Real.pi) := by
      intro t ht
      have htp := hpos t ht
      have hF2 : |(-2 * c / t ^ 3)| ≤ 2 * c / m ^ 3 := by
        rw [abs_div, abs_of_pos (pow_pos htp 3), abs_mul, abs_neg, abs_two, abs_of_nonneg hc]
        exact div_le_div_of_nonneg_left (mul_nonneg zero_le_two hc) (pow_pos hm 3)
          (pow_le_pow_left₀ hm.le ht.1 3)
      refine div_le_div_of_nonneg_right (add_le_add ?_ ?_) h2π.le
      · exact div_le_div_of_nonneg_right (hA'b t ht) hk.le
      · exact div_le_div_of_nonneg_right
          (mul_le_mul (hAb t ht) hF2 (abs_nonneg _) hB0) (sq_nonneg k)
    calc ∫ t in m..Y, (|A' t| / k + |A t| * |(-2 * c / t ^ 3)| / k ^ 2) / (2 * Real.pi)
        ≤ ∫ _t in m..Y, (D / k + B * (2 * c / m ^ 3) / k ^ 2) / (2 * Real.pi) :=
          intervalIntegral.integral_mono_on hmY hint1 intervalIntegrable_const hpt
      _ = (Y - m) * ((D / k + B * (2 * c / m ^ 3) / k ^ 2) / (2 * Real.pi)) := by
          rw [intervalIntegral.integral_const, smul_eq_mul]

end ThreeTen
end DirichletDivisor
