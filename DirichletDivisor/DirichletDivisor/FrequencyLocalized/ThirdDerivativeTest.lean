module

public import DirichletDivisor.FrequencyLocalized.SecondDerivativeTest

@[expose] public section

set_option linter.style.whitespace false

/-!
# Third-derivative (van der Corput) test for cubic phases

For `φ(y) = c y³ + d y² + e y` with `c > 0` on `[a,b] ⊂ [0,∞)`, `φ'' = 6c(y - z)` vanishes at
`z`.  Cut out a window `|y - z| < δ` (bounded trivially by `2δ W`, `W = (b/K₁)^j`); outside it
`|φ''| ≥ 6cδ` and `cubic_vdc_second` / `cubic_vdc_second_neg` apply.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem cubic_vdc_window (c d e : ℝ) (a b z δ K1 : ℝ) (j : ℕ)
    (hab : a ≤ b) (ha : 0 ≤ a) (hc : 0 < c) (hδ : 0 < δ) (hK1 : 0 < K1)
    (hz : 6 * c * z + 2 * d = 0) :
    ‖∫ x in a..b, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x‖ ≤
      2 * δ * (b / K1) ^ j + 8 * (b / K1) ^ j / Real.sqrt (6 * c * δ) := by
  set W : ℝ := (b / K1) ^ j with hW
  have hμ : 0 < 6 * c * δ := by positivity
  have hsq : 0 < Real.sqrt (6 * c * δ) := Real.sqrt_pos.mpr hμ
  have hW0 : 0 ≤ W := by
    have : 0 ≤ b / K1 := div_nonneg (ha.trans hab) hK1.le
    positivity
  have hWle : ∀ y, 0 ≤ y → y ≤ b → (y / K1) ^ j ≤ W := fun y hy0 hyb =>
    pow_le_pow_left₀ (div_nonneg hy0 hK1.le) (div_le_div_of_nonneg_right hyb hK1.le) j
  have hEc : Continuous (vdcE (fun y : ℝ => c * y ^ 3 + d * y ^ 2 + e * y)) := by
    unfold vdcE
    first | fun_prop | exact Complex.continuous_exp.comp (by fun_prop)
  have hcont : Continuous (fun x : ℝ =>
      (((x / K1) ^ j : ℝ) : ℂ) * vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x) :=
    (Complex.continuous_ofReal.comp (by fun_prop)).mul hEc
  have hI : ∀ u v : ℝ, IntervalIntegrable (fun x : ℝ =>
      (((x / K1) ^ j : ℝ) : ℂ) * vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x)
      MeasureTheory.volume u v := fun u v => hcont.intervalIntegrable u v
  set p1 : ℝ := max a (min b (z - δ)) with hp1
  set p2 : ℝ := min b (max a (z + δ)) with hp2
  have hap1 : a ≤ p1 := le_max_left _ _
  have hp1p2 : p1 ≤ p2 := by
    simp only [hp1, hp2, min_def, max_def]
    split_ifs <;> linarith
  have hp2b : p2 ≤ b := min_le_left _ _
  have hp1b : p1 ≤ b := hp1p2.trans hp2b
  have hlen : p2 - p1 ≤ 2 * δ := by
    simp only [hp1, hp2, min_def, max_def]
    split_ifs <;> linarith
  have hsplit : ∫ x in a..b, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x =
      (∫ x in a..p1, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x) +
      (∫ x in p1..p2, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x) +
      (∫ x in p2..b, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x) := by
    rw [intervalIntegral.integral_add_adjacent_intervals (hI a p1) (hI p1 p2),
      intervalIntegral.integral_add_adjacent_intervals (hI a p2) (hI p2 b)]
  have hL : ‖∫ x in a..p1, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x‖ ≤
      4 * W / Real.sqrt (6 * c * δ) := by
    rcases le_or_gt p1 a with h | h
    · have : p1 = a := le_antisymm h hap1
      rw [this, intervalIntegral.integral_same, norm_zero]
      positivity
    · have hm : p1 = min b (z - δ) := by
        have h' : a < max a (min b (z - δ)) := h
        rcases le_total a (min b (z - δ)) with h2 | h2
        · exact max_eq_right h2
        · rw [max_eq_left h2] at h'
          exact absurd h' (lt_irrefl _)
      have hx1 : p1 ≤ z - δ := hm ▸ min_le_right _ _
      have := cubic_vdc_second_neg c d e a p1 (6 * c * δ) K1 j hap1 ha hμ hK1
        (fun x hx => by
          have : x ≤ z - δ := hx.2.trans hx1
          nlinarith [mul_nonneg hc.le (sub_nonneg.mpr this)])
      refine this.trans ?_
      have := hWle p1 (ha.trans hap1) hp1b
      exact div_le_div_of_nonneg_right (by linarith) hsq.le
  have hR : ‖∫ x in p2..b, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x‖ ≤
      4 * W / Real.sqrt (6 * c * δ) := by
    rcases le_or_gt b p2 with h | h
    · have : p2 = b := le_antisymm hp2b h
      rw [this, intervalIntegral.integral_same, norm_zero]
      positivity
    · have hm : p2 = max a (z + δ) := by
        have h' : min b (max a (z + δ)) < b := h
        rcases le_total b (max a (z + δ)) with h2 | h2
        · rw [min_eq_left h2] at h'
          exact absurd h' (lt_irrefl _)
        · exact min_eq_right h2
      have hx2 : z + δ ≤ p2 := hm ▸ le_max_right _ _
      have hap2 : 0 ≤ p2 := (ha.trans hap1).trans hp1p2
      have := cubic_vdc_second c d e p2 b (6 * c * δ) K1 j hp2b hap2 hμ hK1
        (fun x hx => by
          have : z + δ ≤ x := hx2.trans hx.1
          nlinarith [mul_nonneg hc.le (sub_nonneg.mpr this)])
      refine this.trans ?_
      exact le_of_eq (by rw [hW])
  have hM : ‖∫ x in p1..p2, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x‖ ≤ 2 * δ * W := by
    have h1 := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := p1) (b := p2)
      (f := fun x : ℝ => (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x) (C := W)
      (fun x hx => by
        rw [Set.uIoc_of_le hp1p2] at hx
        have hx0 : 0 ≤ x := (ha.trans hap1).trans hx.1.le
        have hxb : x ≤ b := hx.2.trans hp2b
        rw [norm_mul, Complex.norm_real, vdcE_norm, mul_one,
          Real.norm_of_nonneg (by positivity)]
        exact hWle x hx0 hxb)
    refine h1.trans ?_
    rw [abs_of_nonneg (by linarith)]
    nlinarith
  rw [hsplit]
  have h3 := norm_add_le (∫ x in a..p1, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x)
      (∫ x in p1..p2, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x)
  have h4 := norm_add_le ((∫ x in a..p1, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x) +
      (∫ x in p1..p2, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x))
      (∫ x in p2..b, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x)
  have h5 : 4 * W / Real.sqrt (6 * c * δ) + 4 * W / Real.sqrt (6 * c * δ) =
      8 * W / Real.sqrt (6 * c * δ) := by ring
  linarith

end ThreeTen
end DirichletDivisor
