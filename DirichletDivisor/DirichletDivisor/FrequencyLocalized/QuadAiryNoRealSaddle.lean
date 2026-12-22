module

public import DirichletDivisor.FrequencyLocalized.QuadAiryNoSaddle

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

open scoped Real

/-- **No real saddle (disc < 0).** If `η4² < 3 c η3` and `c ≠ 0`, then `φ'` has constant sign with
`|φ'| ≥ (3cη3 − η4²)/(3|c|)` everywhere; on any interval where `φ''` has constant sign the integral
of `airyPhaseTerm` is bounded by `2 b^j · 3/(2π lam)`. -/
theorem airy_no_real_saddle_bound (c η4 η3 η0 a b : ℝ) (j : ℕ) (hab : a ≤ b) (ha : 0 ≤ a)
    (hc : c ≠ 0) (hD : η4 ^ 2 < 3 * c * η3)
    (hmono : (∀ x ∈ Set.Icc a b, 0 ≤ 6 * c * x + 2 * η4) ∨
      (∀ x ∈ Set.Icc a b, 6 * c * x + 2 * η4 ≤ 0)) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * b ^ j * (3 / (2 * Real.pi * ((3 * c * η3 - η4 ^ 2) / (3 * |c|)))) := by
  have hD0 : 0 < 3 * c * η3 - η4 ^ 2 := by linarith
  have hcpos : 0 < |c| := abs_pos.2 hc
  have hlam : 0 < (3 * c * η3 - η4 ^ 2) / (3 * |c|) := by positivity
  apply airy_no_saddle_bound_two c η4 η3 η0 a b _ j hab ha hlam _ hmono
  rcases lt_or_gt_of_ne hc with hneg | hpos
  · right
    intro x _
    have habs : |c| = -c := abs_of_neg hneg
    have hden : 3 * c < 0 := mul_neg_of_pos_of_neg (by norm_num : 0 < (3 : ℝ)) hneg
    have htarget : -((3 * c * η3 - η4 ^ 2) / (3 * -c)) =
        (3 * c * η3 - η4 ^ 2) / (3 * c) := by
      rw [show 3 * -c = -(3 * c) by ring]
      field_simp
      <;> ring
    rw [habs, htarget]
    apply (le_div_iff_of_neg hden).2
    nlinarith [sq_nonneg (3 * c * x + η4)]
  · left
    intro x _
    have habs : |c| = c := abs_of_pos hpos
    rw [habs, div_le_iff₀ (by linarith)]
    nlinarith [sq_nonneg (3 * c * x + η4)]

/-- **Whole interval, disc < 0.** Cutting at the inflection point `m = -η4/(3c)` (`a ≤ m ≤ b`) gives
two constant-curvature-sign pieces, each bounded by `airy_no_real_saddle_bound`. -/
theorem airy_no_real_saddle_bound_cut (c η4 η3 η0 a b : ℝ) (j : ℕ) (ha : 0 ≤ a)
    (hc : c ≠ 0) (hD : η4 ^ 2 < 3 * c * η3) (ham : a ≤ -η4 / (3 * c))
    (hmb : -η4 / (3 * c) ≤ b) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * (-η4 / (3 * c)) ^ j * (3 / (2 * Real.pi * ((3 * c * η3 - η4 ^ 2) / (3 * |c|)))) +
      2 * b ^ j * (3 / (2 * Real.pi * ((3 * c * η3 - η4 ^ 2) / (3 * |c|)))) := by
  set m := -η4 / (3 * c) with hm
  have hη : η4 = -(3 * c * m) := by rw [hm]; field_simp
  have hcurv : ∀ x : ℝ, 6 * c * x + 2 * η4 = 6 * c * (x - m) := fun x => by rw [hη]; ring
  have hc1 := hc
  have hcont := airyPhaseTerm_continuous c η4 η3 η0 j
  have hI : ∀ x y : ℝ, IntervalIntegrable (airyPhaseTerm c η4 η3 η0 j) MeasureTheory.volume x y :=
    fun x y => hcont.intervalIntegrable x y
  have hsplit := intervalIntegral.integral_add_adjacent_intervals (hI a m) (hI m b)
  have h1 := airy_no_real_saddle_bound c η4 η3 η0 a m j ham ha hc hD (by
    rcases lt_or_gt_of_ne hc with hn | hp
    · left
      intro x hx
      have hxm : x - m ≤ 0 := sub_nonpos.mpr hx.2
      have hprod : 0 ≤ c * (x - m) :=
        mul_nonneg_of_nonpos_of_nonpos (le_of_lt hn) hxm
      have hsign : 0 ≤ 6 * c * (x - m) := by
        calc
          0 ≤ 6 * (c * (x - m)) :=
            mul_nonneg (by norm_num : 0 ≤ (6 : ℝ)) hprod
          _ = 6 * c * (x - m) := by ring
      rw [hcurv]
      exact hsign
    · right
      intro x hx
      have hxm : x - m ≤ 0 := sub_nonpos.mpr hx.2
      have hprod : c * (x - m) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (le_of_lt hp) hxm
      have hsign : 6 * c * (x - m) ≤ 0 := by
        calc
          6 * c * (x - m) = 6 * (c * (x - m)) := by ring
          _ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos
            (by norm_num : 0 ≤ (6 : ℝ)) hprod
      rw [hcurv]
      exact hsign)
  have h2 := airy_no_real_saddle_bound c η4 η3 η0 m b j hmb (ha.trans ham) hc hD (by
    rcases lt_or_gt_of_ne hc with hn | hp
    · right
      intro x hx
      have hxm : 0 ≤ x - m := sub_nonneg.mpr hx.1
      have hprod : c * (x - m) ≤ 0 :=
        mul_nonpos_of_nonpos_of_nonneg (le_of_lt hn) hxm
      have hsign : 6 * c * (x - m) ≤ 0 := by
        calc
          6 * c * (x - m) = 6 * (c * (x - m)) := by ring
          _ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos
            (by norm_num : 0 ≤ (6 : ℝ)) hprod
      rw [hcurv]
      exact hsign
    · left
      intro x hx
      have hxm : 0 ≤ x - m := sub_nonneg.mpr hx.1
      have hprod : 0 ≤ c * (x - m) :=
        mul_nonneg hp.le hxm
      have hsign : 0 ≤ 6 * c * (x - m) := by
        calc
          0 ≤ 6 * (c * (x - m)) :=
            mul_nonneg (by norm_num : 0 ≤ (6 : ℝ)) hprod
          _ = 6 * c * (x - m) := by ring
      rw [hcurv]
      exact hsign)
  rw [← hsplit]
  exact (norm_add_le _ _).trans (add_le_add h1 h2)

end ThreeTen
end DirichletDivisor
