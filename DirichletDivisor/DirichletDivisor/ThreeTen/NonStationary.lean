module

public import DirichletDivisor.ThreeTen.Oscillatory

set_option linter.style.whitespace false

@[expose] public section

/-!
# The first-derivative test with explicit constants

For a real amplitude `A` and a phase with `F' ≥ κ > 0` on `[a, b]`, one integration by parts
(`osc_ibp_bound` with `q = A / (2πi F')`) gives

  `|∫_a^b A e(F)| ≤ (|A(a)| + |A(b)|)/(2πκ) + (2π)⁻¹ ∫_a^b (|A'|/κ + |A| |F''|/κ²)`

(`nonstationary_bound`).  This disposes of the `kt − nN/t` half of every Poisson row
(`RowSplit.lean`), whose phase derivative `k + nN/t²` is `≥ k ≥ 1`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory

/-- `|A' F₁ − A F₂| / F₁² ≤ |A'|/κ + |A| |F₂|/κ²` when `F₁ ≥ κ > 0`. -/
theorem quot_deriv_bound {A A' F1 F2 κ : ℝ} (hκ : 0 < κ) (hF : κ ≤ F1) :
    |A' * F1 - A * F2| / F1 ^ 2 ≤ |A'| / κ + |A| * |F2| / κ ^ 2 := by
  have hF1 : 0 < F1 := lt_of_lt_of_le hκ hF
  have hsplit : |A' * F1 - A * F2| / F1 ^ 2 ≤ |A'| / F1 + |A| * |F2| / F1 ^ 2 := by
    have h1 : |A' * F1 - A * F2| ≤ |A'| * F1 + |A| * |F2| := by
      calc |A' * F1 - A * F2| = |A' * F1 + -(A * F2)| := by rw [sub_eq_add_neg]
        _ ≤ |A' * F1| + |-(A * F2)| := abs_add_le _ _
        _ = |A'| * F1 + |A| * |F2| := by rw [abs_neg, abs_mul, abs_mul, abs_of_pos hF1]
    have h2 : (|A'| * F1 + |A| * |F2|) / F1 ^ 2 = |A'| / F1 + |A| * |F2| / F1 ^ 2 := by
      have hF0 : F1 ≠ 0 := hF1.ne'
      first
        | (field_simp; ring)
        | field_simp
    calc |A' * F1 - A * F2| / F1 ^ 2 ≤ (|A'| * F1 + |A| * |F2|) / F1 ^ 2 :=
          div_le_div_of_nonneg_right h1 (pow_pos hF1 2).le
      _ = |A'| / F1 + |A| * |F2| / F1 ^ 2 := h2
  refine hsplit.trans (add_le_add ?_ ?_)
  · exact div_le_div_of_nonneg_left (abs_nonneg _) hκ hF
  · exact div_le_div_of_nonneg_left (mul_nonneg (abs_nonneg _) (abs_nonneg _)) (pow_pos hκ 2)
      (pow_le_pow_left₀ hκ.le hF 2)

theorem norm_two_pi_I : ‖(2 * (Real.pi : ℂ) * I)‖ = 2 * Real.pi := by
  rw [norm_mul, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs,
    abs_of_pos Real.pi_pos]
  norm_num

/-- **First-derivative test.** -/
theorem nonstationary_bound (F F1 F2 A A' : ℝ → ℝ) (a b κ : ℝ) (hab : a ≤ b) (hκ : 0 < κ)
    (hF : ∀ x ∈ Set.Icc a b, HasDerivAt F (F1 x) x)
    (hF1 : ∀ x ∈ Set.Icc a b, HasDerivAt F1 (F2 x) x)
    (hA : ∀ x ∈ Set.Icc a b, HasDerivAt A (A' x) x)
    (hF2c : ContinuousOn F2 (Set.Icc a b)) (hA'c : ContinuousOn A' (Set.Icc a b))
    (hlow : ∀ x ∈ Set.Icc a b, κ ≤ F1 x) :
    ‖∫ x in a..b, (A x : ℂ) * eF F x‖
      ≤ (|A a| + |A b|) / (2 * Real.pi * κ)
        + ∫ x in a..b, (|A' x| / κ + |A x| * |F2 x| / κ ^ 2) / (2 * Real.pi) := by
  have hπ : 0 < Real.pi := Real.pi_pos
  have hF1c : ContinuousOn F1 (Set.Icc a b) :=
    fun x hx => (hF1 x hx).continuousAt.continuousWithinAt
  have hAc : ContinuousOn A (Set.Icc a b) :=
    fun x hx => (hA x hx).continuousAt.continuousWithinAt
  have hpos : ∀ x ∈ Set.Icc a b, 0 < F1 x := fun x hx => lt_of_lt_of_le hκ (hlow x hx)
  set c : ℂ := 2 * (Real.pi : ℂ) * I with hcdef
  have hc0 : c ≠ 0 := by
    rw [hcdef]
    have : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast hπ.ne'
    simp [this, Complex.I_ne_zero]
  have hcn : ‖c‖ = 2 * Real.pi := norm_two_pi_I
  have hd : ∀ x ∈ Set.Icc a b, c * (F1 x : ℂ) ≠ 0 := fun x hx =>
    mul_ne_zero hc0 (by exact_mod_cast (hpos x hx).ne')
  -- the IBP data
  let q : ℝ → ℂ := fun x => (A x : ℂ) / (c * (F1 x : ℂ))
  let q' : ℝ → ℂ := fun x =>
    ((A' x : ℂ) * (c * (F1 x : ℂ)) - (A x : ℂ) * (c * (F2 x : ℂ))) / (c * (F1 x : ℂ)) ^ 2
  have hq : ∀ x ∈ Set.Icc a b, HasDerivAt q (q' x) x := fun x hx =>
    (hA x hx).ofReal_comp.div ((hF1 x hx).ofReal_comp.const_mul c) (hd x hx)
  have hq'c : ContinuousOn q' (Set.Icc a b) := by
    have r1 := Complex.continuous_ofReal.comp_continuousOn hA'c
    have r2 := Complex.continuous_ofReal.comp_continuousOn hF1c
    have r3 := Complex.continuous_ofReal.comp_continuousOn hAc
    have r4 := Complex.continuous_ofReal.comp_continuousOn hF2c
    exact ((r1.mul (continuousOn_const.mul r2)).sub (r3.mul (continuousOn_const.mul r4))).div
      ((continuousOn_const.mul r2).pow 2) (fun x hx => pow_ne_zero 2 (hd x hx))
  have heq : ∫ x in a..b, (A x : ℂ) * eF F x
      = ∫ x in a..b, q x * (2 * Real.pi * I * (F1 x : ℂ)) * eF F x := by
    refine intervalIntegral.integral_congr (fun x hx => ?_)
    rw [Set.uIcc_of_le hab] at hx
    show (A x : ℂ) * eF F x = (A x : ℂ) / (c * (F1 x : ℂ)) * (c * (F1 x : ℂ)) * eF F x
    rw [div_mul_cancel₀ _ (hd x hx)]
  rw [heq]
  refine (osc_ibp_bound F F1 q q' a b hab hF hF1c hq hq'c).trans ?_
  -- endpoint terms
  have hqn : ∀ x ∈ Set.Icc a b, ‖q x‖ ≤ |A x| / (2 * Real.pi * κ) := by
    intro x hx
    have hF1x := hpos x hx
    show ‖(A x : ℂ) / (c * (F1 x : ℂ))‖ ≤ |A x| / (2 * Real.pi * κ)
    rw [norm_div, norm_mul, hcn, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs,
      Real.norm_eq_abs, abs_of_pos hF1x]
    exact div_le_div_of_nonneg_left (abs_nonneg _) (mul_pos (mul_pos two_pos hπ) hκ)
      (mul_le_mul_of_nonneg_left (hlow x hx) (mul_pos two_pos hπ).le)
  -- the derivative term
  have hq'n : ∀ x ∈ Set.Icc a b,
      ‖q' x‖ ≤ (|A' x| / κ + |A x| * |F2 x| / κ ^ 2) / (2 * Real.pi) := by
    intro x hx
    have hF1x := hpos x hx
    show ‖((A' x : ℂ) * (c * (F1 x : ℂ)) - (A x : ℂ) * (c * (F2 x : ℂ)))
        / (c * (F1 x : ℂ)) ^ 2‖ ≤ _
    rw [show (A' x : ℂ) * (c * (F1 x : ℂ)) - (A x : ℂ) * (c * (F2 x : ℂ))
        = c * ((A' x * F1 x - A x * F2 x : ℝ) : ℂ) by push_cast; ring,
      norm_div, norm_pow, norm_mul c, norm_mul c, hcn, Complex.norm_real, Complex.norm_real,
      Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos hF1x]
    have hkey := quot_deriv_bound (A := A x) (A' := A' x) (F2 := F2 x) hκ (hlow x hx)
    have he : 2 * Real.pi * |A' x * F1 x - A x * F2 x| / (2 * Real.pi * F1 x) ^ 2
        = (|A' x * F1 x - A x * F2 x| / F1 x ^ 2) / (2 * Real.pi) := by
      have hF0 : F1 x ≠ 0 := hF1x.ne'
      have hp0 : Real.pi ≠ 0 := hπ.ne'
      first
        | (field_simp; ring)
        | field_simp
    rw [he]
    exact div_le_div_of_nonneg_right hkey (mul_pos two_pos hπ).le
  have hint1 : IntervalIntegrable (fun x => ‖q' x‖) volume a b :=
    hq'c.norm.intervalIntegrable_of_Icc hab
  have hint2 : IntervalIntegrable
      (fun x => (|A' x| / κ + |A x| * |F2 x| / κ ^ 2) / (2 * Real.pi)) volume a b := by
    refine ContinuousOn.intervalIntegrable_of_Icc hab ?_
    have a1 := continuous_abs.comp_continuousOn hA'c
    have a2 := continuous_abs.comp_continuousOn hAc
    have a3 := continuous_abs.comp_continuousOn hF2c
    exact ((a1.div_const κ).add ((a2.mul a3).div_const (κ ^ 2))).div_const (2 * Real.pi)
  have hmono := intervalIntegral.integral_mono_on hab hint1 hint2 hq'n
  have hsum : |A a| / (2 * Real.pi * κ) + |A b| / (2 * Real.pi * κ)
      = (|A a| + |A b|) / (2 * Real.pi * κ) := by ring
  have ha : a ∈ Set.Icc a b := ⟨le_rfl, hab⟩
  have hb : b ∈ Set.Icc a b := ⟨hab, le_rfl⟩
  linarith [hqn a ha, hqn b hb]

end ThreeTen
end DirichletDivisor
