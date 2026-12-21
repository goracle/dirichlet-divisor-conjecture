module

public import DirichletDivisor.FrequencyLocalized.QuadOuterLeadingPos

@[expose] public section

set_option linter.style.whitespace false

/-!
# Trivial bound for the smooth `1/(2πi(α-θy))` term on an outer piece

After leading-term replacement the remaining non-Airy summand is
`F(y) / (2πi(α-θy))` with `F(y) = y^j e(c y³)`.  On a piece where `|α-θy| ≥ g > 0`
and `‖F‖ ≤ M`, its integral is at most `M (b-a) / (2π g)`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadOuter_smooth_term_norm_le (α θ g y : ℝ) (hg : 0 < g)
    (hgap : g ≤ |α - θ * y|) :
    ‖1 / (2 * (Real.pi : ℂ) * Complex.I * (((α - θ * y : ℝ)) : ℂ))‖ ≤
      1 / (2 * Real.pi * g) := by
  have hπ : 0 < Real.pi := Real.pi_pos
  have h2 : ‖(2 : ℂ)‖ = 2 := by simp
  have hπn : ‖(Real.pi : ℂ)‖ = Real.pi := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_of_pos hπ]
  have ha : ‖(((α - θ * y : ℝ)) : ℂ)‖ = |α - θ * y| := by
    rw [Complex.norm_real, Real.norm_eq_abs]
  rw [norm_div, norm_one, norm_mul, norm_mul, norm_mul, Complex.norm_I, h2, hπn, ha, mul_one]
  have hpos : 0 < 2 * Real.pi * g := by positivity
  rw [div_le_div_iff₀ (by positivity) hpos]
  nlinarith [mul_le_mul_of_nonneg_left hgap (by positivity : (0:ℝ) ≤ 2 * Real.pi)]

theorem quadOuter_smooth_integral_le (α θ g M : ℝ) (F : ℝ → ℂ) (a b : ℝ) (hab : a ≤ b)
    (hg : 0 < g) (hM : 0 ≤ M)
    (hgap : ∀ y ∈ Set.uIcc a b, g ≤ |α - θ * y|)
    (hF : ∀ y ∈ Set.uIcc a b, ‖F y‖ ≤ M) :
    ‖∫ y in a..b, F y *
        (1 / (2 * (Real.pi : ℂ) * Complex.I * (((α - θ * y : ℝ)) : ℂ)))‖ ≤
      M * (1 / (2 * Real.pi * g)) * (b - a) := by
  have hpt : ∀ y ∈ Set.uIoc a b,
      ‖F y * (1 / (2 * (Real.pi : ℂ) * Complex.I * (((α - θ * y : ℝ)) : ℂ)))‖ ≤
        M * (1 / (2 * Real.pi * g)) := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    have hyU : y ∈ Set.uIcc a b := by
      rw [Set.uIcc_of_le hab]; exact ⟨hy.1.le, hy.2⟩
    rw [norm_mul]
    exact mul_le_mul (hF y hyU) (quadOuter_smooth_term_norm_le α θ g y hg (hgap y hyU))
      (norm_nonneg _) hM
  have := intervalIntegral.norm_integral_le_of_norm_le_const hpt
  rw [abs_of_nonneg (by linarith)] at this
  linarith [this]

end ThreeTen
end DirichletDivisor
