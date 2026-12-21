module

public import DirichletDivisor.FrequencyLocalized.QuadOuterNegAssemble

@[expose] public section

set_option linter.style.whitespace false

/-!
# Trivial bound on an outer piece (window-end / stationary regime)

On any piece `[a,b] ⊂ [0,K]`, `‖∫ y^j e(cy³) V(α-θy,β) dy‖ ≤ K^j (4/√β)(b-a)`.
This handles pieces too short or too close to the stationary point for the leading-term
replacement, at the cost of the uniform van der Corput bound `4/√β`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadOuter_trivial_piece_le (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) :
    ‖∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β‖ ≤
      K ^ j * (4 / Real.sqrt β) * (b - a) := by
  have hB : ∀ y ∈ Set.uIoc a b,
      ‖(((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β‖ ≤ K ^ j * (4 / Real.sqrt β) := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    have hy0 : 0 ≤ y := ha.trans hy.1.le
    have hyK : y ≤ K := hy.2.trans hbK
    rw [norm_mul]
    have h1 : ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))‖ ≤ K ^ j := by
      rw [norm_mul, quadOuter_cubic_phase_norm, mul_one, norm_pow, Complex.norm_real,
        Real.norm_eq_abs, abs_of_nonneg hy0]
      exact pow_le_pow_left₀ hy0 hyK j
    exact mul_le_mul h1 (quadHalfLineValue_norm_le _ β hβ) (norm_nonneg _) (pow_nonneg hK j)
  have := intervalIntegral.norm_integral_le_of_norm_le_const hB
  rw [abs_of_nonneg (sub_nonneg.mpr hab)] at this
  calc _ ≤ _ := this
    _ = _ := by ring

end ThreeTen
end DirichletDivisor
