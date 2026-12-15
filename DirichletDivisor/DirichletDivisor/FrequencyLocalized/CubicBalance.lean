module
public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # Cubic reciprocal split and the 3/10 exponent balance

Exact algebra only.  The cubic evaluator's cost model (precomputation `~ (1+Q₃)⁴`, polylog
queries) is a hypothesis of the architecture, not proved here. -/

/-- Exact cubic expansion of the reciprocal phase on a block `B + K t`:
the quartic term is the only remainder. -/
theorem reciprocalPhase_cubic_split (h N B K t : ℝ)
    (hB : B ≠ 0) (hBK : B + K * t ≠ 0) :
    h * N / (B + K * t) =
      h * N / B - (h * N * K / B ^ 2) * t + (h * N * K ^ 2 / B ^ 3) * t ^ 2
        - (h * N * K ^ 3 / B ^ 4) * t ^ 3
        + h * N * K ^ 4 * t ^ 4 / (B ^ 4 * (B + K * t)) := by
  field_simp [hB, hBK]
  ring

/-- Rounded form: integer keys `q₁ q₂ q₃`, everything else explicit in the residual. -/
theorem reciprocalPhase_cubic_rounded_split (h N B K t : ℝ) (q₁ q₂ q₃ : ℤ)
    (hB : B ≠ 0) (hBK : B + K * t ≠ 0) :
    h * N / (B + K * t) =
      h * N / B + (q₁ : ℝ) * t + (q₂ : ℝ) * t ^ 2 + (q₃ : ℝ) * t ^ 3 +
        ((-h * N * K / B ^ 2 - (q₁ : ℝ)) * t
          + (h * N * K ^ 2 / B ^ 3 - (q₂ : ℝ)) * t ^ 2
          + (-(h * N * K ^ 3 / B ^ 4) - (q₃ : ℝ)) * t ^ 3
          + h * N * K ^ 4 * t ^ 4 / (B ^ 4 * (B + K * t))) := by
  rw [reciprocalPhase_cubic_split h N B K t hB hBK]
  ring

/-- Exponent bookkeeping at the cubic optimum.  With `H = N^η`, `R = N^r` (block length
`K = X/R`), `X₀ = N^x`, `Y = N^y`, at `η = 1/15, r = 7/30, x = 3/10, y = 11/30`: the four costs
all equal `3/10`, the quartic remainder exponent is `-1/6`, the cubic coefficient range `Q₃`
(at `X = X₀`, `h = H`) has exponent `1/15 ≤ x - r` (the block length), and the precomputation
`Q₃⁴` has exponent `4/15 < 3/10`. -/
theorem cubic_balance_exponents :
    ((1 / 15 : ℚ) + 7 / 30 = 3 / 10) ∧ ((11 / 30 : ℚ) - 1 / 15 = 3 / 10)
      ∧ ((2 / 3 : ℚ) - 11 / 30 = 3 / 10)
      ∧ ((1 / 15 : ℚ) + 1 - 3 / 10 - 4 * (7 / 30) = -1 / 6)
      ∧ ((1 / 15 : ℚ) + 1 - 3 / 10 - 3 * (7 / 30) = 1 / 15)
      ∧ ((1 / 15 : ℚ) + 1 - 3 / 10 - 3 * (7 / 30) ≤ 3 / 10 - 7 / 30)
      ∧ (4 * (1 / 15 : ℚ) = 4 / 15) ∧ ((4 : ℚ) / 15 < 3 / 10) := by
  norm_num

end ThreeTen
end DirichletDivisor
