module

public import DirichletDivisor.FrequencyLocalized.QuadOuterThreePiece

@[expose] public section

set_option linter.style.whitespace false

/-!
# Choosing the split points from the linear form `α - θy`

Taking `g₁ = g₂ = g`, the middle piece is `|α - θy| < g`, i.e. `y ∈ [(α-g)/θ, (α+g)/θ]`
(`θ > 0`) or `[(α+g)/θ, (α-g)/θ]` (`θ < 0`), of length `2g/|θ|`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadOuter_linear_split_posθ (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : 0 < θ) (g a d : ℝ) (hg : 0 < g) (ha : 0 ≤ a)
    (hab : a ≤ (α - g) / θ) (hbd : (α + g) / θ ≤ d) (hdK : d ≤ K) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..(α - g) / θ,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) *
          ((α - g) / θ - a) +
        K ^ j * (1 / (2 * Real.pi * g)) * ((α - g) / θ - a)) +
      K ^ j * (4 / Real.sqrt β) * ((α + g) / θ - (α - g) / θ) +
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) *
          (d - (α + g) / θ) +
        K ^ j * (1 / (2 * Real.pi * g)) * (d - (α + g) / θ)) := by
  have hmid : (α - g) / θ ≤ (α + g) / θ :=
    div_le_div_of_nonneg_right (by linarith) hθ.le
  refine quadOuter_three_piece_rev α β θ c K j hβ hK a ((α - g) / θ) ((α + g) / θ) d g g
    ha hab hmid hbd hdK hg hg ?_ ?_
  · intro y hy
    rw [Set.uIcc_of_le hab] at hy
    nlinarith [hy.2, (le_div_iff₀ hθ).mp hy.2]
  · intro y hy
    rw [Set.uIcc_of_le hbd] at hy
    nlinarith [hy.1, (div_le_iff₀ hθ).mp hy.1]

theorem quadOuter_linear_split_negθ (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : θ < 0) (g a d : ℝ) (hg : 0 < g) (ha : 0 ≤ a)
    (hab : a ≤ (α + g) / θ) (hbd : (α - g) / θ ≤ d) (hdK : d ≤ K) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in (α - g) / θ..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) *
          ((α + g) / θ - a) +
        K ^ j * (1 / (2 * Real.pi * g)) * ((α + g) / θ - a)) +
      K ^ j * (4 / Real.sqrt β) * ((α - g) / θ - (α + g) / θ) +
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) *
          (d - (α - g) / θ) +
        K ^ j * (1 / (2 * Real.pi * g)) * (d - (α - g) / θ)) := by
  have hmid : (α + g) / θ ≤ (α - g) / θ :=
    div_le_div_of_nonpos_of_le hθ.le (by linarith)
  refine quadOuter_three_piece α β θ c K j hβ hK a ((α + g) / θ) ((α - g) / θ) d g g
    ha hab hmid hbd hdK hg hg ?_ ?_
  · intro y hy
    rw [Set.uIcc_of_le hab] at hy
    nlinarith [hy.2, (le_div_iff_of_neg hθ).mp hy.2]
  · intro y hy
    rw [Set.uIcc_of_le hbd] at hy
    nlinarith [hy.1, (div_le_iff_of_neg hθ).mp hy.1]

end ThreeTen
end DirichletDivisor
