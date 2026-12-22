module

public import DirichletDivisor.FrequencyLocalized.QuadOuterLinearSplit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Clean error budget for the linear three-piece split

The two side pieces each have length at most `K`, and the middle piece has length
`2g/|θ|`.  Hence the total error is at most
`2 K^j rate(β,g) K + K^j (4/√β) (2g/|θ|)` with
`rate(β,g) = 2(4πβ)⁻² / (g/2β)³ + 1/(2πg)`.
The first term decreases in `g` (like `g⁻¹`), the second increases linearly, which is the
tuning problem for `g`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Per-unit-length error rate on a side piece where `|α - θ y| ≥ g`. -/
noncomputable def quadOuterSideRate (β g : ℝ) : ℝ :=
  2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 + 1 / (2 * Real.pi * g)

theorem quadOuterSideRate_nonneg (β g : ℝ) (hβ : 0 < β) (hg : 0 < g) :
    0 ≤ quadOuterSideRate β g := by
  unfold quadOuterSideRate
  positivity

theorem quadOuter_linear_split_posθ_budget (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β)
    (hK : 0 ≤ K) (hθ : 0 < θ) (g a d : ℝ) (hg : 0 < g) (ha : 0 ≤ a)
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
      2 * (K ^ j * quadOuterSideRate β g) * K +
        K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) := by
  refine (quadOuter_linear_split_posθ α β θ c K j hβ hK hθ g a d hg ha hab hbd hdK).trans ?_
  have hmid : (α + g) / θ - (α - g) / θ = 2 * g / |θ| := by
    rw [abs_of_pos hθ]
    field_simp
    ring
  have hmid0 : (α - g) / θ ≤ (α + g) / θ :=
    div_le_div_of_nonneg_right (by linarith) hθ.le
  have hx1 : (α - g) / θ - a ≤ K := by linarith
  have hx2 : d - (α + g) / θ ≤ K := by linarith
  have hR : 0 ≤ K ^ j * quadOuterSideRate β g :=
    mul_nonneg (pow_nonneg hK j) (quadOuterSideRate_nonneg β g hβ hg)
  have h1 := mul_le_mul_of_nonneg_left hx1 hR
  have h2 := mul_le_mul_of_nonneg_left hx2 hR
  rw [hmid]
  unfold quadOuterSideRate at h1 h2 hR ⊢
  linarith [h1, h2]

theorem quadOuter_linear_split_negθ_budget (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β)
    (hK : 0 ≤ K) (hθ : θ < 0) (g a d : ℝ) (hg : 0 < g) (ha : 0 ≤ a)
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
      2 * (K ^ j * quadOuterSideRate β g) * K +
        K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) := by
  refine (quadOuter_linear_split_negθ α β θ c K j hβ hK hθ g a d hg ha hab hbd hdK).trans ?_
  have hmid : (α - g) / θ - (α + g) / θ = 2 * g / |θ| := by
    rw [abs_of_neg hθ]
    field_simp
    ring
  have hmid0 : (α + g) / θ ≤ (α - g) / θ :=
    div_le_div_of_nonpos_of_le hθ.le (by linarith)
  have hx1 : (α + g) / θ - a ≤ K := by linarith
  have hx2 : d - (α - g) / θ ≤ K := by linarith
  have hR : 0 ≤ K ^ j * quadOuterSideRate β g :=
    mul_nonneg (pow_nonneg hK j) (quadOuterSideRate_nonneg β g hβ hg)
  have h1 := mul_le_mul_of_nonneg_left hx1 hR
  have h2 := mul_le_mul_of_nonneg_left hx2 hR
  rw [hmid]
  unfold quadOuterSideRate at h1 h2 hR ⊢
  linarith [h1, h2]

end ThreeTen
end DirichletDivisor
