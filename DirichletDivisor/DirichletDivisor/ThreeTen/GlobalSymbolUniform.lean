module

public import DirichletDivisor.ThreeTen.GlobalSymbolRho
public import DirichletDivisor.ThreeTen.RhoDerivLarge

set_option linter.style.whitespace false

@[expose] public section

/-!
# Uniform constants for the finite order-16 global-symbol sum

The rho-chain formula at order 16 contains only 17 terms. This module
chooses one constant for each of the three families of estimates used in
that finite sum: the small-rho coefficient bound, the large-rho
off-diagonal coefficient bound, and the rho-symbol derivative bound.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- One constant controls every small-rho coefficient in row 16. -/
theorem exists_uniform_rhoDerivCoeff_small_16 :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ j ≤ 16, ∀ ρ ∈ Set.Icc (0 : ℝ) 1,
        |rhoDerivCoeff 16 j ρ| ≤ C * ρ ^ (16 + j) := by
  obtain ⟨C, hC, hQ⟩ := exists_uniform
    (fun j C => ∀ ρ ∈ Set.Icc (0 : ℝ) 1,
      |rhoDerivCoeff 16 j ρ| ≤ C * ρ ^ (16 + j))
    (fun j C C' hCC' hQ ρ hρ =>
      (hQ ρ hρ).trans
        (mul_le_mul_of_nonneg_right hCC' (pow_nonneg hρ.1 _)))
    (fun j => rhoDerivCoeff_small 16 j) 16
  exact ⟨C, hC, fun j hj ρ hρ => hQ j hj ρ hρ⟩

/-- One constant controls every large-rho off-diagonal coefficient in
row 16. The diagonal is handled separately by rhoDerivCoeff_diag_le_one. -/
theorem exists_uniform_rhoDerivCoeff_large_off_16 :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ j ≤ 16, j < 16 → ∀ ρ : ℝ, 1 ≤ ρ →
        |rhoDerivCoeff 16 j ρ| ≤ C / ρ ^ (16 - j + 2) := by
  obtain ⟨C, hC, hQ⟩ := exists_uniform
    (fun j C => j < 16 → ∀ ρ : ℝ, 1 ≤ ρ →
      |rhoDerivCoeff 16 j ρ| ≤ C / ρ ^ (16 - j + 2))
    (fun j C C' hCC' hQ hj ρ hρ =>
      (hQ hj ρ hρ).trans
        (div_le_div_of_nonneg_right hCC' (by positivity)))
    (fun j => by
      by_cases hj : j < 16
      · obtain ⟨C, hC, hbound⟩ := rhoDerivCoeff_large_off 16 j hj
        exact ⟨C, hC, fun _ => hbound⟩
      · exact ⟨0, le_rfl, fun hj' => (hj hj').elim⟩)
    16
  exact ⟨C, hC, fun j hj hjlt ρ hρ => hQ j hj hjlt ρ hρ⟩

/-- One constant controls all rho-coordinate symbol derivatives through
order 16, uniformly for R >= 16 and alpha >= 0. -/
theorem exists_uniform_symG_derivatives_16 :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ j ≤ 16, ∀ (R : ℕ) (α ρ : ℝ),
        1 ≤ R → j ≤ R → 0 ≤ α → 0 < ρ →
        |iteratedDeriv j (symG α R) ρ| ≤
          C * (R : ℝ) ^ j * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j) := by
  obtain ⟨C, hC, hQ⟩ := exists_uniform
    (fun j C => ∀ (R : ℕ) (α ρ : ℝ),
      1 ≤ R → j ≤ R → 0 ≤ α → 0 < ρ →
        |iteratedDeriv j (symG α R) ρ| ≤
          C * (R : ℝ) ^ j * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j))
    (fun j C C' hCC' hQ R α ρ hR hjR hα hρ =>
      have hCR : C * (R : ℝ) ^ j ≤ C' * (R : ℝ) ^ j :=
        mul_le_mul_of_nonneg_right hCC' (by positivity)
      have hscale :
          C * (R : ℝ) ^ j * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j) ≤
            C' * (R : ℝ) ^ j * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j) :=
        mul_le_mul_of_nonneg_right hCR (by positivity)
      (hQ R α ρ hR hjR hα hρ).trans hscale)
    abs_iteratedDeriv_symG_le 16
  exact ⟨C, hC, fun j hj R α ρ hR hjR hα hρ =>
    hQ j hj R α ρ hR hjR hα hρ⟩

end ThreeTen
end DirichletDivisor
