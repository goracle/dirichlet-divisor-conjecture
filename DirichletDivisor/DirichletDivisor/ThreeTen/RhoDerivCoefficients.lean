module

public import DirichletDivisor.ThreeTen.RhoCoordinate

set_option linter.style.whitespace false

@[expose] public section

/-!
# Derivative coefficients in the global Morse coordinate

The operator d/dv becomes rhoA(rho) * d/drho, where
rhoA(rho) = rho^2 / (1 + rho^2). The coefficients encode the formal
repeated product-rule expansion for the transformed derivative.

This module establishes the triangular support and diagonal coefficient.
Quantitative two-tail bounds are kept separate from this algebraic layer.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The coefficient of d/d rho in the transformed v-derivative. -/
noncomputable def rhoA (rho : ℝ) : ℝ := rho ^ 2 / (1 + rho ^ 2)

/-- Coefficient multiplying the j-th derivative after m applications. -/
noncomputable def rhoDerivCoeff : ℕ → ℕ → ℝ → ℝ
  | 0, 0, _ => 1
  | 0, _ + 1, _ => 0
  | _ + 1, 0, _ => 0
  | m + 1, j + 1, rho =>
      rhoA rho * deriv (rhoDerivCoeff m (j + 1)) rho +
        rhoA rho * rhoDerivCoeff m j rho

/-- The defining coefficient recurrence. -/
theorem rhoDerivCoeff_succ (m j : ℕ) (rho : ℝ) :
    rhoDerivCoeff (m + 1) (j + 1) rho =
      rhoA rho * deriv (rhoDerivCoeff m (j + 1)) rho +
        rhoA rho * rhoDerivCoeff m j rho := by
  rfl

/-- Every positive row has zero coefficient at derivative order zero. -/
theorem rhoDerivCoeff_pos_zero (m : ℕ) (rho : ℝ) :
    rhoDerivCoeff (m + 1) 0 rho = 0 := by
  rfl

/-- Coefficients above the diagonal vanish. -/
theorem rhoDerivCoeff_eq_zero_of_lt (m j : ℕ) (h : m < j) :
    rhoDerivCoeff m j = 0 := by
  induction m generalizing j with
  | zero =>
      cases j with
      | zero => omega
      | succ j =>
          funext rho
          rfl
  | succ m ih =>
      cases j with
      | zero => omega
      | succ j =>
          have h1 : m < j + 1 := by omega
          have h2 : m < j := by omega
          funext rho
          change rhoA rho * deriv (rhoDerivCoeff m (j + 1)) rho +
            rhoA rho * rhoDerivCoeff m j rho = 0
          rw [ih (j + 1) h1, ih j h2]
          simp

/-- The diagonal coefficient is exactly rhoA^m. -/
theorem rhoDerivCoeff_diag (m : ℕ) (rho : ℝ) :
    rhoDerivCoeff m m rho = rhoA rho ^ m := by
  induction m with
  | zero =>
      simp [rhoDerivCoeff]
  | succ m ih =>
      rw [rhoDerivCoeff_succ]
      have hz : rhoDerivCoeff m (m + 1) = 0 :=
        rhoDerivCoeff_eq_zero_of_lt m (m + 1) (by omega)
      rw [hz]
      simp only [deriv_zero]
      rw [ih]
      rw [pow_succ]
      change rhoA rho * (0 : ℝ) + rhoA rho * rhoA rho ^ m =
        rhoA rho ^ m * rhoA rho
      rw [mul_zero, zero_add]
      exact mul_comm (rhoA rho) (rhoA rho ^ m)

end ThreeTen
end DirichletDivisor