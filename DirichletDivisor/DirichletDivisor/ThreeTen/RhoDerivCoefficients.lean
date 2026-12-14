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
def rhoA (rho : R) : R := rho ^ 2 / (1 + rho ^ 2)

/-- Coefficient multiplying the j-th derivative after m applications. -/
noncomputable def rhoDerivCoeff : Nat -> Nat -> R -> R
  | 0, 0, _ => 1
  | 0, _ + 1, _ => 0
  | _ + 1, 0, _ => 0
  | m + 1, j + 1, rho =>
      rhoA rho * deriv (rhoDerivCoeff m (j + 1)) rho +
        rhoA rho * rhoDerivCoeff m j rho

/-- The defining coefficient recurrence. -/
theorem rhoDerivCoeff_succ (m j : Nat) (rho : R) :
    rhoDerivCoeff (m + 1) (j + 1) rho =
      rhoA rho * deriv (rhoDerivCoeff m (j + 1)) rho +
        rhoA rho * rhoDerivCoeff m j rho := by
  rfl

/-- Every positive row has zero coefficient at derivative order zero. -/
theorem rhoDerivCoeff_pos_zero (m : Nat) (rho : R) :
    rhoDerivCoeff (m + 1) 0 rho = 0 := by
  rfl

/-- Coefficients above the diagonal vanish. -/
theorem rhoDerivCoeff_eq_zero_of_lt {m j : Nat} (h : m < j) :
    rhoDerivCoeff m j = 0 := by
  induction m generalizing j with
  | zero =>
      cases j with
      | zero => omega
      | succ j => simp [rhoDerivCoeff]
  | succ m ih =>
      cases j with
      | zero => omega
      | succ j =>
          have h1 : m < j + 1 := by omega
          have h2 : m < j := by omega
          simp [rhoDerivCoeff, ih (j + 1) h1, ih j h2]

/-- The diagonal coefficient is exactly rhoA^m. -/
theorem rhoDerivCoeff_diag (m : Nat) (rho : R) :
    rhoDerivCoeff m m rho = rhoA rho ^ m := by
  induction m with
  | zero =>
      simp [rhoDerivCoeff]
  | succ m ih =>
      rw [rhoDerivCoeff_succ]
      rw [rhoDerivCoeff_eq_zero_of_lt (m := m) (j := m + 1) (by omega)]
      simp only [deriv_zero, zero_mul, zero_add]
      rw [ih]
      rw [pow_succ]
      ring

end ThreeTen
end DirichletDivisor