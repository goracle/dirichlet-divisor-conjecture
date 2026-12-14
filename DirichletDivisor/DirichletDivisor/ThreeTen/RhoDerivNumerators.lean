module

public import DirichletDivisor.ThreeTen.RhoDerivCoefficients
public import Mathlib.Analysis.Calculus.Deriv.Polynomial

set_option linter.style.whitespace false

@[expose] public section

/-!
# Polynomial numerators for the rho-derivative coefficients

All coefficients in row m are represented over the common denominator
(1 + rho^2)^(2*m). The numerator recurrence is polynomial and retains the
vanishing order at rho = 0 and the degree information at infinity.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The polynomial numerator of the coefficient multiplying the j-th
rho-derivative after m applications of the transformed derivative. -/
noncomputable def rhoDerivNumerator : ℕ → ℕ → Polynomial ℝ
  | 0, 0 => 1
  | 0, _ + 1 => 0
  | _ + 1, 0 => 0
  | m + 1, j + 1 =>
      Polynomial.X ^ 2 *
        ((1 + Polynomial.X ^ 2) *
            (rhoDerivNumerator m (j + 1)).derivative -
          Polynomial.C (4 * (m : ℝ)) * Polynomial.X *
            rhoDerivNumerator m (j + 1) +
          (1 + Polynomial.X ^ 2) * rhoDerivNumerator m j)

/-- The polynomial numerator recurrence. -/
theorem rhoDerivNumerator_succ (m j : ℕ) :
    rhoDerivNumerator (m + 1) (j + 1) =
      Polynomial.X ^ 2 *
        ((1 + Polynomial.X ^ 2) *
            (rhoDerivNumerator m (j + 1)).derivative -
          Polynomial.C (4 * (m : ℝ)) * Polynomial.X *
            rhoDerivNumerator m (j + 1) +
          (1 + Polynomial.X ^ 2) * rhoDerivNumerator m j) := by
  rfl

/-- Polynomial numerators vanish above the diagonal. -/
theorem rhoDerivNumerator_eq_zero_of_lt (m j : ℕ) (h : m < j) :
    rhoDerivNumerator m j = 0 := by
  induction m generalizing j with
  | zero =>
      cases j with
      | zero => omega
      | succ j => rfl
  | succ m ih =>
      cases j with
      | zero => omega
      | succ j =>
          have h1 : m < j + 1 := by omega
          have h2 : m < j := by omega
          simp [rhoDerivNumerator, ih (j + 1) h1, ih j h2]

/-- The diagonal polynomial is the numerator of rhoA^m. -/
theorem rhoDerivNumerator_diag (m : ℕ) :
    rhoDerivNumerator m m =
      Polynomial.X ^ (2 * m) * (1 + Polynomial.X ^ 2) ^ m := by
  induction m with
  | zero =>
      simp [rhoDerivNumerator]
  | succ m ih =>
      rw [rhoDerivNumerator_succ]
      have hz : rhoDerivNumerator m (m + 1) = 0 :=
        rhoDerivNumerator_eq_zero_of_lt m (m + 1) (by omega)
      rw [hz, ih]
      simp only [Polynomial.derivative_zero, mul_zero, zero_mul, sub_zero,
        zero_add]
      rw [Nat.mul_succ, pow_succ, pow_succ]
      ring

end ThreeTen
end DirichletDivisor
