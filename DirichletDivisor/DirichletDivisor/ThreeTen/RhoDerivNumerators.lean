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


/-- Differentiating a polynomial over the common rational denominator
produces the numerator recurrence's derivative term. -/
theorem deriv_eval_div_one_add_sq_pow
    (P : Polynomial ℝ) (m : ℕ) (rho : ℝ) :
    deriv (fun x : ℝ => P.eval x / (1 + x ^ 2) ^ (2 * m)) rho =
      (P.derivative.eval rho * (1 + rho ^ 2) -
        (4 * (m : ℝ)) * rho * P.eval rho) /
        (1 + rho ^ 2) ^ (2 * m + 1) := by
  change deriv ((fun x : ℝ => P.eval x) /
      (fun x : ℝ => (1 + x ^ 2) ^ (2 * m))) rho =
    (P.derivative.eval rho * (1 + rho ^ 2) -
      (4 * (m : ℝ)) * rho * P.eval rho) /
      (1 + rho ^ 2) ^ (2 * m + 1)
  have hP : DifferentiableAt ℝ (fun x : ℝ => P.eval x) rho := by
    fun_prop
  have hden : DifferentiableAt ℝ
      (fun x : ℝ => (1 + x ^ 2) ^ (2 * m)) rho := by
    fun_prop
  have hne : (1 + rho ^ 2) ^ (2 * m) ≠ 0 :=
    pow_ne_zero _ (by positivity)
  rw [deriv_div hP hden hne]
  simp [Polynomial.deriv]
  by_cases hm : m = 0
  · subst m
    simp [Polynomial.deriv]
    have hA : 1 + rho ^ 2 ≠ 0 := by positivity
    field_simp [hA]
  · have hpow :
        (1 + rho ^ 2) ^ (m * 2 - 1) * (1 + rho ^ 2) =
          (1 + rho ^ 2) ^ (m * 2) := by
      rw [← pow_succ]
      congr 1
      omega
    have hpower :
        (1 + rho ^ 2) ^ (m * 2) * (1 + rho ^ 2) ^ (m * 2) =
          (1 + rho ^ 2) ^ (m * 4) := by
      rw [← pow_add]
      congr 1
      omega
    have hterm :
        rho * P.eval rho * (m : ℝ) * (1 + rho ^ 2) ^ (m * 2) *
            (1 + rho ^ 2) ^ (m * 2 - 1) * 4 +
          rho ^ 3 * P.eval rho * (m : ℝ) * (1 + rho ^ 2) ^ (m * 2) *
            (1 + rho ^ 2) ^ (m * 2 - 1) * 4 =
          rho * P.eval rho * (m : ℝ) * (1 + rho ^ 2) ^ (m * 4) * 4 := by
      calc
        _ = rho * P.eval rho * (m : ℝ) *
              ((1 + rho ^ 2) ^ (m * 2) *
                ((1 + rho ^ 2) ^ (m * 2 - 1) * (1 + rho ^ 2))) * 4 := by ring
        _ = rho * P.eval rho * (m : ℝ) *
              ((1 + rho ^ 2) ^ (m * 2) * (1 + rho ^ 2) ^ (m * 2)) * 4 := by rw [hpow]
        _ = rho * P.eval rho * (m : ℝ) *
              (1 + rho ^ 2) ^ (m * 4) * 4 := by rw [hpower]
    simp only [show 2 * m = m * 2 by omega]
    field_simp [hne]
    linear_combination hterm

/-- The polynomial numerator recurrence represents the analytic
derivative coefficients exactly. -/
theorem rhoDerivCoeff_eq_eval_div (m j : ℕ) (rho : ℝ) :
    rhoDerivCoeff m j rho =
      (rhoDerivNumerator m j).eval rho /
        (1 + rho ^ 2) ^ (2 * m) := by
  induction m generalizing j rho with
  | zero =>
      cases j with
      | zero =>
          simp [rhoDerivCoeff, rhoDerivNumerator]
      | succ j =>
          simp [rhoDerivCoeff, rhoDerivNumerator]
  | succ m ih =>
      cases j with
      | zero =>
          simp [rhoDerivCoeff, rhoDerivNumerator]
      | succ j =>
          rw [rhoDerivCoeff_succ]
          have hfun :
              rhoDerivCoeff m (j + 1) =
                fun x : ℝ =>
                  (rhoDerivNumerator m (j + 1)).eval x /
                    (1 + x ^ 2) ^ (2 * m) := by
            funext x
            exact ih (j + 1) x
          rw [hfun]
          rw [deriv_eval_div_one_add_sq_pow
            (rhoDerivNumerator m (j + 1)) m rho]
          rw [ih j rho]
          rw [rhoDerivNumerator_succ]
          simp only [Polynomial.eval_mul, Polynomial.eval_pow,
            Polynomial.eval_add, Polynomial.eval_sub,
            Polynomial.eval_X, Polynomial.eval_C, Polynomial.eval_one]
          unfold rhoA
          have hD : 1 + rho ^ 2 ≠ 0 := by positivity
          rw [show 2 * (m + 1) = 2 * m + 2 by omega]
          rw [show 2 * m + 2 = (2 * m + 1) + 1 by omega, pow_succ]
          simp only [show 2 * m = m * 2 by omega]
          have hterm :
              rho * (rhoDerivNumerator m (j + 1)).eval rho *
                  (m : ℝ) * (1 + rho ^ 2) ^ (m * 2) *
                  (1 + rho ^ 2) ^ (m * 2 - 1) * 4 +
                rho ^ 3 * (rhoDerivNumerator m (j + 1)).eval rho *
                  (m : ℝ) * (1 + rho ^ 2) ^ (m * 2) *
                  (1 + rho ^ 2) ^ (m * 2 - 1) * 4 =
              rho * (rhoDerivNumerator m (j + 1)).eval rho *
                (m : ℝ) * (1 + rho ^ 2) ^ (m * 4) * 4 := by
            by_cases hm : m = 0
            · subst m
              simp
            · have hpow :
                  (1 + rho ^ 2) ^ (m * 2 - 1) * (1 + rho ^ 2) =
                    (1 + rho ^ 2) ^ (m * 2) := by
                rw [← pow_succ]
                congr 1
                omega
              have hpower :
                  (1 + rho ^ 2) ^ (m * 2) * (1 + rho ^ 2) ^ (m * 2) =
                    (1 + rho ^ 2) ^ (m * 4) := by
                rw [← pow_add]
                congr 1
                omega
              calc
                _ = rho * (rhoDerivNumerator m (j + 1)).eval rho *
                      (m : ℝ) *
                      ((1 + rho ^ 2) ^ (m * 2) *
                        ((1 + rho ^ 2) ^ (m * 2 - 1) * (1 + rho ^ 2))) * 4 := by ring
                _ = rho * (rhoDerivNumerator m (j + 1)).eval rho *
                      (m : ℝ) *
                      ((1 + rho ^ 2) ^ (m * 2) * (1 + rho ^ 2) ^ (m * 2)) * 4 := by rw [hpow]
                _ = rho * (rhoDerivNumerator m (j + 1)).eval rho *
                      (m : ℝ) * (1 + rho ^ 2) ^ (m * 4) * 4 := by rw [hpower]
          field_simp [hD]
          linear_combination hterm


end ThreeTen
end DirichletDivisor
