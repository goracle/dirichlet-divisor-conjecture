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
  have hA : 1 + rho ^ 2 ≠ 0 := by positivity
  have h1 : HasDerivAt (fun x : ℝ => 1 + x ^ 2) (2 * rho) rho := by
    simpa using ((hasDerivAt_pow 2 rho).const_add 1)
  have hd : deriv (fun x : ℝ => (1 + x ^ 2) ^ (2 * m)) rho =
      ((2 * m : ℕ) : ℝ) * (1 + rho ^ 2) ^ (2 * m - 1) * (2 * rho) :=
    (h1.pow (2 * m)).deriv
  push_cast at hd
  rw [deriv_div hP hden hne, hd]
  simp only [Polynomial.deriv]
  by_cases hm : m = 0
  · subst hm
    simp <;> field_simp
  · obtain ⟨k, hk⟩ : ∃ k, 2 * m = k + 1 := ⟨2 * m - 1, by omega⟩
    have hkR : (2 : ℝ) * m = k + 1 := by exact_mod_cast hk
    have h4 : (4 : ℝ) * m = 2 * (k + 1) := by linarith
    simp only [hk, Nat.add_sub_cancel, hkR, h4]
    rw [div_eq_div_iff (pow_ne_zero _ (pow_ne_zero _ hA)) (pow_ne_zero _ hA)]
    generalize (1 + rho ^ 2) = a
    ring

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
          field_simp [hD]
          <;> ring_nf


/-- Differentiating lowers the vanishing order at the origin by one. -/
theorem X_pow_dvd_derivative_of_succ {p : Polynomial ℝ} {n : ℕ}
    (h : Polynomial.X ^ (n + 1) ∣ p) :
    Polynomial.X ^ n ∣ Polynomial.derivative p := by
  obtain ⟨q, rfl⟩ := h
  rw [Polynomial.derivative_mul, Polynomial.derivative_X_pow]
  refine ⟨Polynomial.C ((n + 1 : ℕ) : ℝ) * q +
    Polynomial.X * Polynomial.derivative q, ?_⟩
  simp only [Nat.add_sub_cancel]
  ring

/-- The numerator in row m, column j vanishes to order m + j at the origin. -/
theorem X_pow_dvd_rhoDerivNumerator (m j : ℕ) :
    Polynomial.X ^ (m + j) ∣ rhoDerivNumerator m j := by
  induction m generalizing j with
  | zero =>
      cases j with
      | zero => simp [rhoDerivNumerator]
      | succ j =>
          have h0 : rhoDerivNumerator 0 (j + 1) = 0 := rfl
          rw [h0]
          exact dvd_zero _
  | succ m ih =>
      cases j with
      | zero =>
          have h0 : rhoDerivNumerator (m + 1) 0 = 0 := rfl
          rw [h0]
          exact dvd_zero _
      | succ j =>
          have h1 : Polynomial.X ^ (m + (j + 1)) ∣
              rhoDerivNumerator m (j + 1) := ih (j + 1)
          have h2 : Polynomial.X ^ (m + j) ∣ rhoDerivNumerator m j := ih j
          have h1' : Polynomial.X ^ (m + j) ∣
              rhoDerivNumerator m (j + 1) :=
            (pow_dvd_pow Polynomial.X (by omega)).trans h1
          have hder : Polynomial.X ^ (m + j) ∣
              Polynomial.derivative (rhoDerivNumerator m (j + 1)) :=
            X_pow_dvd_derivative_of_succ (by simpa [add_assoc] using h1)
          have hinner : Polynomial.X ^ (m + j) ∣
              ((1 + Polynomial.X ^ 2) *
                  (rhoDerivNumerator m (j + 1)).derivative -
                Polynomial.C (4 * (m : ℝ)) * Polynomial.X *
                  rhoDerivNumerator m (j + 1) +
                (1 + Polynomial.X ^ 2) * rhoDerivNumerator m j) := by
            refine dvd_add (dvd_sub (dvd_mul_of_dvd_right hder _) ?_)
              (dvd_mul_of_dvd_right h2 _)
            have h3 : Polynomial.X ^ (m + j) ∣
                Polynomial.X * rhoDerivNumerator m (j + 1) :=
              dvd_mul_of_dvd_right h1' _
            have h4 := dvd_mul_of_dvd_right h3 (Polynomial.C (4 * (m : ℝ)))
            simpa [mul_assoc] using h4
          rw [rhoDerivNumerator_succ]
          have hpow : (Polynomial.X : Polynomial ℝ) ^ (m + 1 + (j + 1)) =
              Polynomial.X ^ 2 * Polynomial.X ^ (m + j) := by
            ring
          rw [hpow]
          exact mul_dvd_mul_left _ hinner

/-- Quantitative small-rho bound (3): row m, column j is O(rho^(m+j)) on [0,1]. -/
theorem rhoDerivCoeff_small (m j : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ rho ∈ Set.Icc (0 : ℝ) 1,
      |rhoDerivCoeff m j rho| ≤ C * rho ^ (m + j) := by
  obtain ⟨Q, hQ⟩ := X_pow_dvd_rhoDerivNumerator m j
  obtain ⟨C, hC⟩ := (isCompact_Icc : IsCompact (Set.Icc (0 : ℝ) 1)).exists_bound_of_continuousOn
    (Q.continuous.continuousOn)
  refine ⟨max C 0, le_max_right _ _, fun rho hrho => ?_⟩
  have hQb : |Q.eval rho| ≤ max C 0 := by
    have := hC rho hrho
    rw [Real.norm_eq_abs] at this
    exact this.trans (le_max_left _ _)
  have hden : 1 ≤ |(1 + rho ^ 2) ^ (2 * m)| := by
    rw [abs_of_nonneg (by positivity)]
    exact one_le_pow₀ (by nlinarith [sq_nonneg rho])
  rw [rhoDerivCoeff_eq_eval_div, hQ, Polynomial.eval_mul, Polynomial.eval_pow,
    Polynomial.eval_X, abs_div, abs_mul, abs_pow, abs_of_nonneg hrho.1]
  have hpow : 0 ≤ rho ^ (m + j) := pow_nonneg hrho.1 _
  calc rho ^ (m + j) * |Q.eval rho| / |(1 + rho ^ 2) ^ (2 * m)|
      ≤ rho ^ (m + j) * |Q.eval rho| :=
        div_le_self (mul_nonneg hpow (abs_nonneg _)) hden
    _ ≤ rho ^ (m + j) * max C 0 := mul_le_mul_of_nonneg_left hQb hpow
    _ = max C 0 * rho ^ (m + j) := mul_comm _ _

end ThreeTen
end DirichletDivisor
