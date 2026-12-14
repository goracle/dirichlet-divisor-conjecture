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

/-- The first derivative coefficient is the coordinate speed. -/
theorem rhoDerivCoeff_one_one (rho : ℝ) :
    rhoDerivCoeff 1 1 rho = rhoA rho := by
  simp [rhoDerivCoeff]

/-- As a function, the first diagonal coefficient is exactly rhoA. -/
theorem rhoDerivCoeff_one_one_fun :
    rhoDerivCoeff 1 1 = rhoA := by
  funext rho
  exact rhoDerivCoeff_one_one rho

/-- The rational coordinate speed lies between zero and one. -/
theorem rhoA_mem_Icc (rho : ℝ) : rhoA rho ∈ Set.Icc 0 1 := by
  constructor
  · unfold rhoA
    positivity
  · unfold rhoA
    rw [div_le_iff₀ (by positivity : 0 < 1 + rho ^ 2)]
    nlinarith [sq_nonneg rho]

/-- Near the origin, the coordinate speed has its exact quadratic scale. -/
theorem rhoA_le_rho_sq (rho : ℝ) : rhoA rho ≤ rho ^ 2 := by
  unfold rhoA
  rw [div_le_iff₀ (by positivity : 0 < 1 + rho ^ 2)]
  have hsq : 0 ≤ rho ^ 2 := sq_nonneg rho
  nlinarith

/-- The derivative of the coordinate speed, in rational form. -/
theorem deriv_rhoA (rho : ℝ) :
    deriv rhoA rho = 2 * rho / (1 + rho ^ 2) ^ 2 := by
  change deriv ((fun x : ℝ => x ^ 2) / (fun x : ℝ => 1 + x ^ 2)) rho =
    2 * rho / (1 + rho ^ 2) ^ 2
  have hnum : DifferentiableAt ℝ (fun x : ℝ => x ^ 2) rho := by
    fun_prop
  have hden : DifferentiableAt ℝ (fun x : ℝ => 1 + x ^ 2) rho := by
    fun_prop
  rw [deriv_div hnum hden (by positivity : 1 + rho ^ 2 ≠ 0)]
  simp [deriv_pow]
  <;> ring

/-- The order-two off-diagonal coefficient has an exact rational form. -/
theorem rhoDerivCoeff_two_one (rho : ℝ) :
    rhoDerivCoeff 2 1 rho =
      2 * rho ^ 3 / (1 + rho ^ 2) ^ 3 := by
  rw [rhoDerivCoeff_succ 1 0 rho]
  rw [rhoDerivCoeff_one_one_fun, deriv_rhoA]
  have hz : rhoDerivCoeff 1 0 rho = 0 := by
    rfl
  rw [hz]
  simp only [mul_zero, add_zero]
  unfold rhoA
  field_simp
  <;> ring_nf

/-- The first off-diagonal coefficient has the predicted small-rho order. -/
theorem rhoDerivCoeff_two_one_small (rho : ℝ) (hrho : 0 ≤ rho) :
    |rhoDerivCoeff 2 1 rho| ≤ 2 * rho ^ 3 := by
  rw [rhoDerivCoeff_two_one, abs_of_nonneg (by positivity)]
  apply (div_le_iff₀ (by positivity : 0 < (1 + rho ^ 2) ^ 3)).2
  have hq : 1 ≤ 1 + rho ^ 2 := by nlinarith [sq_nonneg rho]
  have hq3 : 1 ≤ (1 + rho ^ 2) ^ 3 := one_le_pow₀ hq
  have hc : 0 ≤ 2 * rho ^ 3 := by positivity
  calc
    2 * rho ^ 3 = (2 * rho ^ 3) * 1 := by ring
    _ ≤ (2 * rho ^ 3) * (1 + rho ^ 2) ^ 3 :=
      mul_le_mul_of_nonneg_left hq3 hc

/-- The first off-diagonal coefficient has the predicted positive-tail decay. -/
theorem rhoDerivCoeff_two_one_large (rho : ℝ) (hrho : 1 ≤ rho) :
    |rhoDerivCoeff 2 1 rho| ≤ 2 / rho ^ 3 := by
  rw [rhoDerivCoeff_two_one, abs_of_nonneg (by positivity)]
  apply (div_le_iff₀ (by positivity : 0 < (1 + rho ^ 2) ^ 3)).2
  have hrho_pos : 0 < rho := by linarith
  have hrho3 : 0 < rho ^ 3 := pow_pos hrho_pos 3
  have hpoly : 2 * rho ^ 6 ≤ 2 * (1 + rho ^ 2) ^ 3 := by
    nlinarith [sq_nonneg rho, sq_nonneg (rho ^ 2), sq_nonneg (rho ^ 3)]
  have hdiv :
      (2 * rho ^ 6) / rho ^ 3 ≤ (2 * (1 + rho ^ 2) ^ 3) / rho ^ 3 :=
    div_le_div_of_nonneg_right hpoly hrho3.le
  calc
    2 * rho ^ 3 = (2 * rho ^ 6) / rho ^ 3 := by
      field_simp [ne_of_gt hrho3]
      <;> ring
    _ ≤ (2 * (1 + rho ^ 2) ^ 3) / rho ^ 3 := hdiv
    _ = (2 / rho ^ 3) * (1 + rho ^ 2) ^ 3 := by ring

end ThreeTen
end DirichletDivisor