module

public import DirichletDivisor.ThreeTen.WindowNormalForm

set_option linter.style.whitespace false

@[expose] public section

/-!
# Rational identities for the global Morse coordinate

The existing root r is the positive root of rho^2 - v*rho - 1 = 0.
This file records the rational identities needed to rewrite the global chirp
symbol in the coordinate rho, without defining a second copy of that root.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The inverse-coordinate identity v = rho - rho^{-1}. -/
theorem r_sub_inv (v : ℝ) : r v - (r v)⁻¹ = v := by
  have hr : r v ≠ 0 := (r_pos v).ne'
  have hq := r_quadratic v
  field_simp [hr]
  nlinarith [hq]

/-- The square root in r is rho + rho^{-1}. -/
theorem sqrt_eq_r_add_inv (v : ℝ) :
    Real.sqrt (v ^ 2 + 4) = r v + (r v)⁻¹ := by
  calc
    Real.sqrt (v ^ 2 + 4) = 2 * r v - v := by
      unfold r
      ring
    _ = r v + (r v)⁻¹ := by
      have hv := r_sub_inv v
      linarith

/-- A rational form of the square root identity. -/
theorem sqrt_eq_one_add_rpow_div (v : ℝ) :
    Real.sqrt (v ^ 2 + 4) = (1 + r v ^ 2) / r v := by
  rw [sqrt_eq_r_add_inv]
  have hr : r v ≠ 0 := (r_pos v).ne'
  field_simp [hr]
  <;> ring

/-- The derivative of the positive root in rational form. -/
theorem hasDerivAt_r_rational (v : ℝ) :
    HasDerivAt r (r v ^ 2 / (1 + r v ^ 2)) v := by
  have h := hasDerivAt_r v
  apply h.congr_deriv
  rw [sqrt_eq_one_add_rpow_div]
  have hr : r v ≠ 0 := (r_pos v).ne'
  have hden : 1 + r v ^ 2 ≠ 0 := by positivity
  field_simp [hr, hden]
  <;> ring

/-- The derivative of rho is rho^2/(1+rho^2). -/
theorem deriv_r_rational (v : ℝ) :
    deriv r v = r v ^ 2 / (1 + r v ^ 2) :=
  (hasDerivAt_r_rational v).deriv

/-- At unit scale, the inverse Morse coordinate is rho^2. -/
theorem X_one (v : ℝ) : X 1 v = r v ^ 2 := by
  simp [X]

/-- At unit scale, the Jacobian has a rational expression. -/
theorem Xprime_one (v : ℝ) :
    X' 1 v = 2 * r v ^ 3 / (1 + r v ^ 2) := by
  unfold X'
  rw [sqrt_eq_one_add_rpow_div]
  have hr : r v ≠ 0 := (r_pos v).ne'
  have hden : 1 + r v ^ 2 ≠ 0 := by positivity
  field_simp [hr, hden]
  <;> ring

/-- The transformed symbol's geometric prefactor X·X' is rational in rho. -/
theorem X_one_mul_Xprime_one (v : ℝ) :
    X 1 v * X' 1 v = 2 * r v ^ 5 / (1 + r v ^ 2) := by
  rw [X_one, Xprime_one]
  ring

end ThreeTen
end DirichletDivisor
