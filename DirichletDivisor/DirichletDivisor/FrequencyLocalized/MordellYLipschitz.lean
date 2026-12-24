module

public import DirichletDivisor.FrequencyLocalized.MordellTailTaylor

@[expose] public section

set_option linter.style.whitespace false

/-!
# `|sinh(πθy)| ≤ √2 · |cosh(πθy)|`

Used for the `y`-Lipschitz constant of the Mordell integrand.  With `a = πy√2/2` the argument is
`a + a i`, and `|sinh|² = sinh²a + sin²a`, `|cosh|² = 1 + sinh²a - sin²a ≥ 1`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem sq_norm_sinh_le_two_mul (y : ℝ) :
    ‖Complex.sinh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ ^ 2 ≤
      2 * ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ ^ 2 := by
  set a : ℝ := Real.pi * y * (Real.sqrt 2 / 2) with ha
  have hz : (Real.pi : ℂ) * mordellTheta * (y : ℂ) = (a : ℂ) + (a : ℂ) * Complex.I := by
    rw [mordellTheta_eq, ha]
    push_cast
    ring
  have hc : Complex.cosh ((a : ℂ) + (a : ℂ) * Complex.I) =
      ((Real.cosh a * Real.cos a : ℝ) : ℂ) + ((Real.sinh a * Real.sin a : ℝ) : ℂ) * Complex.I := by
    rw [Complex.cosh_add, Complex.cosh_mul_I, Complex.sinh_mul_I, ← Complex.ofReal_cosh,
      ← Complex.ofReal_sinh, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    push_cast
    ring
  have hs : Complex.sinh ((a : ℂ) + (a : ℂ) * Complex.I) =
      ((Real.sinh a * Real.cos a : ℝ) : ℂ) + ((Real.cosh a * Real.sin a : ℝ) : ℂ) * Complex.I := by
    rw [Complex.sinh_add, Complex.cosh_mul_I, Complex.sinh_mul_I, ← Complex.ofReal_cosh,
      ← Complex.ofReal_sinh, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    push_cast
    ring
  rw [hz, hc, hs, Complex.norm_add_mul_I, Complex.norm_add_mul_I,
    Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
  have hsq : Real.sin a ^ 2 ≤ Real.sinh a ^ 2 := sq_le_sq.mpr (abs_sin_le_abs_sinh a)
  have hcosh : Real.cosh a ^ 2 = Real.sinh a ^ 2 + 1 := Real.cosh_sq a
  have hcos : Real.cos a ^ 2 = 1 - Real.sin a ^ 2 := Real.cos_sq' a
  have hsin1 : Real.sin a ^ 2 ≤ 1 := Real.sin_sq_le_one a
  have e1 : (Real.sinh a * Real.cos a) ^ 2 + (Real.cosh a * Real.sin a) ^ 2 =
      Real.sinh a ^ 2 + Real.sin a ^ 2 := by
    calc (Real.sinh a * Real.cos a) ^ 2 + (Real.cosh a * Real.sin a) ^ 2
        = Real.sinh a ^ 2 * Real.cos a ^ 2 + Real.cosh a ^ 2 * Real.sin a ^ 2 := by ring
      _ = Real.sinh a ^ 2 * (1 - Real.sin a ^ 2) + (Real.sinh a ^ 2 + 1) * Real.sin a ^ 2 := by
          rw [hcosh, hcos]
      _ = _ := by ring
  have e2 : (Real.cosh a * Real.cos a) ^ 2 + (Real.sinh a * Real.sin a) ^ 2 =
      1 + (Real.sinh a ^ 2 - Real.sin a ^ 2) := by
    calc (Real.cosh a * Real.cos a) ^ 2 + (Real.sinh a * Real.sin a) ^ 2
        = Real.cosh a ^ 2 * Real.cos a ^ 2 + Real.sinh a ^ 2 * Real.sin a ^ 2 := by ring
      _ = (Real.sinh a ^ 2 + 1) * (1 - Real.sin a ^ 2) + Real.sinh a ^ 2 * Real.sin a ^ 2 := by
          rw [hcosh, hcos]
      _ = _ := by ring
  rw [e1, e2]
  nlinarith

theorem norm_sinh_le_sqrt_two_mul (y : ℝ) :
    ‖Complex.sinh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ ≤
      Real.sqrt 2 * ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
  have h := sq_norm_sinh_le_two_mul y
  rw [← Real.sqrt_sq (norm_nonneg (Complex.sinh _))]
  calc Real.sqrt (‖Complex.sinh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ ^ 2)
      ≤ Real.sqrt (2 * ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ ^ 2) :=
        Real.sqrt_le_sqrt h
    _ = _ := by
        rw [Real.sqrt_mul (by norm_num), Real.sqrt_sq (norm_nonneg _)]

end ThreeTen
end DirichletDivisor
