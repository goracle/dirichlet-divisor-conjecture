module

public import DirichletDivisor.FrequencyLocalized.MordellKernelDeriv
public import Mathlib.MeasureTheory.Integral.Gamma
public import Mathlib.MeasureTheory.Measure.Lebesgue.Integral

@[expose] public section

set_option linter.style.whitespace false

/-!
# Closed form for the moments of the Mordell dominating function

`∫ |y|^k e^{-by²} dy = b^{-(k+1)/2} Γ((k+1)/2)` for `b > 0`.  Hence the total mass of the
dominating function of `∂_u^k` is an explicit Gamma-type quantity, growing like `(k!)^{1/2}`.
This is the decay that controls how many Taylor terms the `K(u₀+αx)` expansion needs.
-/

open MeasureTheory Real

namespace DirichletDivisor
namespace ThreeTen

theorem integral_abs_pow_mul_exp_neg (k : ℕ) (b : ℝ) (hb : 0 < b) :
    ∫ y : ℝ, |y| ^ k * Real.exp (-b * y ^ 2) =
      b ^ (-((k : ℝ) + 1) / 2) * Real.Gamma (((k : ℝ) + 1) / 2) := by
  have hs : (-1 : ℝ) < (k : ℝ) := by
    have := (Nat.cast_nonneg k : (0 : ℝ) ≤ k); linarith
  have h := integral_comp_abs (f := fun x : ℝ => x ^ (k : ℝ) * Real.exp (-b * x ^ (2 : ℝ)))
  have hL : (fun y : ℝ => |y| ^ k * Real.exp (-b * y ^ 2)) =
      fun y : ℝ => (fun x : ℝ => x ^ (k : ℝ) * Real.exp (-b * x ^ (2 : ℝ))) |y| := by
    funext y
    simp only [Real.rpow_natCast, Real.rpow_two]
    rw [sq_abs]
  rw [hL, h, integral_rpow_mul_exp_neg_mul_rpow (by norm_num : (0 : ℝ) < 2) hs hb]
  ring

/-- The total mass of the dominating function: `∫ mordellDom k = (2π)^k e^{c₀} · moment`. -/
theorem integral_mordellDom (k : ℕ) (σ U : ℝ) (hσ : 0 < σ) :
    ∫ y : ℝ, mordellDom k σ U y =
      (2 * Real.pi) ^ k * Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) *
        ∫ y : ℝ, |y| ^ k * Real.exp (-(Real.pi * σ / 2) * y ^ 2) := by
  have hb : 0 < Real.pi * σ / 2 := div_pos (mul_pos Real.pi_pos hσ) two_pos
  have hfun : (fun y : ℝ => mordellDom k σ U y) = fun y : ℝ =>
      (2 * Real.pi) ^ k * Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) *
        (|y| ^ k * Real.exp (-(Real.pi * σ / 2) * y ^ 2)) := by
    funext y
    unfold mordellDom
    rw [abs_mul, abs_of_pos (Real.exp_pos _), abs_pow]
    ring
  rw [hfun, MeasureTheory.integral_const_mul]

end ThreeTen
end DirichletDivisor
