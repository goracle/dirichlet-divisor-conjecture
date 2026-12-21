module

public import TauCeti.Analysis.Fourier.VanDerCorput
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.ContDiff.Operations
public import Mathlib.Analysis.Calculus.ContDiff.Basic
public import Mathlib.Analysis.Calculus.IteratedDeriv.Defs

@[expose] public section

set_option linter.style.whitespace false

/-!
# Uniform cubic van der Corput bound (WP C6, via Tau Ceti)

For `c > 0` and **any** real `β, x` and interval `[a, b]`,

`‖∫_a^b e(c y³ + β y² + x y) dy‖ ≤ 14 (12 π c)^{-1/3}`.

This is the third-derivative test (`φ''' = 6c` is constant) obtained from
`TauCeti.norm_integral_cexp_le_of_le_abs_iteratedDerivWithin` with `k = 3`, `t = 2π`.
It is uniform in the quadratic and linear coefficients, which is exactly what the
non-saddle ranges of Hiary's Lemmas 5.5/5.6 need.
-/

open Set MeasureTheory Complex
open scoped Real

namespace DirichletDivisor
namespace ThreeTen

theorem cubic_iteratedDeriv_three (c β x : ℝ) :
    iteratedDeriv 3 (fun y : ℝ => c * y ^ 3 + (β * y ^ 2 + x * y)) = fun _ => 6 * c := by
  have d1 : ∀ z : ℝ, HasDerivAt (fun y : ℝ => c * y ^ 3 + (β * y ^ 2 + x * y))
      (3 * c * z ^ 2 + (2 * β * z + x)) z := by
    intro z
    have h := HasDerivAt.add (HasDerivAt.const_mul c (hasDerivAt_pow 3 z))
      (HasDerivAt.add (HasDerivAt.const_mul β (hasDerivAt_pow 2 z))
        (HasDerivAt.const_mul x (hasDerivAt_id' z)))
    refine h.congr_deriv ?_
    first
      | (norm_num; done)
      | (norm_num <;> ring)
      | ring
  have d2 : ∀ z : ℝ, HasDerivAt (fun y : ℝ => 3 * c * y ^ 2 + (2 * β * y + x))
      (6 * c * z + 2 * β) z := by
    intro z
    have h := HasDerivAt.add (HasDerivAt.const_mul (3 * c) (hasDerivAt_pow 2 z))
      (HasDerivAt.add (HasDerivAt.const_mul (2 * β) (hasDerivAt_id' z))
        (hasDerivAt_const z x))
    refine h.congr_deriv ?_
    first
      | (norm_num; done)
      | (norm_num <;> ring)
      | ring
  have d3 : ∀ z : ℝ, HasDerivAt (fun y : ℝ => 6 * c * y + 2 * β) (6 * c) z := by
    intro z
    have h := HasDerivAt.add_const (2 * β) (HasDerivAt.const_mul (6 * c) (hasDerivAt_id' z))
    refine h.congr_deriv ?_
    first
      | (norm_num; done)
      | (norm_num <;> ring)
      | ring
  have e1 : iteratedDeriv 1 (fun y : ℝ => c * y ^ 3 + (β * y ^ 2 + x * y)) =
      fun y : ℝ => 3 * c * y ^ 2 + (2 * β * y + x) := by
    rw [iteratedDeriv_one]
    funext y
    exact (d1 y).deriv
  have e2 : iteratedDeriv 2 (fun y : ℝ => c * y ^ 3 + (β * y ^ 2 + x * y)) =
      fun y : ℝ => 6 * c * y + 2 * β := by
    rw [iteratedDeriv_succ, e1]
    funext y
    exact (d2 y).deriv
  rw [iteratedDeriv_succ, e2]
  funext y
  exact (d3 y).deriv

/-- **Cubic van der Corput bound**, uniform in the quadratic and linear coefficients. -/
theorem cubic_vdc (c β x a b : ℝ) (hc : 0 < c) (hab : a < b) :
    ‖∫ y in a..b, Complex.exp
        (2 * (Real.pi : ℂ) * Complex.I * ((c * y ^ 3 + (β * y ^ 2 + x * y) : ℝ) : ℂ))‖ ≤
      14 * (2 * Real.pi * (6 * c)) ^ (-(1 / 3 : ℝ)) := by
  have hcd : ContDiff ℝ 3 (fun y : ℝ => c * y ^ 3 + (β * y ^ 2 + x * y)) := by
    exact contDiff_const.mul (contDiff_id.pow 3) |>.add
      ((contDiff_const.mul (contDiff_id.pow 2)).add (contDiff_const.mul contDiff_id))
  have hlow : ∀ y ∈ Icc a b, 6 * c ≤
      |iteratedDerivWithin 3 (fun y : ℝ => c * y ^ 3 + (β * y ^ 2 + x * y)) (Icc a b) y| := by
    intro y hy
    rw [iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_Icc hab) hcd.contDiffAt hy,
      cubic_iteratedDeriv_three]
    exact le_abs_self _
  have hv := TauCeti.norm_integral_cexp_le_of_le_abs_iteratedDerivWithin
    (φ := fun y : ℝ => c * y ^ 3 + (β * y ^ 2 + x * y)) (k := 3) (by norm_num) hab.le
    (t := 2 * Real.pi) (by positivity) (μ := 6 * c) (by positivity) hcd.contDiffOn hlow
  have hint : (∫ y in a..b, Complex.exp
        (2 * (Real.pi : ℂ) * Complex.I * ((c * y ^ 3 + (β * y ^ 2 + x * y) : ℝ) : ℂ))) =
      ∫ y in a..b, Complex.exp
        (((2 * Real.pi : ℝ) : ℂ) *
          (((fun y : ℝ => c * y ^ 3 + (β * y ^ 2 + x * y)) y : ℝ) : ℂ) * Complex.I) := by
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    simp only []
    congr 1
    push_cast
    ring
  rw [hint]
  refine le_trans hv (le_of_eq ?_)
  have h2 : |2 * Real.pi| = 2 * Real.pi := abs_of_pos (by positivity)
  rw [h2]
  norm_num

end ThreeTen
end DirichletDivisor
