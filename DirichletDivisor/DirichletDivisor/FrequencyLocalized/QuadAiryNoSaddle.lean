module

public import DirichletDivisor.FrequencyLocalized.QuadAiryRecentre
public import DirichletDivisor.FrequencyLocalized.FirstDerivativeTest

@[expose] public section

set_option linter.style.whitespace false

/-!
# The (5.27) integral away from stationary points

If the phase derivative `3c y² + 2η₄ y + η₃` is at least `λ > 0` on `[a,b] ⊂ [0,∞)` and the second
derivative `6 c y + 2 η₄` is nonnegative there, then
`‖∫_a^b y^j e(c y³ + η₄ y² + η₃ y + η₀) dy‖ ≤ 2 b^j · 3/(2πλ)`
(first-derivative test with the monotone weight `y^j`).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airyPhaseTerm_eq_vdc (c η4 η3 η0 : ℝ) (j : ℕ) (y : ℝ) :
    airyPhaseTerm c η4 η3 η0 j y =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
        ((((y / 1) ^ j : ℝ) : ℂ) *
          vdcE (fun t => c * t ^ 3 + η4 * t ^ 2 + η3 * t) y) := by
  unfold airyPhaseTerm vdcE
  have h : 2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * (y : ℂ) ^ 3 + (η4 : ℂ) * (y : ℂ) ^ 2 + (η3 : ℂ) * (y : ℂ) + (η0 : ℂ)) =
      2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ) +
        2 * (Real.pi : ℂ) * Complex.I * ((c * y ^ 3 + η4 * y ^ 2 + η3 * y : ℝ) : ℂ) := by
    push_cast
    ring
  rw [h, Complex.exp_add]
  push_cast
  ring

theorem airy_no_saddle_bound (c η4 η3 η0 a b lam : ℝ) (j : ℕ) (hab : a ≤ b) (ha : 0 ≤ a)
    (hlam : 0 < lam)
    (hge : ∀ x ∈ Set.Icc a b, lam ≤ 3 * c * x ^ 2 + 2 * η4 * x + η3)
    (hmono : ∀ x ∈ Set.Icc a b, 0 ≤ 6 * c * x + 2 * η4) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * b ^ j * (3 / (2 * Real.pi * lam)) := by
  have hE : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ))‖ = 1 := by
    have h : 2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ) =
        ((2 * Real.pi * η0 : ℝ) : ℂ) * Complex.I := by
      push_cast
      ring
    rw [h, Complex.norm_exp_ofReal_mul_I]
  have hcong : (∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
        ∫ y in a..b, ((((y / 1) ^ j : ℝ) : ℂ) *
          vdcE (fun t => c * t ^ 3 + η4 * t ^ 2 + η3 * t) y) := by
    rw [← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_congr (fun y _ => airyPhaseTerm_eq_vdc c η4 η3 η0 j y)
  rw [hcong, norm_mul, hE, one_mul]
  have h := cubic_vdc_weighted c η4 η3 a b lam 1 j hab ha hlam one_pos hge hmono
  simpa using h

end ThreeTen
end DirichletDivisor
