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

theorem airyPhaseTerm_eq_vdc' (c η4 η3 η0 : ℝ) (j : ℕ) (y : ℝ) :
    airyPhaseTerm c η4 η3 η0 j y =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
        (((y ^ j : ℝ) : ℂ) *
          vdcE (fun t => c * t ^ 3 + η4 * t ^ 2 + η3 * t) y) := by
  have h := airyPhaseTerm_eq_vdc c η4 η3 η0 j y
  simpa using h

/-- **Both-sign no-saddle bound.** Phase derivative `≥ λ` or `≤ -λ` on `[a,b] ⊂ [0,∞)`, with the
second derivative of one sign, gives `‖∫_a^b y^j e(c y³+η₄y²+η₃y+η₀)‖ ≤ 2 b^j · 3/(2πλ)`. -/
theorem airy_no_saddle_bound_two (c η4 η3 η0 a b lam : ℝ) (j : ℕ) (hab : a ≤ b) (ha : 0 ≤ a)
    (hlam : 0 < lam)
    (hder : (∀ x ∈ Set.Icc a b, lam ≤ 3 * c * x ^ 2 + 2 * η4 * x + η3) ∨
      (∀ x ∈ Set.Icc a b, 3 * c * x ^ 2 + 2 * η4 * x + η3 ≤ -lam))
    (hmono : (∀ x ∈ Set.Icc a b, 0 ≤ 6 * c * x + 2 * η4) ∨
      (∀ x ∈ Set.Icc a b, 6 * c * x + 2 * η4 ≤ 0)) :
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
        ∫ y in a..b, (((y ^ j : ℝ) : ℂ) *
          vdcE (fun t => c * t ^ 3 + η4 * t ^ 2 + η3 * t) y) := by
    rw [← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_congr (fun y _ => airyPhaseTerm_eq_vdc' c η4 η3 η0 j y)
  have hφ : ∀ x : ℝ, HasDerivAt (fun y : ℝ => c * y ^ 3 + η4 * y ^ 2 + η3 * y)
      (3 * c * x ^ 2 + 2 * η4 * x + η3) x := by
    intro x
    have h := (((hasDerivAt_pow 3 x).const_mul c).add
      ((hasDerivAt_pow 2 x).const_mul η4)).add ((hasDerivAt_id x).const_mul η3)
    refine h.congr_deriv ?_
    first
      | (norm_num <;> ring)
      | ring
  have hφ' : ∀ x : ℝ, HasDerivAt (fun y : ℝ => 3 * c * y ^ 2 + 2 * η4 * y + η3)
      (6 * c * x + 2 * η4) x := by
    intro x
    have h := ((((hasDerivAt_pow 2 x).const_mul (3 * c)).add
      ((hasDerivAt_id x).const_mul (2 * η4))).add_const η3)
    refine h.congr_deriv ?_
    first
      | (norm_num <;> ring)
      | ring
  have hφ'' : Continuous (fun x : ℝ => 6 * c * x + 2 * η4) := by fun_prop
  have hg : ∀ x : ℝ, HasDerivAt (fun y : ℝ => y ^ j) ((j : ℝ) * x ^ (j - 1)) x :=
    fun x => hasDerivAt_pow j x
  have hg' : Continuous (fun x : ℝ => (j : ℝ) * x ^ (j - 1)) := by fun_prop
  have hg0 : ∀ x ∈ Set.Icc a b, 0 ≤ x ^ j := fun x hx =>
    pow_nonneg (ha.trans hx.1) j
  have hgm : ∀ x ∈ Set.Icc a b, 0 ≤ (j : ℝ) * x ^ (j - 1) := fun x hx =>
    mul_nonneg (Nat.cast_nonneg j) (pow_nonneg (ha.trans hx.1) _)
  rw [hcong, norm_mul, hE, one_mul]
  rcases hder with h | h
  · exact vdc_weighted (fun y => c * y ^ 3 + η4 * y ^ 2 + η3 * y)
      (fun y => 3 * c * y ^ 2 + 2 * η4 * y + η3) (fun x => 6 * c * x + 2 * η4)
      (fun y => y ^ j) (fun x => (j : ℝ) * x ^ (j - 1)) a b lam hab hlam hφ hφ' hφ'' h
      hmono hg hg' hg0 hgm
  · exact vdc_weighted_neg (fun y => c * y ^ 3 + η4 * y ^ 2 + η3 * y)
      (fun y => 3 * c * y ^ 2 + 2 * η4 * y + η3) (fun x => 6 * c * x + 2 * η4)
      (fun y => y ^ j) (fun x => (j : ℝ) * x ^ (j - 1)) a b lam hab hlam hφ hφ' hφ'' h
      hmono hg hg' hg0 hgm

end ThreeTen
end DirichletDivisor
