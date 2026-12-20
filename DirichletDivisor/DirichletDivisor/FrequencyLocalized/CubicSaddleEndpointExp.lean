module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleEndpoint

@[expose] public section

set_option linter.style.whitespace false

/-!
# Exponential factorization along the closing segment (Hiary Lemma 5.5; WP C7)

At `z = K - i w` the integrand factors as
`z^i · e^{iθ₀} · e^{-a w} · e^{κ(w)}` with `θ₀ = 2π(cK³ - βK²)`,
`a = 2πK(2β - 3cK)` and `κ(w) = 2πi(β - 3cK)w² - 2πc w³`.  Taylor-expanding
`e^{κ}` leaves polynomials times `e^{-a w}`, whose integrals are exact
exponential moments.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The nonlinear part of the exponent along the closing segment. -/
noncomputable def endKappa (c β K w : ℝ) : ℂ :=
  2 * (Real.pi : ℂ) * Complex.I * ((β : ℂ) - 3 * (c : ℂ) * (K : ℂ)) * (w : ℂ) ^ 2 -
    2 * (Real.pi : ℂ) * (c : ℂ) * (w : ℂ) ^ 3

/-- The constant phase factor at the endpoint. -/
noncomputable def endPhase (c β K : ℝ) : ℂ :=
  Complex.exp (Complex.I * ((2 * Real.pi * (c * K ^ 3 - β * K ^ 2) : ℝ) : ℂ))

/-- The decay rate along the closing segment. -/
noncomputable def endRate (c β K : ℝ) : ℝ := 2 * Real.pi * K * (2 * β - 3 * c * K)

theorem endPhase_norm (c β K : ℝ) : ‖endPhase c β K‖ = 1 := by
  unfold endPhase
  rw [Complex.norm_exp, Complex.I_mul_re, Complex.ofReal_im, neg_zero, Real.exp_zero]

theorem saddle_endpoint_factor (i : ℕ) (c β K w : ℝ) :
    saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ)) =
      ((K : ℂ) - Complex.I * (w : ℂ)) ^ i * endPhase c β K *
        ((Real.exp (-(endRate c β K * w)) : ℝ) : ℂ) *
        Complex.exp (endKappa c β K w) := by
  have hAB : 2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * ((K : ℂ) - Complex.I * (w : ℂ)) ^ 3 -
        (β : ℂ) * ((K : ℂ) - Complex.I * (w : ℂ)) ^ 2) =
      Complex.I * ((2 * Real.pi * (c * K ^ 3 - β * K ^ 2) : ℝ) : ℂ) +
        ((-(endRate c β K * w) : ℝ) : ℂ) + endKappa c β K w := by
    unfold endRate endKappa
    push_cast
    linear_combination (2 * (Real.pi : ℂ) *
      ((2 * (β : ℂ) * (K : ℂ) - 3 * (c : ℂ) * (K : ℂ) ^ 2) * (w : ℂ) +
        (3 * (c : ℂ) * (K : ℂ) - (β : ℂ)) * Complex.I * (w : ℂ) ^ 2 -
        (c : ℂ) * (Complex.I ^ 2 - 1) * (w : ℂ) ^ 3)) * Complex.I_sq
  unfold saddleIntegrand endPhase
  rw [hAB, Complex.exp_add, Complex.exp_add, Complex.ofReal_exp]
  ring

/-- The Taylor-polynomial replacement of the integrand on the closing segment. -/
noncomputable def saddleEndpointPoly (i : ℕ) (c β K : ℝ) (n : ℕ) (w : ℝ) : ℂ :=
  ((K : ℂ) - Complex.I * (w : ℂ)) ^ i * endPhase c β K *
    ((Real.exp (-(endRate c β K * w)) : ℝ) : ℂ) *
    ∑ m ∈ Finset.range n, (endKappa c β K w) ^ m / (m.factorial : ℂ)

theorem saddle_endpoint_taylor_pt (i : ℕ) (c β K w : ℝ) (n : ℕ) (hn : 0 < n)
    (hκ : ‖endKappa c β K w‖ ≤ 1) :
    ‖saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ)) -
        saddleEndpointPoly i c β K n w‖ ≤
      ‖(K : ℂ) - Complex.I * (w : ℂ)‖ ^ i * Real.exp (-(endRate c β K * w)) *
        (‖endKappa c β K w‖ ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) := by
  have hdiff : saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ)) -
      saddleEndpointPoly i c β K n w =
      (((K : ℂ) - Complex.I * (w : ℂ)) ^ i * endPhase c β K *
        ((Real.exp (-(endRate c β K * w)) : ℝ) : ℂ)) *
        (Complex.exp (endKappa c β K w) -
          ∑ m ∈ Finset.range n, (endKappa c β K w) ^ m / (m.factorial : ℂ)) := by
    rw [saddle_endpoint_factor]
    unfold saddleEndpointPoly
    ring
  have hb := Complex.exp_bound hκ hn
  rw [hdiff, norm_mul]
  have hA : ‖((K : ℂ) - Complex.I * (w : ℂ)) ^ i * endPhase c β K *
      ((Real.exp (-(endRate c β K * w)) : ℝ) : ℂ)‖ =
      ‖(K : ℂ) - Complex.I * (w : ℂ)‖ ^ i * Real.exp (-(endRate c β K * w)) := by
    rw [norm_mul, norm_mul, norm_pow, endPhase_norm, mul_one, Complex.norm_real,
      Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
  rw [hA]
  exact mul_le_mul_of_nonneg_left hb (by positivity)

end ThreeTen
end DirichletDivisor
