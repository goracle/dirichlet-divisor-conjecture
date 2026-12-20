module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleEndpointMoments
public import Mathlib.Algebra.Polynomial.Eval.Defs

@[expose] public section

set_option linter.style.whitespace false

/-!
# Endpoint evaluator (Hiary Lemma 5.5; WP C7)

The Taylor polynomial of the closing segment is `endPhase · P(w) · e^{-a w}`
for an explicit polynomial `P`, so its integral is a finite coefficient sum
of exponential moments, each within `endMomentTail` of `p!/a^{p+1}`.
-/

open Complex MeasureTheory intervalIntegral Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- `κ` as a polynomial in `w`. -/
noncomputable def endKappaP (c β K : ℝ) : ℂ[X] :=
  Polynomial.C (2 * (Real.pi : ℂ) * Complex.I * ((β : ℂ) - 3 * (c : ℂ) * (K : ℂ))) * X ^ 2 -
    Polynomial.C (2 * (Real.pi : ℂ) * (c : ℂ)) * X ^ 3

/-- The polynomial factor of the Taylor expansion on the closing segment. -/
noncomputable def endPolyP (i : ℕ) (c β K : ℝ) (n : ℕ) : ℂ[X] :=
  (Polynomial.C (K : ℂ) - Polynomial.C Complex.I * X) ^ i *
    ∑ m ∈ Finset.range n, (endKappaP c β K) ^ m * Polynomial.C ((m.factorial : ℂ)⁻¹)

theorem endKappaP_eval (c β K w : ℝ) : (endKappaP c β K).eval (w : ℂ) = endKappa c β K w := by
  unfold endKappaP endKappa
  simp only [Polynomial.eval_sub, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow,
    Polynomial.eval_X]

theorem endPolyP_eval (i : ℕ) (c β K : ℝ) (n : ℕ) (w : ℝ) :
    (endPolyP i c β K n).eval (w : ℂ) =
      ((K : ℂ) - Complex.I * (w : ℂ)) ^ i *
        ∑ m ∈ Finset.range n, (endKappa c β K w) ^ m / (m.factorial : ℂ) := by
  unfold endPolyP
  first
    | simp only [Polynomial.eval_mul, Polynomial.eval_pow, Polynomial.eval_sub,
        Polynomial.eval_C, Polynomial.eval_X, Polynomial.eval_finsetSum, endKappaP_eval,
        div_eq_mul_inv]
    | simp only [Polynomial.eval_mul, Polynomial.eval_pow, Polynomial.eval_sub,
        Polynomial.eval_C, Polynomial.eval_X, Polynomial.eval_finset_sum, endKappaP_eval,
        div_eq_mul_inv]

theorem saddleEndpointPoly_pt (i : ℕ) (c β K : ℝ) (n : ℕ) (w : ℝ) :
    saddleEndpointPoly i c β K n w =
      endPhase c β K *
        ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
          (endPolyP i c β K n).coeff p *
            (((w : ℂ) ^ p) * Complex.exp (-((endRate c β K : ℝ) : ℂ) * (w : ℂ))) := by
  have hev := endPolyP_eval i c β K n w
  have hs := Polynomial.eval_eq_sum_range (p := endPolyP i c β K n) (w : ℂ)
  have hexp : ((Real.exp (-(endRate c β K * w)) : ℝ) : ℂ) =
      Complex.exp (-((endRate c β K : ℝ) : ℂ) * (w : ℂ)) := by
    rw [Complex.ofReal_exp]
    congr 1
    push_cast
    ring
  have h1 : saddleEndpointPoly i c β K n w =
      endPhase c β K * (endPolyP i c β K n).eval (w : ℂ) *
        Complex.exp (-((endRate c β K : ℝ) : ℂ) * (w : ℂ)) := by
    unfold saddleEndpointPoly
    rw [hexp, hev]
    ring
  rw [h1, hs]
  simp only [Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl (fun p _ => ?_)
  ring

theorem saddleEndpointPoly_integral (i : ℕ) (c β K T : ℝ) (n : ℕ) :
    (∫ w in (0 : ℝ)..T, saddleEndpointPoly i c β K n w) =
      endPhase c β K *
        ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
          (endPolyP i c β K n).coeff p *
            ∫ w in (0 : ℝ)..T,
              ((w : ℂ) ^ p) * Complex.exp (-((endRate c β K : ℝ) : ℂ) * (w : ℂ)) := by
  have hint : ∀ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
      IntervalIntegrable (fun w : ℝ => (endPolyP i c β K n).coeff p *
        (((w : ℂ) ^ p) * Complex.exp (-((endRate c β K : ℝ) : ℂ) * (w : ℂ))))
      MeasureTheory.volume 0 T := by
    intro p _
    exact (by fun_prop : Continuous fun w : ℝ => (endPolyP i c β K n).coeff p *
      (((w : ℂ) ^ p) * Complex.exp (-((endRate c β K : ℝ) : ℂ) * (w : ℂ)))).intervalIntegrable _ _
  have h1 : (∫ w in (0 : ℝ)..T, saddleEndpointPoly i c β K n w) =
      ∫ w in (0 : ℝ)..T, endPhase c β K *
        ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
          (endPolyP i c β K n).coeff p *
            (((w : ℂ) ^ p) * Complex.exp (-((endRate c β K : ℝ) : ℂ) * (w : ℂ))) :=
    intervalIntegral.integral_congr (fun w _ => saddleEndpointPoly_pt i c β K n w)
  rw [h1, intervalIntegral.integral_const_mul]
  congr 1
  have hfs := by
    first
      | exact intervalIntegral.integral_finsetSum hint
      | exact intervalIntegral.integral_finset_sum hint
  rw [hfs]
  refine Finset.sum_congr rfl (fun p _ => ?_)
  rw [intervalIntegral.integral_const_mul]

/-- **Endpoint evaluator.**  The integral of the Taylor polynomial equals the
explicit moment sum up to the coefficient-weighted moment tails. -/
theorem saddleEndpointPoly_eval_error (i : ℕ) (c β K T : ℝ) (n : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hcK : |c| * K ≤ β / 3) (hT : 0 ≤ T) :
    ‖(∫ w in (0 : ℝ)..T, saddleEndpointPoly i c β K n w) -
        endPhase c β K *
          ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
            (endPolyP i c β K n).coeff p * ((endMomentFull (endRate c β K) p : ℝ) : ℂ)‖ ≤
      ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
        ‖(endPolyP i c β K n).coeff p‖ * endMomentTail (endRate c β K) T p := by
  have hb : 0 < Real.pi * β * K := mul_pos (mul_pos Real.pi_pos hβ) hK
  have ha : 0 < endRate c β K := lt_of_lt_of_le hb (endRate_ge c β K hβ hK hcK)
  rw [saddleEndpointPoly_integral, ← mul_sub, norm_mul, endPhase_norm, one_mul,
    ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun p _ => ?_))
  rw [← mul_sub, norm_mul]
  exact mul_le_mul_of_nonneg_left (endMoment_sub_full _ T ha hT p) (norm_nonneg _)

end ThreeTen
end DirichletDivisor
