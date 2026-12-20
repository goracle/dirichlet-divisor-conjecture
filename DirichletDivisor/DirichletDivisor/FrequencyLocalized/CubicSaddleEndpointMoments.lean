module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleEndpointMain
public import DirichletDivisor.FrequencyLocalized.CubicContourShift

@[expose] public section

set_option linter.style.whitespace false

/-!
# Exact exponential moments for the endpoint evaluator (Hiary Lemma 5.5; WP C7)

`∫_0^T w^p e^{-a w} dw` differs from `p!/a^{p+1}` by at most an explicit
recursion `endMomentTail`, for real `a > 0`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The full moment `∫_0^∞ w^p e^{-a w} dw = p!/a^{p+1}`. -/
noncomputable def endMomentFull (a : ℝ) (p : ℕ) : ℝ := (p.factorial : ℝ) / a ^ (p + 1)

/-- Bound for the truncation error of the `p`-th exponential moment. -/
noncomputable def endMomentTail (a T : ℝ) : ℕ → ℝ
  | 0 => Real.exp (-(a * T)) / a
  | (p + 1) =>
      (T ^ (p + 1) * Real.exp (-(a * T)) + ((p : ℝ) + 1) * endMomentTail a T p) / a

theorem endMoment_sub_full (a T : ℝ) (ha : 0 < a) (hT : 0 ≤ T) (p : ℕ) :
    ‖(∫ w in (0 : ℝ)..T, ((w : ℂ) ^ p) * Complex.exp (-(a : ℂ) * (w : ℂ))) -
        ((endMomentFull a p : ℝ) : ℂ)‖ ≤ endMomentTail a T p := by
  have ha' : (a : ℂ) ≠ 0 := by exact_mod_cast ha.ne'
  have hE : ‖Complex.exp (-(a : ℂ) * (T : ℂ))‖ = Real.exp (-(a * T)) := by
    have : (-(a : ℂ) * (T : ℂ)) = ((-(a * T) : ℝ) : ℂ) := by push_cast; ring
    rw [this, ← Complex.ofReal_exp, Complex.norm_real, Real.norm_eq_abs,
      abs_of_pos (Real.exp_pos _)]
  induction p with
  | zero =>
    have h0 := exp_moment_zero (a : ℂ) ha' T
    have h1 : (∫ w in (0 : ℝ)..T, ((w : ℂ) ^ 0) * Complex.exp (-(a : ℂ) * (w : ℂ))) =
        ∫ w in (0 : ℝ)..T, Complex.exp (-(a : ℂ) * (w : ℂ)) := by
      simp only [pow_zero, one_mul]
    rw [h1, h0]
    have h2 : (1 - Complex.exp (-(a : ℂ) * (T : ℂ))) / (a : ℂ) - ((endMomentFull a 0 : ℝ) : ℂ) =
        -(Complex.exp (-(a : ℂ) * (T : ℂ)) / (a : ℂ)) := by
      unfold endMomentFull
      push_cast
      field_simp
      ring
    rw [h2, norm_neg, norm_div, hE, Complex.norm_real, Real.norm_eq_abs, abs_of_pos ha]
    simp [endMomentTail]
  | succ p ih =>
    have hrec := exp_moment_rec (a : ℂ) ha' p T
    have hf : ((endMomentFull a (p + 1) : ℝ) : ℂ) =
        (((p : ℂ) + 1) / (a : ℂ)) * ((endMomentFull a p : ℝ) : ℂ) := by
      unfold endMomentFull
      push_cast [Nat.factorial_succ]
      field_simp
      try ring
    have hdiff : (∫ w in (0 : ℝ)..T, ((w : ℂ) ^ (p + 1)) * Complex.exp (-(a : ℂ) * (w : ℂ))) -
        ((endMomentFull a (p + 1) : ℝ) : ℂ) =
        -((T : ℂ) ^ (p + 1) * Complex.exp (-(a : ℂ) * (T : ℂ))) / (a : ℂ) +
          (((p : ℂ) + 1) / (a : ℂ)) *
            ((∫ w in (0 : ℝ)..T, ((w : ℂ) ^ p) * Complex.exp (-(a : ℂ) * (w : ℂ))) -
              ((endMomentFull a p : ℝ) : ℂ)) := by
      rw [hrec, hf]
      ring
    rw [hdiff]
    refine (norm_add_le _ _).trans ?_
    have hA : ‖-((T : ℂ) ^ (p + 1) * Complex.exp (-(a : ℂ) * (T : ℂ))) / (a : ℂ)‖ =
        T ^ (p + 1) * Real.exp (-(a * T)) / a := by
      rw [norm_div, norm_neg, norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs,
        abs_of_nonneg hT, hE, Complex.norm_real, Real.norm_eq_abs, abs_of_pos ha]
    have hB : ‖(((p : ℂ) + 1) / (a : ℂ)) *
        ((∫ w in (0 : ℝ)..T, ((w : ℂ) ^ p) * Complex.exp (-(a : ℂ) * (w : ℂ))) -
          ((endMomentFull a p : ℝ) : ℂ))‖ ≤ ((p : ℝ) + 1) / a * endMomentTail a T p := by
      rw [norm_mul, norm_div, Complex.norm_real, Real.norm_eq_abs, abs_of_pos ha]
      have hp : ‖((p : ℂ) + 1)‖ = (p : ℝ) + 1 := by
        have : ((p : ℂ) + 1) = (((p : ℝ) + 1 : ℝ) : ℂ) := by push_cast; ring
        rw [this, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      rw [hp]
      exact mul_le_mul_of_nonneg_left ih (by positivity)
    rw [hA]
    have : endMomentTail a T (p + 1) = T ^ (p + 1) * Real.exp (-(a * T)) / a +
        ((p : ℝ) + 1) / a * endMomentTail a T p := by
      simp only [endMomentTail]
      ring
    rw [this]
    linarith

end ThreeTen
end DirichletDivisor
