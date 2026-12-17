module

public import DirichletDivisor.FrequencyLocalized.MordellEntireEps
public import TauCeti.Analysis.SpecialFunctions.Gamma.IntegralComplexRate

@[expose] public section

set_option linter.style.whitespace false

/-!
# Watson-type asymptotic series for `E(σ,v)` (regime `v² ≫ σ`)

For `v > 0` write `s = 2πvθ` (`Re s = 2π c v > 0`).  Expanding `e^{-πσy²}` in its Taylor series
with the *sharp* alternating remainder `|r_N(x)| ≤ x^N/N!` (`x ≥ 0`) and integrating the
monomials exactly (`∫_0^∞ y^k e^{-sy} dy = k!/s^{k+1}`, from TauCeti's complex-rate Gamma
integral) gives

  `E(σ,v) = Σ_{m<N} (-πσ)^m/m! · (2m)!/s^{2m+1} + R_N`,
  `‖R_N‖ ≤ (πσ)^N/N! · (2N)!/(Re s)^{2N+1}`.

The bound is geometric with ratio `(2N+1)/w` (`w = πv²/σ`), hence `≤ 2^{-N}/(π√2 v)`
for `4N+2 ≤ w`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set Finset

/-! ### Sharp Taylor remainder of `e^{-x}` -/

/-- Remainder of the `N`-term Taylor polynomial of `e^{-x}`. -/
noncomputable def expNegRem (N : ℕ) (x : ℝ) : ℝ :=
  Real.exp (-x) - ∑ m ∈ range N, (-x) ^ m / (m.factorial : ℝ)

theorem hasDerivAt_expNeg_poly (N : ℕ) (x : ℝ) :
    HasDerivAt (fun x : ℝ => ∑ m ∈ range (N + 1), (-x) ^ m / (m.factorial : ℝ))
      (-(∑ m ∈ range N, (-x) ^ m / (m.factorial : ℝ))) x := by
  induction N with
  | zero => simpa using hasDerivAt_const x (1 : ℝ)
  | succ N ih =>
    have hpow : HasDerivAt (fun x : ℝ => (-x) ^ (N + 1) / ((N + 1).factorial : ℝ))
        (-((-x) ^ N / (N.factorial : ℝ))) x := by
      have h1 : HasDerivAt (fun x : ℝ => (-x) ^ (N + 1))
          ((((N + 1 : ℕ) : ℝ)) * (-x) ^ N * (-1)) x := by
        have := (hasDerivAt_pow (N + 1) (-x)).comp x (hasDerivAt_neg x)
        refine HasDerivAt.congr_deriv this ?_
        simp
      have h2 := h1.div_const ((N + 1).factorial : ℝ)
      convert h2 using 1
      rw [Nat.factorial_succ]
      push_cast
      have hf : (N.factorial : ℝ) ≠ 0 := by positivity
      field_simp
    have := ih.add hpow
    convert this using 1
    · funext y
      rw [Finset.sum_range_succ _ (N + 1)]
      rfl
    · rw [Finset.sum_range_succ _ N]
      ring

theorem hasDerivAt_expNegRem_succ (N : ℕ) (x : ℝ) :
    HasDerivAt (expNegRem (N + 1)) (-(expNegRem N x)) x := by
  have h1 : HasDerivAt (fun x : ℝ => Real.exp (-x)) (-Real.exp (-x)) x := by
    have := (Real.hasDerivAt_exp (-x)).comp x (hasDerivAt_neg x)
    refine HasDerivAt.congr_deriv this ?_
    ring
  have h2 := h1.sub (hasDerivAt_expNeg_poly N x)
  unfold expNegRem
  convert h2 using 1
  ring

theorem expNegRem_succ_zero (N : ℕ) : expNegRem (N + 1) 0 = 0 := by
  unfold expNegRem
  rw [neg_zero, Real.exp_zero, Finset.sum_range_succ']
  simp

/-- **Sharp alternating Taylor remainder**: `|e^{-x} - Σ_{m<N} (-x)^m/m!| ≤ x^N/N!`, `x ≥ 0`. -/
theorem abs_expNegRem_le (N : ℕ) : ∀ x : ℝ, 0 ≤ x → |expNegRem N x| ≤ x ^ N / (N.factorial : ℝ) := by
  induction N with
  | zero =>
    intro x hx
    unfold expNegRem
    simp only [Finset.range_zero, Finset.sum_empty, sub_zero, pow_zero, Nat.factorial_zero,
      Nat.cast_one, div_one]
    rw [abs_of_pos (Real.exp_pos _)]
    exact Real.exp_le_one_iff.2 (by linarith)
  | succ N ih =>
    intro x hx
    have hderiv : ∀ t ∈ Set.uIcc (0 : ℝ) x, HasDerivAt (expNegRem (N + 1))
        (-(expNegRem N t)) t := fun t _ => hasDerivAt_expNegRem_succ N t
    have hcont : Continuous (expNegRem N) := by
      unfold expNegRem
      fun_prop
    have hint : IntervalIntegrable (fun t => -(expNegRem N t)) MeasureTheory.volume 0 x :=
      (hcont.neg).intervalIntegrable _ _
    have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint
    rw [expNegRem_succ_zero, sub_zero] at hftc
    rw [← hftc]
    have hbound : ∀ t ∈ Set.Ioc (0 : ℝ) x, ‖-(expNegRem N t)‖ ≤ t ^ N / (N.factorial : ℝ) := by
      intro t ht
      rw [norm_neg, Real.norm_eq_abs]
      exact ih t ht.1.le
    have := intervalIntegral.norm_integral_le_of_norm_le (μ := MeasureTheory.volume) hx
      (Filter.Eventually.of_forall hbound) (g := fun t => t ^ N / (N.factorial : ℝ))
      (by
        refine Continuous.intervalIntegrable ?_ _ _
        fun_prop)
    rw [Real.norm_eq_abs] at this
    refine this.trans (le_of_eq ?_)
    rw [intervalIntegral.integral_div, integral_pow]
    simp [Nat.factorial_succ]
    field_simp

/-! ### Exact moments `∫_0^∞ y^k e^{-zy} dy = k!/z^{k+1}` -/

theorem integral_pow_mul_exp_neg_mul_complex (z : ℂ) (hz : 0 < z.re) (k : ℕ) :
    ∫ y in Ioi (0 : ℝ), (y : ℂ) ^ k * Complex.exp (-(z * (y : ℂ))) =
      (k.factorial : ℂ) / z ^ (k + 1) := by
  have hs : 0 < ((k : ℂ) + 1).re := by simp; positivity
  have h := Complex.integral_cpow_mul_exp_neg_mul_Ioi_of_re_pos hs hz
  have e1 : ((k : ℂ) + 1) - 1 = (k : ℂ) := by ring
  simp_rw [e1, Complex.cpow_natCast] at h
  rw [h, show ((k : ℂ) + 1) = ((k : ℕ) : ℂ) + 1 from rfl, Complex.Gamma_nat_eq_factorial,
    Complex.cpow_neg]
  have : z ^ ((k : ℂ) + 1) = z ^ (k + 1) := by
    rw [← Complex.cpow_natCast]
    push_cast
    rfl
  rw [this, div_eq_mul_inv]

theorem integrableOn_pow_mul_exp_neg_mul_complex (z : ℂ) (hz : 0 < z.re) (k : ℕ) :
    IntegrableOn (fun y : ℝ => (y : ℂ) ^ k * Complex.exp (-(z * (y : ℂ)))) (Ioi 0) := by
  have hs : 0 < ((k : ℂ) + 1).re := by simp; positivity
  have h := Complex.integrableOn_cpow_mul_exp_neg_mul_Ioi hs hz
  have e1 : ((k : ℂ) + 1) - 1 = (k : ℂ) := by ring
  simpa [e1, Complex.cpow_natCast] using h

theorem norm_pow_mul_exp_neg (z : ℂ) (k : ℕ) {y : ℝ} (hy : 0 ≤ y) :
    ‖(y : ℂ) ^ k * Complex.exp (-(z * (y : ℂ)))‖ = y ^ k * Real.exp (-(z.re * y)) := by
  rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_of_nonneg hy, Complex.norm_exp]
  congr 2
  simp

theorem integral_real_pow_mul_exp_neg (r : ℝ) (hr : 0 < r) (k : ℕ) :
    ∫ y in Ioi (0 : ℝ), y ^ k * Real.exp (-(r * y)) = (k.factorial : ℝ) / r ^ (k + 1) := by
  have h := integral_pow_mul_exp_neg_mul_complex (r : ℂ) (by simpa using hr) k
  have hl : (∫ y in Ioi (0 : ℝ), (y : ℂ) ^ k * Complex.exp (-((r : ℂ) * (y : ℂ)))) =
      ((∫ y in Ioi (0 : ℝ), y ^ k * Real.exp (-(r * y)) : ℝ) : ℂ) := by
    rw [← integral_complex_ofReal]
    refine setIntegral_congr_fun measurableSet_Ioi (fun y _ => ?_)
    push_cast
    rfl
  rw [hl] at h
  exact_mod_cast h

theorem integrableOn_real_pow_mul_exp_neg (r : ℝ) (hr : 0 < r) (k : ℕ) :
    IntegrableOn (fun y : ℝ => y ^ k * Real.exp (-(r * y))) (Ioi 0) := by
  have h := (integrableOn_pow_mul_exp_neg_mul_complex (r : ℂ) (by simpa using hr) k).norm
  refine IntegrableOn.congr_fun
    (f := fun y : ℝ => ‖(y : ℂ) ^ k * Complex.exp (-((r : ℂ) * (y : ℂ)))‖) h
    (fun y hy => ?_) measurableSet_Ioi
  have := norm_pow_mul_exp_neg (r : ℂ) k (le_of_lt hy)
  simpa using this

end ThreeTen
end DirichletDivisor
