module

public import DirichletDivisor.FrequencyLocalized.HighBandKernelTrapezoid
public import DirichletDivisor.FrequencyLocalized.HighBandKernelAliasTail
public import DirichletDivisor.FrequencyLocalized.HighBandKernelGridApproximation

@[expose] public section

/-!
# Quantitative error of the high-band periodic trapezoidal rule

The finite-sample Fourier identity leaves only coefficients at indices
divisible by the sample count.  The coefficient formula identifies these
with complex-kernel aliases spaced by 3M/4.  The stretched-exponential
complex Fourier decay then gives an explicit exponentially small
trapezoidal error.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The positive and negative noncentral coefficient sequences are summable
because the full periodic Fourier coefficient sequence is summable and
multiplication by a nonzero sample count is injective. -/
private theorem highBandKernelIntegerAlias_positive_summable
    (M : ℕ) (hM : 0 < M) (ξ : ℝ) :
    Summable (fun n : ℕ+ =>
      highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * (n : ℤ))) := by
  have hcoeff := highBandKernelPeriodicFourierCoeff_summable ξ
  have hMne : (M : ℤ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  have hinj : Function.Injective
      (fun n : ℕ+ => (M : ℤ) * (n : ℤ)) := by
    intro a b hab
    have h := mul_left_cancel₀ hMne hab
    exact_mod_cast h
  exact hcoeff.comp_injective hinj

private theorem highBandKernelIntegerAlias_negative_summable
    (M : ℕ) (hM : 0 < M) (ξ : ℝ) :
    Summable (fun n : ℕ+ =>
      highBandKernelPeriodicFourierCoeff ξ (-((M : ℤ) * (n : ℤ)))) := by
  have hcoeff := highBandKernelPeriodicFourierCoeff_summable ξ
  have hMne : (M : ℤ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  have hinj : Function.Injective
      (fun n : ℕ+ => -((M : ℤ) * (n : ℤ))) := by
    intro a b hab
    have hneg := neg_inj.mp hab
    have h := mul_left_cancel₀ hMne hneg
    exact_mod_cast h
  exact hcoeff.comp_injective hinj

/-- The positive aliases are bounded by 3/4 times the positive half of the
paired complex-kernel alias series. -/
private theorem highBandKernelPositiveAlias_norm_le
    (M : ℕ) (hM : 0 < M) (ξ : ℝ) :
    ‖∑' n : ℕ+,
        highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * (n : ℤ))‖ ≤
      (3 / 4 : ℝ) *
        (∑' n : ℕ,
          ‖highBandKernelComplexFourier
            (ξ - ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖) := by
  have hcoeff := highBandKernelIntegerAlias_positive_summable M hM ξ
  have hpnorm := hcoeff.norm
  have hterm : ∀ n : ℕ+,
      ‖highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * (n : ℤ))‖ =
        (3 / 4 : ℝ) *
          ‖highBandKernelComplexFourier
            (ξ - ((3 / 4 : ℝ) * (M : ℝ)) * (n : ℝ))‖ := by
    intro n
    have e : ξ - (3 / 4 : ℝ) * (((M : ℤ) * (n : ℤ) : ℤ) : ℝ) =
        ξ - ((3 / 4 : ℝ) * (M : ℝ)) * (n : ℝ) := by
      push_cast; ring
    rw [highBandKernelPeriodicFourierCoeff_eq, e]
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 4)]
  have hequiv :
      (∑' n : ℕ+,
        ‖highBandKernelComplexFourier
          (ξ - ((3 / 4 : ℝ) * (M : ℝ)) * (n : ℝ))‖) =
      (∑' n : ℕ,
        ‖highBandKernelComplexFourier
          (ξ - ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖) := by
    have h := tsum_pnat_eq_tsum_succ (f := fun m : ℕ =>
      ‖highBandKernelComplexFourier
        (ξ - ((3 / 4 : ℝ) * (M : ℝ)) * (m : ℝ))‖)
    exact h.trans (tsum_congr fun n => by
      show ‖highBandKernelComplexFourier
          (ξ - ((3 / 4 : ℝ) * (M : ℝ)) * ((n + 1 : ℕ) : ℝ))‖ =
        ‖highBandKernelComplexFourier
          (ξ - ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖
      rw [mul_comm ((3 / 4 : ℝ) * (M : ℝ))])
  calc
    ‖∑' n : ℕ+,
        highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * (n : ℤ))‖
      ≤ ∑' n : ℕ+,
          ‖highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * (n : ℤ))‖ :=
        norm_tsum_le_tsum_norm hpnorm
    _ = (3 / 4 : ℝ) *
          ∑' n : ℕ+,
            ‖highBandKernelComplexFourier
              (ξ - ((3 / 4 : ℝ) * (M : ℝ)) * (n : ℝ))‖ := by
        rw [← tsum_mul_left]
        apply tsum_congr
        intro n
        exact hterm n
    _ = (3 / 4 : ℝ) *
          ∑' n : ℕ,
            ‖highBandKernelComplexFourier
              (ξ - ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖ := by
        rw [hequiv]

/-- The negative aliases are bounded by 3/4 times the negative half of the
paired complex-kernel alias series. -/
private theorem highBandKernelNegativeAlias_norm_le
    (M : ℕ) (hM : 0 < M) (ξ : ℝ) :
    ‖∑' n : ℕ+,
        highBandKernelPeriodicFourierCoeff ξ (-((M : ℤ) * (n : ℤ)))‖ ≤
      (3 / 4 : ℝ) *
        (∑' n : ℕ,
          ‖highBandKernelComplexFourier
            (ξ + ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖) := by
  have hcoeff := highBandKernelIntegerAlias_negative_summable M hM ξ
  have hterm : ∀ n : ℕ+,
      ‖highBandKernelPeriodicFourierCoeff ξ (-((M : ℤ) * (n : ℤ)))‖ =
        (3 / 4 : ℝ) *
          ‖highBandKernelComplexFourier
            (ξ + ((3 / 4 : ℝ) * (M : ℝ)) * (n : ℝ))‖ := by
    intro n
    have e : ξ - (3 / 4 : ℝ) * ((-((M : ℤ) * (n : ℤ)) : ℤ) : ℝ) =
        ξ + ((3 / 4 : ℝ) * (M : ℝ)) * (n : ℝ) := by
      push_cast; ring
    rw [highBandKernelPeriodicFourierCoeff_eq, e]
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 4)]
  have hpnorm := hcoeff.norm
  have hequiv :
      (∑' n : ℕ+,
        ‖highBandKernelComplexFourier
          (ξ + ((3 / 4 : ℝ) * (M : ℝ)) * (n : ℝ))‖) =
      (∑' n : ℕ,
        ‖highBandKernelComplexFourier
          (ξ + ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖) := by
    have h := tsum_pnat_eq_tsum_succ (f := fun m : ℕ =>
      ‖highBandKernelComplexFourier
        (ξ + ((3 / 4 : ℝ) * (M : ℝ)) * (m : ℝ))‖)
    exact h.trans (tsum_congr fun n => by
      show ‖highBandKernelComplexFourier
          (ξ + ((3 / 4 : ℝ) * (M : ℝ)) * ((n + 1 : ℕ) : ℝ))‖ =
        ‖highBandKernelComplexFourier
          (ξ + ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖
      rw [mul_comm ((3 / 4 : ℝ) * (M : ℝ))])
  calc
    ‖∑' n : ℕ+,
        highBandKernelPeriodicFourierCoeff ξ (-((M : ℤ) * (n : ℤ)))‖
      ≤ ∑' n : ℕ+,
          ‖highBandKernelPeriodicFourierCoeff ξ (-((M : ℤ) * (n : ℤ)))‖ :=
        norm_tsum_le_tsum_norm hpnorm
    _ = (3 / 4 : ℝ) *
          ∑' n : ℕ+,
            ‖highBandKernelComplexFourier
              (ξ + ((3 / 4 : ℝ) * (M : ℝ)) * (n : ℝ))‖ := by
        rw [← tsum_mul_left]
        apply tsum_congr
        intro n
        exact hterm n
    _ = (3 / 4 : ℝ) *
          ∑' n : ℕ,
            ‖highBandKernelComplexFourier
              (ξ + ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖ := by
        rw [hequiv]

/-- The normalized trapezoidal estimate is exactly the total noncentral
Fourier alias magnitude. -/
theorem highBandKernelTrapezoidValue_error_le_aliasSeries
    (M : ℕ) (hM : 0 < M) (U : ℝ)
    (hU : 0 ≤ U)
    (hperiod : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ))
    (ξ : ℝ) (hfrequency : |ξ| ≤ U)
    (hscale :
      8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ))) :
    |highBandKernel ξ - highBandKernelTrapezoidValue M ξ| ≤
      highBandKernelAliasPairSeries
        ((3 / 4 : ℝ) * (M : ℝ)) ξ := by
  let pos : ℂ := ∑' n : ℕ+,
    highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * (n : ℤ))
  let neg : ℂ := ∑' n : ℕ+,
    highBandKernelPeriodicFourierCoeff ξ (-((M : ℤ) * (n : ℤ)))
  have hsplit := highBandKernelIntegerAliasSplit M hM ξ
  have hdiscrete :
      highBandKernelDiscreteMean M ξ =
        highBandKernelPeriodicFourierCoeff ξ 0 + pos + neg := by
    rw [highBandKernelDiscreteMean_eq_integer_alias_tsum M hM ξ]
    simpa [pos, neg] using hsplit
  have hzero :
      highBandKernelPeriodicFourierCoeff ξ 0 =
        ((3 / 4 : ℝ) : ℂ) * highBandKernelComplexFourier ξ := by
    rw [highBandKernelPeriodicFourierCoeff_eq]
    simp
  have hcomplex :
      ((4 / 3 : ℝ) : ℂ) * highBandKernelDiscreteMean M ξ -
          highBandKernelComplexFourier ξ =
        ((4 / 3 : ℝ) : ℂ) * (pos + neg) := by
    have h43 : ((4 / 3 : ℝ) : ℂ) * ((3 / 4 : ℝ) : ℂ) = 1 := by
      push_cast; norm_num
    rw [hdiscrete, hzero]
    linear_combination (highBandKernelComplexFourier ξ) * h43
  have hpos := highBandKernelPositiveAlias_norm_le M hM ξ
  have hneg := highBandKernelNegativeAlias_norm_le M hM ξ
  have hpairSummable :=
    highBandKernelAliasPair_summable
      ((3 / 4 : ℝ) * (M : ℝ)) U ξ
      (by positivity) hU hperiod hfrequency hscale
  have hminusSummable : Summable (fun n : ℕ =>
      ‖highBandKernelComplexFourier
        (ξ - ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖) :=
    Summable.of_norm_bounded hpairSummable (fun n => by
      have hminus := norm_nonneg
        (highBandKernelComplexFourier
          (ξ - ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ))))
      have hplus := norm_nonneg
        (highBandKernelComplexFourier
          (ξ + ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ))))
      calc
        ‖‖highBandKernelComplexFourier
            (ξ - ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖‖
            = ‖highBandKernelComplexFourier
                (ξ - ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖ := by simp
        _ ≤ ‖highBandKernelComplexFourier
              (ξ - ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖ +
            ‖highBandKernelComplexFourier
              (ξ + ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖ :=
          le_add_of_nonneg_right hplus
        _ = highBandKernelAliasPair ((3 / 4 : ℝ) * (M : ℝ)) ξ n := rfl)
  have hplusSummable : Summable (fun n : ℕ =>
      ‖highBandKernelComplexFourier
        (ξ + ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖) :=
    Summable.of_norm_bounded hpairSummable (fun n => by
      have hminus := norm_nonneg
        (highBandKernelComplexFourier
          (ξ - ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ))))
      calc
        ‖‖highBandKernelComplexFourier
            (ξ + ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖‖
            = ‖highBandKernelComplexFourier
                (ξ + ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖ := by simp
        _ ≤ ‖highBandKernelComplexFourier
              (ξ - ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖ +
            ‖highBandKernelComplexFourier
              (ξ + ((n + 1 : ℕ) : ℝ) * ((3 / 4 : ℝ) * (M : ℝ)))‖ :=
          le_add_of_nonneg_left hminus
        _ = highBandKernelAliasPair ((3 / 4 : ℝ) * (M : ℝ)) ξ n := rfl)
  have haliasEq :
      (∑' n : ℕ,
          ‖highBandKernelComplexFourier
            (ξ - ((n + 1 : ℕ) : ℝ) *
              ((3 / 4 : ℝ) * (M : ℝ)))‖) +
      (∑' n : ℕ,
          ‖highBandKernelComplexFourier
            (ξ + ((n + 1 : ℕ) : ℝ) *
              ((3 / 4 : ℝ) * (M : ℝ)))‖) =
        highBandKernelAliasPairSeries
          ((3 / 4 : ℝ) * (M : ℝ)) ξ := by
    unfold highBandKernelAliasPairSeries highBandKernelAliasPair
    rw [← Summable.tsum_add hminusSummable hplusSummable]
  have hnorm :
      ‖((4 / 3 : ℝ) : ℂ) * (pos + neg)‖ ≤
        highBandKernelAliasPairSeries
          ((3 / 4 : ℝ) * (M : ℝ)) ξ := by
    calc
      ‖((4 / 3 : ℝ) : ℂ) * (pos + neg)‖
        = (4 / 3 : ℝ) * ‖pos + neg‖ := by
          rw [norm_mul, Complex.norm_real,
            Real.norm_eq_abs, abs_of_nonneg (by norm_num)]
      _ ≤ (4 / 3 : ℝ) * (‖pos‖ + ‖neg‖) :=
        mul_le_mul_of_nonneg_left (norm_add_le pos neg) (by norm_num)
      _ ≤ (4 / 3 : ℝ) *
          ((3 / 4 : ℝ) *
            ((∑' n : ℕ,
                ‖highBandKernelComplexFourier
                  (ξ - ((n + 1 : ℕ) : ℝ) *
                    ((3 / 4 : ℝ) * (M : ℝ)))‖) +
              (∑' n : ℕ,
                ‖highBandKernelComplexFourier
                  (ξ + ((n + 1 : ℕ) : ℝ) *
                    ((3 / 4 : ℝ) * (M : ℝ)))‖))) := by
          exact mul_le_mul_of_nonneg_left
            (le_trans (add_le_add hpos hneg) (le_of_eq (by ring))) (by norm_num)
      _ = highBandKernelAliasPairSeries
          ((3 / 4 : ℝ) * (M : ℝ)) ξ := by
          rw [haliasEq]
          ring
  have hreal :
      highBandKernel ξ - highBandKernelTrapezoidValue M ξ =
        ((highBandKernelComplexFourier ξ -
          ((4 / 3 : ℝ) : ℂ) * highBandKernelDiscreteMean M ξ).re) := by
    have hreal0 : highBandKernel ξ = (highBandKernelComplexFourier ξ).re := by
      rw [highBandKernel_eq_complex_re]
      rfl
    rw [hreal0, highBandKernelTrapezoidValue, Complex.sub_re, Complex.re_ofReal_mul]
    try ring
  calc
    |highBandKernel ξ - highBandKernelTrapezoidValue M ξ|
      = |(highBandKernelComplexFourier ξ -
          ((4 / 3 : ℝ) : ℂ) * highBandKernelDiscreteMean M ξ).re| := by
            rw [hreal]
    _ ≤ ‖highBandKernelComplexFourier ξ -
          ((4 / 3 : ℝ) : ℂ) * highBandKernelDiscreteMean M ξ‖ :=
      Complex.abs_re_le_norm _
    _ = ‖((4 / 3 : ℝ) : ℂ) * highBandKernelDiscreteMean M ξ -
          highBandKernelComplexFourier ξ‖ := by
            rw [norm_sub_rev]
    _ ≤ highBandKernelAliasPairSeries
        ((3 / 4 : ℝ) * (M : ℝ)) ξ := by
      rw [hcomplex]
      exact hnorm

/-- Explicit exponentially small trapezoidal error, conditional on the
sample period dominating the interior frequency window. -/
theorem highBandKernelTrapezoidValue_error_le_exp
    (M : ℕ) (hM : 0 < M) (U ξ : ℝ)
    (hU : 0 ≤ U)
    (hperiod : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ))
    (hfrequency : |ξ| ≤ U)
    (hscale :
      8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ))) :
    |highBandKernel ξ - highBandKernelTrapezoidValue M ξ| ≤
      2 * highBandAliasFourierConstant *
        Real.exp (-highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)) / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
  exact (highBandKernelTrapezoidValue_error_le_aliasSeries
      M hM U hU hperiod ξ hfrequency hscale).trans
    (highBandKernelAliasPairSeries_le
      ((3 / 4 : ℝ) * (M : ℝ)) U ξ
      (by positivity) hU hperiod hfrequency hscale)



/-- The alias scale at spacing `3M/4` is exactly `√M / 2`. -/
theorem highBandAliasScale_three_quarter (M : ℕ) :
    highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)) = Real.sqrt (M : ℝ) / 2 := by
  unfold highBandAliasScale highBandAliasDecayConstant
  have h6 : Real.sqrt 6 ≠ 0 := by positivity
  have hs : Real.sqrt ((3 / 4 : ℝ) * (M : ℝ) / 2) =
      Real.sqrt 6 * Real.sqrt (M : ℝ) / 4 := by
    rw [show (3 / 4 : ℝ) * (M : ℝ) / 2 = (Real.sqrt 6 * Real.sqrt (M : ℝ) / 4) ^ 2 by
      rw [div_pow, mul_pow, Real.sq_sqrt (by norm_num), Real.sq_sqrt (Nat.cast_nonneg M)]
      ring]
    exact Real.sqrt_sq (by positivity)
  rw [hs]
  field_simp
  try ring

/-- Square-root-exponential trapezoid error once `M ≥ 256` and the window fits. -/
theorem highBandKernelTrapezoidValue_error_le_exp_sqrt
    (M : ℕ) (hM : 256 ≤ M) (U ξ : ℝ)
    (hU : 0 ≤ U) (hwindow : 8 * U ≤ 3 * (M : ℝ)) (hfreq : |ξ| ≤ U) :
    |highBandKernel ξ - highBandKernelTrapezoidValue M ξ| ≤
      2 * highBandAliasFourierConstant * Real.exp (-Real.sqrt (M : ℝ) / 4) *
        (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
  have hMpos : 0 < M := by omega
  have hscaleEq := highBandAliasScale_three_quarter M
  have h256 : (256 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM
  have h16 : (16 : ℝ) ≤ Real.sqrt (M : ℝ) := by
    have h1 : Real.sqrt (256 : ℝ) = 16 := by
      rw [show (256 : ℝ) = 16 ^ 2 by norm_num]
      exact Real.sqrt_sq (by norm_num)
    calc (16 : ℝ) = Real.sqrt 256 := h1.symm
      _ ≤ Real.sqrt (M : ℝ) := Real.sqrt_le_sqrt h256
  have hA : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)) := by
    rw [hscaleEq]; linarith
  have hperiod : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ) := by linarith
  have h := highBandKernelTrapezoidValue_error_le_exp M hMpos U ξ hU hperiod hfreq hA
  rw [hscaleEq, show -(Real.sqrt (M : ℝ) / 2) / 2 = -Real.sqrt (M : ℝ) / 4 by ring] at h
  exact h

/-- The periodic trapezoidal rule, applied uniformly to every actual
high-band dyadic interior contribution, has an exponentially small total
error.  The same once-per-product pair set controls every band. -/
theorem highBandDyadicInteriorPairSet_trapezoid_error
    (N Y : ℕ) (U H : ℝ) (J M : ℕ)
    (hH : 0 < H) (hU : 0 ≤ U)
    (hM : 256 ≤ M) (hwindow : 8 * U ≤ 3 * (M : ℝ)) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandKernelTrapezoidValue M))| ≤
      (J : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H) *
            (2 * highBandAliasFourierConstant *
              Real.exp (-Real.sqrt (M : ℝ) / 4) *
                (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) := by
  have hMpos : 0 < M := by omega
  let ε : ℝ :=
    2 * highBandAliasFourierConstant *
      Real.exp (-Real.sqrt (M : ℝ) / 4) *
        (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))
  have hS : 0 ≤ ∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹) :=
    tsum_nonneg (fun n => by positivity)
  have hε : 0 ≤ ε :=
    mul_nonneg (mul_nonneg (mul_nonneg (by norm_num)
      highBandAliasFourierConstant_pos.le) (Real.exp_pos _).le) hS
  apply highBandDyadicInteriorPairSet_approx_error
    N Y U H ε J (highBandKernelTrapezoidValue M) hH hε
  intro j hj p hp
  have hT : 0 < H * (2 : ℝ) ^ (j + 1) := by positivity
  have hfreq := highBandBandInteriorPairSet_frequency_abs_le
    N Y U H (H * (2 : ℝ) ^ (j + 1)) hT hU hp
  have hpoint :=
    highBandKernelTrapezoidValue_error_le_exp_sqrt
      M hM U
      ((H * (2 : ℝ) ^ (j + 1) / (p.1 : ℝ)) *
        ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)))
      hU hwindow hfreq
  exact hpoint



/-- Canonical sample count for the dyadic high-band sum. The larger
constant than the single-kernel 1/N rule leaves room for the total number of
once-per-product pair contributions. -/
noncomputable def highBandKernelDyadicNodeCount (N : ℝ) : ℕ :=
  Nat.ceil (256 * (Real.log N) ^ 2)

/-- The canonical dyadic node count is at least its logarithmic budget. -/
theorem highBandKernelDyadicNodeCount_lower (N : ℝ) :
    256 * (Real.log N) ^ 2 ≤
      (highBandKernelDyadicNodeCount N : ℝ) :=
  Nat.le_ceil _

/-- With the canonical ceil(256 log² N) nodes, the actual dyadic
high-band interior is approximated with the explicit shared-pair-set error.
The factorization pair set is charged once, not once per band. -/
theorem highBandDyadicInteriorPairSet_trapezoid_error_canonical
    (N Y : ℕ) (H : ℝ) (J : ℕ)
    (hN : highBandKernelTrapezoidN0 ≤ (N : ℝ))
    (hH : 0 < H) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandKernelTrapezoidValue (highBandKernelDyadicNodeCount N)))| ≤
      (J : ℝ) *
        ((highBandFactorizationPairSet N Y
          (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) *
          ((Y : ℝ) / H) *
            (2 * highBandAliasFourierConstant *
              Real.exp
                (-Real.sqrt (highBandKernelDyadicNodeCount N : ℝ) / 4) *
              (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) := by
  have hNexp : Real.exp 2 ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hN
  have hlog : 2 ≤ Real.log (N : ℝ) := by
    have h := Real.log_le_log (Real.exp_pos 2) hNexp
    simpa using h
  have hlog0 : 0 ≤ Real.log (N : ℝ) := by linarith
  have hMlower := highBandKernelDyadicNodeCount_lower (N : ℝ)
  have hMreal :
      (256 : ℝ) ≤ (highBandKernelDyadicNodeCount (N : ℝ) : ℝ) := by
    calc
      (256 : ℝ) ≤ 256 * (Real.log (N : ℝ)) ^ 2 := by nlinarith
      _ ≤ (highBandKernelDyadicNodeCount (N : ℝ) : ℝ) := hMlower
  have hM : 256 ≤ highBandKernelDyadicNodeCount (N : ℝ) := by
    exact_mod_cast hMreal
  have hwindow :
      8 * (9 * (Real.log (N : ℝ)) ^ 2) ≤
        3 * (highBandKernelDyadicNodeCount (N : ℝ) : ℝ) := by
    calc
      8 * (9 * (Real.log (N : ℝ)) ^ 2)
          = 72 * (Real.log (N : ℝ)) ^ 2 := by ring
      _ ≤ 768 * (Real.log (N : ℝ)) ^ 2 := by nlinarith [sq_nonneg (Real.log (N : ℝ))]
      _ ≤ 3 * (highBandKernelDyadicNodeCount (N : ℝ) : ℝ) := by
        nlinarith [hMlower]
  exact highBandDyadicInteriorPairSet_trapezoid_error
    N Y (9 * (Real.log (N : ℝ)) ^ 2) H J
    (highBandKernelDyadicNodeCount N)
    hH (mul_nonneg (by norm_num) (sq_nonneg _)) hM hwindow



/-- Once the shared dyadic pair budget is at most N, the canonical
ceil(256 log² N) trapezoidal rule makes the total interior discretization
error at most 1/N. This isolates the remaining arithmetic counting input:
J * |P_common| * Y/H <= N. -/
theorem highBandDyadicInteriorPairSet_trapezoid_error_le_inv_of_pair_budget
    (N Y : ℕ) (H : ℝ) (J : ℕ)
    (hN : highBandKernelTrapezoidN0 ≤ (N : ℝ))
    (hH : 0 < H)
    (hBudget :
      (J : ℝ) *
        ((highBandFactorizationPairSet N Y
          (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) *
          ((Y : ℝ) / H) ≤ (N : ℝ)) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandKernelTrapezoidValue (highBandKernelDyadicNodeCount N)))| ≤
      1 / (N : ℝ) := by
  have hNexp : Real.exp 2 ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hN
  have hNpos : 0 < (N : ℝ) := lt_of_lt_of_le (Real.exp_pos 2) hNexp
  have hlog : 2 ≤ Real.log (N : ℝ) := by
    have h := Real.log_le_log (Real.exp_pos 2) hNexp
    simpa using h
  have hMlower := highBandKernelDyadicNodeCount_lower (N : ℝ)
  have hroot : 4 * Real.log (N : ℝ) ≤
      Real.sqrt (highBandKernelDyadicNodeCount N : ℝ) := by
    have hsq :
        16 * (Real.log (N : ℝ)) ^ 2 ≤
          (highBandKernelDyadicNodeCount N : ℝ) := by
      calc
        16 * (Real.log (N : ℝ)) ^ 2 ≤
            256 * (Real.log (N : ℝ)) ^ 2 := by nlinarith [sq_nonneg (Real.log (N : ℝ))]
        _ ≤ (highBandKernelDyadicNodeCount N : ℝ) := hMlower
    have hsqrt := Real.sqrt_le_sqrt hsq
    have hsqroot :
        Real.sqrt (16 * (Real.log (N : ℝ)) ^ 2) =
          4 * Real.log (N : ℝ) := by
      rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 16),
        Real.sqrt_sq_eq_abs, abs_of_nonneg (by linarith : 0 ≤ Real.log (N : ℝ))]
      norm_num
    rw [hsqroot] at hsqrt
    exact hsqrt
  let B : ℝ :=
    (J : ℝ) *
      ((highBandFactorizationPairSet N Y
        (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) *
        ((Y : ℝ) / H)
  let A : ℝ :=
    2 * highBandAliasFourierConstant *
      (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))
  let E : ℝ :=
    Real.exp (-Real.sqrt (highBandKernelDyadicNodeCount N : ℝ) / 4)
  have hB : B ≤ (N : ℝ) := by simpa [B] using hBudget
  have hA0 : 0 ≤ A :=
    mul_nonneg (mul_nonneg (by norm_num) highBandAliasFourierConstant_pos.le)
      (tsum_nonneg (fun n => by positivity))
  have hE0 : 0 ≤ E := by
    dsimp [E]
    exact Real.exp_nonneg _
  have hA : A ≤ (N : ℝ) := by
    have hP :
        highBandKernelTrapezoidPrecisionConstant ≤ (N : ℝ) :=
      le_trans (le_max_right _ _) hN
    have hP' :
        1 + 2 * highBandAliasFourierConstant *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ≤ (N : ℝ) := by
      simpa [highBandKernelTrapezoidPrecisionConstant] using hP
    dsimp [A]
    linarith
  have hE :
      E ≤ (N : ℝ) ^ (-4 : ℝ) := by
    dsimp [E]
    calc
      Real.exp (-Real.sqrt (highBandKernelDyadicNodeCount N : ℝ) / 4)
          ≤ Real.exp (-4 * Real.log (N : ℝ)) :=
            Real.exp_le_exp.mpr (by nlinarith [hroot])
      _ = (N : ℝ) ^ (-4 : ℝ) := by
            rw [Real.rpow_def_of_pos hNpos]
            congr 1
            ring
  have hquad :=
    highBandDyadicInteriorPairSet_trapezoid_error_canonical
      N Y H J hN hH
  have hquad' :
      |(∑ j ∈ Finset.range J,
          ∑ p ∈ highBandBandInteriorPairSet N Y
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (H * (2 : ℝ) ^ (j + 1)),
            highBandPairKernelContribution (N : ℝ)
              (H * (2 : ℝ) ^ (j + 1)) p) -
        (∑ j ∈ Finset.range J,
          ∑ p ∈ highBandBandInteriorPairSet N Y
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (H * (2 : ℝ) ^ (j + 1)),
            highBandPairKernelApproxContribution (N : ℝ)
              (H * (2 : ℝ) ^ (j + 1)) p
              (highBandKernelTrapezoidValue (highBandKernelDyadicNodeCount N)))| ≤
        B * (A * E) := by
    calc
      _ ≤ B *
          (2 * highBandAliasFourierConstant *
            Real.exp (-Real.sqrt (highBandKernelDyadicNodeCount N : ℝ) / 4) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) := hquad
      _ = B * (A * E) := by
        dsimp [A, E, B]
        ring
  have hmain : B * (A * E) ≤ (N : ℝ) ^ 2 * (N : ℝ) ^ (-4 : ℝ) := by
    calc
      B * (A * E) ≤ (N : ℝ) * (A * E) :=
        mul_le_mul_of_nonneg_right hB (mul_nonneg hA0 hE0)
      _ ≤ (N : ℝ) * ((N : ℝ) * E) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_right hA hE0)
          (le_of_lt hNpos)
      _ ≤ (N : ℝ) * ((N : ℝ) * (N : ℝ) ^ (-4 : ℝ)) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_left hE (le_of_lt hNpos))
          (le_of_lt hNpos)
      _ = (N : ℝ) ^ 2 * (N : ℝ) ^ (-4 : ℝ) := by ring
  calc
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandKernelTrapezoidValue (highBandKernelDyadicNodeCount N)))|
      ≤ B * (A * E) := hquad'
    _ ≤ (N : ℝ) ^ 2 * (N : ℝ) ^ (-4 : ℝ) := hmain
    _ = (N : ℝ) ^ (-2 : ℝ) := by
      rw [← Real.rpow_natCast, ← Real.rpow_add hNpos]
      norm_num
    _ ≤ 1 / (N : ℝ) := by
      have hN1 : 1 ≤ (N : ℝ) := by linarith
      calc
        (N : ℝ) ^ (-2 : ℝ) ≤ (N : ℝ) ^ (-1 : ℝ) :=
          Real.rpow_le_rpow_of_exponent_le hN1 (by norm_num)
        _ = 1 / (N : ℝ) := by
          rw [Real.rpow_neg_one]
          ring

end ThreeTen
end DirichletDivisor
