module

public import DirichletDivisor.FrequencyLocalized.BandWeight
public import DirichletDivisor.FsDecay
public import DirichletDivisor.FrequencyLocalized.HighBandKernelAliasTail
public import Mathlib.Analysis.Fourier.AddCircle

@[expose] public section

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-- Period of the zero-extended normalized Gevrey bump. -/
def highBandEtaPeriod : ℝ := 2

instance : Fact (0 < highBandEtaPeriod) :=
  ⟨by norm_num [highBandEtaPeriod]⟩

/-- The normalized bump as a function on the interval before periodization. -/
noncomputable def highBandEtaPeriodicIntegrand (u : ℝ) : ℂ :=
  (eta u : ℂ)

theorem highBandEtaPeriodicIntegrand_left_endpoint :
    highBandEtaPeriodicIntegrand (-1) = 0 := by
  simp [highBandEtaPeriodicIntegrand, eta_eq_zero]

theorem highBandEtaPeriodicIntegrand_right_endpoint :
    highBandEtaPeriodicIntegrand 1 = 0 := by
  simp [highBandEtaPeriodicIntegrand, eta_eq_zero]

/-- The normalized bump has a continuous period-2 extension, since it
vanishes at both endpoints of [-1,1]. -/
theorem highBandEtaPeriodicIntegrand_liftIoc_continuous :
    Continuous
      (AddCircle.liftIoc highBandEtaPeriod (-1 : ℝ)
        highBandEtaPeriodicIntegrand) := by
  have hperiod : (-1 : ℝ) + highBandEtaPeriod = 1 := by
    norm_num [highBandEtaPeriod]
  have hf : highBandEtaPeriodicIntegrand (-1 : ℝ) =
      highBandEtaPeriodicIntegrand ((-1 : ℝ) + highBandEtaPeriod) := by
    rw [hperiod, highBandEtaPeriodicIntegrand_left_endpoint,
      highBandEtaPeriodicIntegrand_right_endpoint]
  have hc : ContinuousOn highBandEtaPeriodicIntegrand
      (Set.Icc (-1 : ℝ) ((-1 : ℝ) + highBandEtaPeriod)) := by
    rw [hperiod]
    exact (Complex.continuous_ofReal.comp eta_continuous).continuousOn
  exact AddCircle.liftIoc_continuous
    (p := highBandEtaPeriod) (a := (-1 : ℝ))
    (f := highBandEtaPeriodicIntegrand) hf hc

/-- Continuous periodization of eta on the circle of circumference two. -/
noncomputable def highBandEtaPeriodicFunction :
    C(AddCircle highBandEtaPeriod, ℂ) :=
  ⟨AddCircle.liftIoc highBandEtaPeriod (-1 : ℝ)
      highBandEtaPeriodicIntegrand,
    highBandEtaPeriodicIntegrand_liftIoc_continuous⟩

/-- Fourier coefficient of the period-2 periodization, using the standard
AddCircle normalization. -/
noncomputable def highBandEtaPeriodicFourierCoeff (n : ℤ) : ℂ :=
  AddCircle.fourierCoeffOn
    (show (-1 : ℝ) < 1 by norm_num)
    highBandEtaPeriodicIntegrand n

/-- On the interval [-1,1], the zero-frequency-normalized oscillatory
integral of eta is exactly the s=delta=0 Gevrey transform. -/
theorem highBandEtaIntegralTransform_eq_Fs (ξ : ℝ) :
    Fs 0 0 ξ =
      ∫ u in (-1 : ℝ)..1,
        highBandEtaPeriodicIntegrand u *
          Complex.exp (((2 * Real.pi * ξ * u : ℝ) : ℂ) * Complex.I) := by
  rw [Fs_eq_hk0]
  apply intervalIntegral.integral_congr
  intro u hu
  by_cases hlt : |u| < 1
  · beta_reduce
    rw [hk_of_lt 0 0 0 u hlt, iteratedDeriv_zero]
    simp [highBandEtaPeriodicIntegrand, fc, Ek]
  · have heta : eta u = 0 := eta_eq_zero u (not_lt.mp hlt)
    have hk0 : hk 0 0 0 u = 0 := hk_of_not_lt 0 0 0 u hlt
    simp [highBandEtaPeriodicIntegrand, Ek, heta, hk0]

/-- Exact Fourier coefficient identity:
c_n = (1/2) Fs(0,0,-n/2). -/
theorem highBandEtaPeriodicFourierCoeff_eq (n : ℤ) :
    highBandEtaPeriodicFourierCoeff n =
      (1 / 2 : ℂ) * Fs 0 0 (-(n : ℝ) / 2) := by
  unfold highBandEtaPeriodicFourierCoeff
  haveI hfact : Fact (0 < (1 - (-1 : ℝ))) := ⟨by norm_num⟩
  rw [AddCircle.fourierCoeffOn_eq_integral
    (f := highBandEtaPeriodicIntegrand) (n := n)
    (hab := show (-1 : ℝ) < 1 by norm_num)]
  have hpoint :
      ∀ u ∈ Set.uIcc (-1 : ℝ) 1,
        AddCircle.fourier (-n) (u : AddCircle (1 - (-1 : ℝ))) •
            highBandEtaPeriodicIntegrand u =
          highBandEtaPeriodicIntegrand u *
            Complex.exp
              (((2 * Real.pi * (-(n : ℝ) / 2) * u : ℝ) : ℂ) *
                Complex.I) := by
    intro u hu
    rw [Set.uIcc_of_le (by norm_num : (-1 : ℝ) ≤ 1)] at hu
    rw [AddCircle.fourier_coe_apply, smul_eq_mul]
    have hphase :
        (2 * Real.pi * Complex.I * ((-n : ℤ) : ℂ) * u /
            (((1 - (-1 : ℝ) : ℝ)) : ℂ)) =
          (((2 * Real.pi * (-(n : ℝ) / 2) * u : ℝ) : ℂ) *
            Complex.I) := by
      push_cast
      norm_num
      ring
    rw [hphase]
    ring
  have hintegral :
      (∫ u in (-1 : ℝ)..1,
          AddCircle.fourier (-n) (u : AddCircle (1 - (-1 : ℝ))) •
            highBandEtaPeriodicIntegrand u) =
        ∫ u in (-1 : ℝ)..1,
          highBandEtaPeriodicIntegrand u *
            Complex.exp
              (((2 * Real.pi * (-(n : ℝ) / 2) * u : ℝ) : ℂ) *
                Complex.I) := by
    apply intervalIntegral.integral_congr
    intro u hu
    exact hpoint u hu
  rw [hintegral, highBandEtaIntegralTransform_eq_Fs]
  norm_num

/-- Fourier coefficients inherit the stretched-exponential decay of the
Gevrey transform. -/
theorem highBandEtaPeriodicFourierCoeff_norm_le (n : ℤ) :
    ‖highBandEtaPeriodicFourierCoeff n‖ ≤
      2 ^ 15 * Real.exp (-Real.sqrt (2 * |(n : ℝ)|)) := by
  rw [highBandEtaPeriodicFourierCoeff_eq]
  have hFs := Fs_norm_le_exp 0 0 (-(n : ℝ) / 2)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have habs : |-(n : ℝ) / 2| = |(n : ℝ)| / 2 := by
    rw [abs_div, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    try ring
  have hsqrt :
      2 * Real.sqrt (|-(n : ℝ) / 2|) =
        Real.sqrt (2 * |(n : ℝ)|) := by
    rw [habs, show (2 : ℝ) * |(n : ℝ)| =
      4 * (|(n : ℝ)| / 2) by ring,
      Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4)]
    norm_num
  calc
    ‖(1 / 2 : ℂ) * Fs 0 0 (-(n : ℝ) / 2)‖
        = (1 / 2 : ℝ) * ‖Fs 0 0 (-(n : ℝ) / 2)‖ := by
            rw [norm_mul]
            congr 1
            first | norm_num | simp
    _ ≤ (1 / 2 : ℝ) *
          (2 ^ 16 * Real.exp
            (-(2 * Real.sqrt |-(n : ℝ) / 2|))) :=
          mul_le_mul_of_nonneg_left hFs (by norm_num)
    _ = 2 ^ 15 * Real.exp
          (-Real.sqrt (2 * |(n : ℝ)|)) := by
          rw [hsqrt]
          ring

/-- The continuous-circle Fourier coefficients agree with the interval
coefficients above. -/
theorem highBandEtaPeriodicFunction_fourierCoeff_eq (n : ℤ) :
    AddCircle.fourierCoeff highBandEtaPeriodicFunction n =
      highBandEtaPeriodicFourierCoeff n := by
  letI : Fact (0 < highBandEtaPeriod) :=
    ⟨by norm_num [highBandEtaPeriod]⟩
  change AddCircle.fourierCoeff
    (AddCircle.liftIoc highBandEtaPeriod (-1 : ℝ)
      highBandEtaPeriodicIntegrand) n = _
  rw [AddCircle.fourierCoeff_liftIoc_eq]
  unfold highBandEtaPeriodicFourierCoeff
  have hperiod : (-1 : ℝ) + highBandEtaPeriod = 1 := by
    norm_num [highBandEtaPeriod]
  simpa only [hperiod] using
    (show AddCircle.fourierCoeffOn
        (lt_add_of_pos_right (-1 : ℝ)
          (Fact.out : 0 < highBandEtaPeriod))
        highBandEtaPeriodicIntegrand n =
      AddCircle.fourierCoeffOn
        (show (-1 : ℝ) < 1 by norm_num)
        highBandEtaPeriodicIntegrand n by
          congr 1
          exact Subsingleton.elim _ _)


/-- The reciprocal-square majorant used for the integer coefficient tails. -/
private theorem highBandEta_nat_pow_inv_summable :
    Summable (fun n : ℕ => ((n : ℝ) ^ 2)⁻¹) := by
  exact Real.summable_nat_pow_inv.mpr (by norm_num : 1 < 2)

/-- Nonnegative Fourier indices are absolutely summable by comparison with
the reciprocal-square sequence. -/
private theorem highBandEtaFourierCoeff_nat_summable :
    Summable (fun n : ℕ => highBandEtaPeriodicFourierCoeff (n : ℤ)) := by
  let C : ℝ := 2 ^ 15
  have hC : 0 < C := by positivity
  have hc : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hexp :=
    highBand_exp_neg_sqrt_nat_le_inv_sq_eventually (Real.sqrt 2) hc
  have hbound : ∀ᶠ n : ℕ in Filter.atTop,
      ‖highBandEtaPeriodicFourierCoeff (n : ℤ)‖ ≤
        C * ((n : ℝ) ^ 2)⁻¹ := by
    filter_upwards [hexp] with n hn
    have hsqrt :
        Real.sqrt (2 * (n : ℝ)) =
          Real.sqrt 2 * Real.sqrt (n : ℝ) := by
      rw [Real.sqrt_mul (by norm_num : 0 ≤ (2 : ℝ))]
    have hcoeff := highBandEtaPeriodicFourierCoeff_norm_le (n : ℤ)
    have habs : |((n : ℤ) : ℝ)| = (n : ℝ) :=
      abs_of_nonneg (by positivity)
    rw [habs, hsqrt] at hcoeff
    calc
      ‖highBandEtaPeriodicFourierCoeff (n : ℤ)‖
          ≤ C * Real.exp (-(Real.sqrt 2 * Real.sqrt (n : ℝ))) := by
            simpa [C] using hcoeff
      _ ≤ C * ((n : ℝ) ^ 2)⁻¹ :=
        mul_le_mul_of_nonneg_left (by rwa [neg_mul] at hn) (le_of_lt hC)
  exact Summable.of_norm_bounded_eventually_nat
    ((highBandEta_nat_pow_inv_summable).mul_left C) hbound

/-- Negative Fourier indices are absolutely summable by the same
stretched-exponential estimate. -/
private theorem highBandEtaFourierCoeff_neg_nat_summable :
    Summable (fun n : ℕ => highBandEtaPeriodicFourierCoeff (-(n : ℤ))) := by
  let C : ℝ := 2 ^ 15
  have hC : 0 < C := by positivity
  have hc : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hexp :=
    highBand_exp_neg_sqrt_nat_le_inv_sq_eventually (Real.sqrt 2) hc
  have hbound : ∀ᶠ n : ℕ in Filter.atTop,
      ‖highBandEtaPeriodicFourierCoeff (-(n : ℤ))‖ ≤
        C * ((n : ℝ) ^ 2)⁻¹ := by
    filter_upwards [hexp] with n hn
    have hsqrt :
        Real.sqrt (2 * (n : ℝ)) =
          Real.sqrt 2 * Real.sqrt (n : ℝ) := by
      rw [Real.sqrt_mul (by norm_num : 0 ≤ (2 : ℝ))]
    have hcoeff := highBandEtaPeriodicFourierCoeff_norm_le (-(n : ℤ))
    have habs : |((-(n : ℤ) : ℤ) : ℝ)| = (n : ℝ) := by
      rw [Int.cast_neg, abs_neg]
      exact abs_of_nonneg (by positivity)
    rw [habs, hsqrt] at hcoeff
    calc
      ‖highBandEtaPeriodicFourierCoeff (-(n : ℤ))‖
          ≤ C * Real.exp (-(Real.sqrt 2 * Real.sqrt (n : ℝ))) := by
            simpa [C] using hcoeff
      _ ≤ C * ((n : ℝ) ^ 2)⁻¹ :=
        mul_le_mul_of_nonneg_left (by rwa [neg_mul] at hn) (le_of_lt hC)
  exact Summable.of_norm_bounded_eventually_nat
    ((highBandEta_nat_pow_inv_summable).mul_left C) hbound

/-- The period-2 eta Fourier coefficients are absolutely summable. -/
theorem highBandEtaPeriodicFourierCoeff_summable :
    Summable highBandEtaPeriodicFourierCoeff := by
  rw [summable_int_iff_summable_nat_and_neg]
  exact ⟨highBandEtaFourierCoeff_nat_summable,
    highBandEtaFourierCoeff_neg_nat_summable⟩

/-- The periodized eta function has its Fourier-series expansion at every
circle point once the coefficient sequence is shown summable. -/
theorem highBandEtaPeriodicFunction_fourier_hasSum
    (x : AddCircle highBandEtaPeriod)
    (hcoeff : Summable highBandEtaPeriodicFourierCoeff) :
    HasSum
      (fun n : ℤ =>
        highBandEtaPeriodicFourierCoeff n • AddCircle.fourier n x)
      (highBandEtaPeriodicFunction x) := by
  letI : Fact (0 < highBandEtaPeriod) :=
    ⟨by norm_num [highBandEtaPeriod]⟩
  have hfun :
      AddCircle.fourierCoeff highBandEtaPeriodicFunction =
        highBandEtaPeriodicFourierCoeff :=
    funext fun n => highBandEtaPeriodicFunction_fourierCoeff_eq n
  have hsum :
      Summable (AddCircle.fourierCoeff highBandEtaPeriodicFunction) := by
    rw [hfun]
    exact hcoeff
  have h := AddCircle.hasSum_fourier_series_apply_of_summable hsum x
  simpa only [hfun] using h

end ThreeTen
end DirichletDivisor
