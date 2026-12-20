module

public import DirichletDivisor.FrequencyLocalized.HighBandKernelComplexDecay
public import Mathlib.Analysis.Fourier.AddCircle

@[expose] public section

open MeasureTheory
open scoped Real

/-!
# Fourier coefficients of the active high-band periodic integrand

The active weight is supported on [2/3,2], an interval of length 4/3.
Its oscillatory integrand extends continuously to the circle of that period
because the cutoff vanishes at both endpoints. The Fourier coefficients are
exactly shifted samples of the complex high-band kernel. This is the identity
needed to transfer Gevrey Fourier decay into a trapezoidal-rule aliasing bound.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Period of the active high-band support interval. -/
noncomputable def highBandKernelPeriod : ℝ := 4 / 3

instance : Fact (0 < highBandKernelPeriod) :=
  ⟨by unfold highBandKernelPeriod; norm_num⟩

/-- Complex oscillatory integrand before periodization. -/
noncomputable def highBandKernelPeriodicIntegrand (ξ v : ℝ) : ℂ :=
  ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
    Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I)

/-- The integrand is continuous on the active support interval. -/
theorem highBandKernelPeriodicIntegrand_continuousOn (ξ : ℝ) :
    ContinuousOn (highBandKernelPeriodicIntegrand ξ)
      (Set.Icc (2 / 3 : ℝ) 2) := by
  have hpow : ContDiffOn ℝ 2 (fun v : ℝ => v ^ (-2 : ℝ)) (Set.Ioi 0) :=
    ContDiffOn.rpow_const_of_ne contDiff_id.contDiffOn (fun v hv => hv.ne')
  have hsub : Set.Icc (2 / 3 : ℝ) 2 ⊆ Set.Ioi 0 := by
    intro v hv
    exact lt_of_lt_of_le (by norm_num) hv.1
  have hweight : ContinuousOn
      (fun v : ℝ => highThetaBand v * v ^ (-2 : ℝ))
      (Set.Icc (2 / 3 : ℝ) 2) :=
    highThetaBand_contDiff.contDiffOn.continuousOn.mul
      (hpow.mono hsub).continuousOn
  have hphase : ContinuousOn
      (fun v : ℝ => Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I))
      (Set.Icc (2 / 3 : ℝ) 2) := by
    exact (by fun_prop : Continuous
      (fun v : ℝ => Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I))).continuousOn
  change ContinuousOn
    (fun v : ℝ =>
      ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
        Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I))
    (Set.Icc (2 / 3 : ℝ) 2)
  exact (Complex.continuous_ofReal.comp_continuousOn hweight).mul hphase

/-- The compactly supported oscillatory integrand vanishes at the left endpoint. -/
theorem highBandKernelPeriodicIntegrand_left_endpoint (ξ : ℝ) :
    highBandKernelPeriodicIntegrand ξ (2 / 3) = 0 := by
  simp [highBandKernelPeriodicIntegrand, highThetaBand_zero_of_le]

/-- The compactly supported oscillatory integrand vanishes at the right endpoint. -/
theorem highBandKernelPeriodicIntegrand_right_endpoint (ξ : ℝ) :
    highBandKernelPeriodicIntegrand ξ 2 = 0 := by
  simp [highBandKernelPeriodicIntegrand, highThetaBand_zero_of_ge]

theorem highBandKernelPeriodicIntegrand_liftIoc_continuous (ξ : ℝ) :
    Continuous (AddCircle.liftIoc highBandKernelPeriod (2 / 3 : ℝ)
      (highBandKernelPeriodicIntegrand ξ)) := by
  have h2 : (2 / 3 : ℝ) + highBandKernelPeriod = 2 := by
    unfold highBandKernelPeriod; norm_num
  have hf : highBandKernelPeriodicIntegrand ξ (2 / 3 : ℝ) =
      highBandKernelPeriodicIntegrand ξ ((2 / 3 : ℝ) + highBandKernelPeriod) := by
    rw [h2, highBandKernelPeriodicIntegrand_left_endpoint,
      highBandKernelPeriodicIntegrand_right_endpoint]
  have hc : ContinuousOn (highBandKernelPeriodicIntegrand ξ)
      (Set.Icc (2 / 3 : ℝ) ((2 / 3 : ℝ) + highBandKernelPeriod)) := by
    rw [h2]; exact highBandKernelPeriodicIntegrand_continuousOn ξ
  exact AddCircle.liftIoc_continuous (p := highBandKernelPeriod) (a := (2 / 3 : ℝ))
    (f := highBandKernelPeriodicIntegrand ξ) hf hc

/-- Continuous periodization of the active high-band integrand on the circle
of circumference 4/3. -/
noncomputable def highBandKernelPeriodicFunction (ξ : ℝ) :
    C(AddCircle highBandKernelPeriod, ℂ) :=
  ⟨AddCircle.liftIoc highBandKernelPeriod (2 / 3 : ℝ)
      (highBandKernelPeriodicIntegrand ξ),
    highBandKernelPeriodicIntegrand_liftIoc_continuous ξ⟩

/-- Fourier coefficient of the periodized active integrand. -/
noncomputable def highBandKernelPeriodicFourierCoeff
    (ξ : ℝ) (n : ℤ) : ℂ :=
  AddCircle.fourierCoeffOn
    (show (2 / 3 : ℝ) < 2 by norm_num)
    (highBandKernelPeriodicIntegrand ξ) n

/-- Exact frequency-shift identity: the n-th Fourier coefficient on the
circle of length 4/3 is 3/4 times the complex high-band kernel at
xi - 3n/4. -/
theorem highBandKernelPeriodicFourierCoeff_eq
    (ξ : ℝ) (n : ℤ) :
    highBandKernelPeriodicFourierCoeff ξ n =
      (3 / 4 : ℝ) *
        highBandKernelComplexFourier
          (ξ - (3 / 4 : ℝ) * (n : ℝ)) := by
  unfold highBandKernelPeriodicFourierCoeff
  haveI hfact : Fact (0 < (2 - 2 / 3 : ℝ)) := ⟨by norm_num⟩
  rw [AddCircle.fourierCoeffOn_eq_integral
    (f := highBandKernelPeriodicIntegrand ξ) (n := n)
    (hab := show (2 / 3 : ℝ) < 2 by norm_num)]
  have hpoint :
      ∀ v ∈ Set.uIcc (2 / 3 : ℝ) 2,
        AddCircle.fourier (-n) (v : AddCircle (2 - 2 / 3 : ℝ)) •
            highBandKernelPeriodicIntegrand ξ v =
          highBandKernelPeriodicIntegrand
            (ξ - (3 / 4 : ℝ) * (n : ℝ)) v := by
    intro v hv
    rw [Set.uIcc_of_le (by norm_num : (2 / 3 : ℝ) ≤ 2)] at hv
    rw [AddCircle.fourier_coe_apply, smul_eq_mul,
      highBandKernelPeriodicIntegrand]
    have hphase :
        (2 * Real.pi * Complex.I * ((-n : ℤ) : ℂ) * v /
            (2 - 2 / 3 : ℝ)) +
          (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I) =
          (((2 * Real.pi *
            (ξ - (3 / 4 : ℝ) * (n : ℝ)) * v : ℝ) : ℂ) *
              Complex.I) := by
      push_cast
      norm_num
      ring
    calc
      Complex.exp
          (2 * Real.pi * Complex.I * ((-n : ℤ) : ℂ) * v /
            (2 - 2 / 3 : ℝ)) *
          (((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
            Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I))
        = ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
            (Complex.exp
              (2 * Real.pi * Complex.I * ((-n : ℤ) : ℂ) * v /
                (2 - 2 / 3 : ℝ)) *
             Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) *
               Complex.I)) := by ring
      _ = ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
            Complex.exp
              ((2 * Real.pi * Complex.I * ((-n : ℤ) : ℂ) * v /
                  (2 - 2 / 3 : ℝ)) +
                (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I)) := by
              rw [← Complex.exp_add]
      _ = highBandKernelPeriodicIntegrand
            (ξ - (3 / 4 : ℝ) * (n : ℝ)) v := by
              rw [hphase]
              rfl
  have hintegral :
      (∫ v in (2 / 3 : ℝ)..2,
          AddCircle.fourier (-n) (v : AddCircle (2 - 2 / 3 : ℝ)) •
            highBandKernelPeriodicIntegrand ξ v) =
        ∫ v in (2 / 3 : ℝ)..2,
          highBandKernelPeriodicIntegrand
            (ξ - (3 / 4 : ℝ) * (n : ℝ)) v := by
    apply intervalIntegral.integral_congr
    intro v hv
    exact hpoint v hv
  rw [hintegral]
  norm_num [Complex.real_smul, highBandKernelComplexFourier, highBandKernelPeriodicIntegrand,
    highBandKernelPeriod]

/-- Gevrey decay of the Fourier coefficients, inherited directly from the
complex high-band kernel bound. -/
theorem highBandKernelPeriodicFourierCoeff_norm_le
    (ξ : ℝ) (n : ℤ) :
    ‖highBandKernelPeriodicFourierCoeff ξ n‖ ≤
      (3 / 4 : ℝ) * ((3 / 5) * 2 ^ 20) *
        Real.exp
          (-((2 / Real.sqrt 6) *
            Real.sqrt |ξ - (3 / 4 : ℝ) * (n : ℝ)|)) := by
  rw [highBandKernelPeriodicFourierCoeff_eq]
  rw [norm_mul, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 4)]
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left
    (highBandKernelComplexFourier_norm_le_exp
      (ξ - (3 / 4 : ℝ) * (n : ℝ)))
    (by norm_num : (0 : ℝ) ≤ 3 / 4)



/-- The Fourier coefficient of the continuous circle-valued periodization
is exactly the interval coefficient defined above. -/
theorem highBandKernelPeriodicFunction_fourierCoeff_eq
    (ξ : ℝ) (n : ℤ) :
    AddCircle.fourierCoeff (highBandKernelPeriodicFunction ξ) n =
      highBandKernelPeriodicFourierCoeff ξ n := by
  letI : Fact (0 < highBandKernelPeriod) :=
    ⟨by unfold highBandKernelPeriod; norm_num⟩
  change AddCircle.fourierCoeff
    (AddCircle.liftIoc highBandKernelPeriod (2 / 3)
      (highBandKernelPeriodicIntegrand ξ)) n = _
  rw [AddCircle.fourierCoeff_liftIoc_eq]
  unfold highBandKernelPeriodicFourierCoeff
  have hperiod :
      (2 / 3 : ℝ) + highBandKernelPeriod = 2 := by
    unfold highBandKernelPeriod
    norm_num
  simpa only [hperiod] using
    (show AddCircle.fourierCoeffOn
        (lt_add_of_pos_right (2 / 3 : ℝ)
          (Fact.out : 0 < highBandKernelPeriod))
        (highBandKernelPeriodicIntegrand ξ) n =
      AddCircle.fourierCoeffOn
        (show (2 / 3 : ℝ) < 2 by norm_num)
        (highBandKernelPeriodicIntegrand ξ) n by
          congr 1
          exact Subsingleton.elim _ _)

/-- Once the shifted-kernel coefficients are summable, the continuous
periodization has its ordinary Fourier-series expansion at every point of
the circle. This is the precise Fourier-series interface used by the
finite trapezoidal sampling identity. -/
theorem highBandKernelPeriodicFunction_fourier_hasSum
    (ξ : ℝ) (x : AddCircle highBandKernelPeriod)
    (hcoeff : Summable (highBandKernelPeriodicFourierCoeff ξ)) :
    HasSum
      (fun n : ℤ =>
        highBandKernelPeriodicFourierCoeff ξ n • AddCircle.fourier n x)
      (highBandKernelPeriodicFunction ξ x) := by
  letI : Fact (0 < highBandKernelPeriod) :=
    ⟨by unfold highBandKernelPeriod; norm_num⟩
  have hfun : AddCircle.fourierCoeff (highBandKernelPeriodicFunction ξ) =
      highBandKernelPeriodicFourierCoeff ξ :=
    funext fun n => highBandKernelPeriodicFunction_fourierCoeff_eq ξ n
  have hsum :
      Summable (AddCircle.fourierCoeff
        (highBandKernelPeriodicFunction ξ)) := by
    rw [hfun]; exact hcoeff
  have h := AddCircle.hasSum_fourier_series_apply_of_summable hsum x
  simp only [hfun] at h
  exact h

end ThreeTen
end DirichletDivisor
