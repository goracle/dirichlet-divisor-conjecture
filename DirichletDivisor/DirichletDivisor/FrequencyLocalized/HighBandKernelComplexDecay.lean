module

public import DirichletDivisor.FrequencyLocalized.BandWeight

@[expose] public section

open MeasureTheory

/-!
# Complex Fourier decay of the active high-band kernel

The real high-band kernel is the real part of a compactly supported complex
Fourier integral. This module keeps that complex integral intact and proves
the same stretched-exponential bound for its norm. The complex form is the
one needed for Fourier-series aliasing and exponentially accurate periodic
trapezoidal quadrature.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Complex Fourier transform of the active high-band weight. -/
noncomputable def highBandKernelComplexFourier (ξ : ℝ) : ℂ :=
  ∫ v in (2 / 3 : ℝ)..2,
    ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
      Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I)

/-- The complex Fourier integral is the exact average of the fixed-t
Gevrey-transform representation. -/
theorem highBandKernelComplexFourier_eq_Fs_average (ξ : ℝ) :
    highBandKernelComplexFourier ξ =
      ∫ t in (0 : ℝ)..1,
        ((3 / 5 : ℝ) : ℂ) *
          Complex.exp
            (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I) *
          Fs (-1) (1 / 5) (ξ / (3 * (1 + t))) := by
  unfold highBandKernelComplexFourier
  rw [highBandKernel_complex_eq_transform]
  apply intervalIntegral.integral_congr
  intro t ht
  rw [Set.uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
  exact highBandKernel_fixedT_transform ξ t ht.1 ht.2

/-- Complex stretched-exponential decay. The full complex Fourier
transform, not merely its real part, is bounded by the Gevrey envelope. -/
theorem highBandKernelComplexFourier_norm_le_exp (ξ : ℝ) :
    ‖highBandKernelComplexFourier ξ‖ ≤
      (3 / 5) * 2 ^ 20 *
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt |ξ|)) := by
  let f : ℝ → ℂ := fun t =>
    ((3 / 5 : ℝ) : ℂ) *
      Complex.exp
        (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I) *
      Fs (-1) (1 / 5) (ξ / (3 * (1 + t)))
  let C : ℝ := (3 / 5) * 2 ^ 20 *
    Real.exp (-((2 / Real.sqrt 6) * Real.sqrt |ξ|))
  have hpoint : ∀ t ∈ Set.uIoc (0 : ℝ) 1, ‖f t‖ ≤ C := by
    intro t ht
    rw [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
    have h := highBandKernel_Fs_integrand_norm_le ξ t
      (le_of_lt ht.1) ht.2
    simpa [f, C] using h
  have hnorm :
      ‖∫ t in (0 : ℝ)..1, f t‖ ≤ C * |(1 : ℝ) - 0| :=
    intervalIntegral.norm_integral_le_of_norm_le_const_ae
      (Filter.Eventually.of_forall fun t ht => hpoint t ht)
  rw [highBandKernelComplexFourier_eq_Fs_average ξ]
  calc
    ‖∫ t in (0 : ℝ)..1,
        ((3 / 5 : ℝ) : ℂ) *
          Complex.exp
            (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I) *
          Fs (-1) (1 / 5) (ξ / (3 * (1 + t)))‖
      = ‖∫ t in (0 : ℝ)..1, f t‖ := by rfl
    _ ≤ C := by
      simpa [f, C] using hnorm

/-- A direct real-kernel corollary of the complex Fourier bound. -/
theorem highBandKernel_abs_le_complex_exp (ξ : ℝ) :
    |highBandKernel ξ| ≤
      (3 / 5) * 2 ^ 20 *
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt |ξ|)) := by
  have hcomplex := highBandKernelComplexFourier_norm_le_exp ξ
  have hEq : highBandKernel ξ =
      (highBandKernelComplexFourier ξ).re := by
    simpa only [highBandKernelComplexFourier] using
      (highBandKernel_eq_complex_re ξ)
  calc
    |highBandKernel ξ| = |(highBandKernelComplexFourier ξ).re| := by rw [hEq]
    _ ≤ ‖highBandKernelComplexFourier ξ‖ :=
      Complex.abs_re_le_norm _
    _ ≤ (3 / 5) * 2 ^ 20 *
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt |ξ|)) := hcomplex

end ThreeTen
end DirichletDivisor
