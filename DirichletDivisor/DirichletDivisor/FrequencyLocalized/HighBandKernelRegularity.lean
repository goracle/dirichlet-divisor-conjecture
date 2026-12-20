module

public import DirichletDivisor.FrequencyLocalized.BandWeight
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

@[expose] public section

open MeasureTheory

/-!
# Effective regularity of the active high-band Fourier kernel

The active kernel is a Fourier integral over the compact interval [2/3, 2].
This module extracts a uniform modulus of continuity directly from that
representation.  The bound is intended as the analytic input to a certified
finite-precision kernel table; it does not itself claim that table entries
have been computed in a bit-cost model.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The active bump is between zero and one. -/
theorem highThetaBand_le_one (v : ℝ) : highThetaBand v ≤ 1 := by
  have hleft := thetaCut_le_one (3 * (v / 2) - 1)
  have hright := thetaCut_nonneg (3 * v - 1)
  change highThetaCut (v / 2) - highThetaCut v ≤ 1
  unfold highThetaCut
  linarith

/-- The compactly supported Fourier integrand is interval-integrable. -/
private theorem highBandKernel_integrable (ξ : ℝ) :
    IntervalIntegrable
      (fun v : ℝ =>
        highThetaBand v * v ^ (-2 : ℝ) *
          Real.cos (2 * Real.pi * ξ * v))
      volume (2 / 3 : ℝ) 2 := by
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
  have hcont : ContinuousOn
      (fun v : ℝ =>
        highThetaBand v * v ^ (-2 : ℝ) *
          Real.cos (2 * Real.pi * ξ * v))
      (Set.Icc (2 / 3 : ℝ) 2) :=
    hweight.mul (by fun_prop)
  exact hcont.intervalIntegrable_of_Icc (by norm_num)

/-- The kernel integrand has an absolute difference bounded uniformly in
the frequency parameters.  On [2/3,2], the cutoff is at most one, the
inverse-square factor is at most 9/4, and cosine is 1-Lipschitz. -/
private theorem highBandKernel_integrand_difference_bound
    (ξ ζ v : ℝ)
    (hv : v ∈ Set.uIoc (2 / 3 : ℝ) 2) :
    ‖(highThetaBand v * v ^ (-2 : ℝ) *
          Real.cos (2 * Real.pi * ξ * v)) -
        (highThetaBand v * v ^ (-2 : ℝ) *
          Real.cos (2 * Real.pi * ζ * v))‖
      ≤ 9 * Real.pi * |ξ - ζ| := by
  rw [Set.uIoc_of_le (by norm_num : (2 / 3 : ℝ) ≤ 2)] at hv
  rcases hv with ⟨hvlo, hvhi⟩
  have hvpos : 0 < v := by linarith
  have hband0 : 0 ≤ highThetaBand v :=
    highThetaBand_nonneg v (le_of_lt hvpos)
  have hband1 : highThetaBand v ≤ 1 := highThetaBand_le_one v
  have hpow0 : 0 ≤ v ^ (-2 : ℝ) :=
    Real.rpow_nonneg hvpos.le _
  have hpow1 : v ^ (-2 : ℝ) ≤ 9 / 4 := by
    calc
      v ^ (-2 : ℝ) ≤ (2 / 3 : ℝ) ^ (-2 : ℝ) :=
        Real.rpow_le_rpow_of_nonpos (by norm_num) hvlo.le (by norm_num)
      _ = 9 / 4 := by norm_num
  let w : ℝ := highThetaBand v * v ^ (-2 : ℝ)
  have hw0 : 0 ≤ w := by
    dsimp [w]
    exact mul_nonneg hband0 hpow0
  have hw1 : w ≤ 9 / 4 := by
    dsimp [w]
    calc
      highThetaBand v * v ^ (-2 : ℝ)
          ≤ 1 * v ^ (-2 : ℝ) :=
            mul_le_mul_of_nonneg_right hband1 hpow0
      _ ≤ 1 * (9 / 4) :=
            mul_le_mul_of_nonneg_left hpow1 (by norm_num)
      _ = 9 / 4 := by ring
  have hphase :
      |2 * Real.pi * ξ * v - 2 * Real.pi * ζ * v|
        ≤ 4 * Real.pi * |ξ - ζ| := by
    calc
      |2 * Real.pi * ξ * v - 2 * Real.pi * ζ * v|
          = |(2 * Real.pi * v) * (ξ - ζ)| := by
              congr 1
              ring
      _ = |2 * Real.pi * v| * |ξ - ζ| := abs_mul _ _
      _ = (2 * Real.pi * v) * |ξ - ζ| := by
            rw [abs_of_nonneg (by positivity)]
      _ ≤ (4 * Real.pi) * |ξ - ζ| := by
            apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
            calc
              2 * Real.pi * v ≤ 2 * Real.pi * 2 :=
                mul_le_mul_of_nonneg_left hvhi (by positivity)
              _ = 4 * Real.pi := by ring
  have hcos :=
    (Real.abs_cos_sub_cos_le (2 * Real.pi * ξ * v)
      (2 * Real.pi * ζ * v)).trans hphase
  have hpoint :
      |w * Real.cos (2 * Real.pi * ξ * v) -
          w * Real.cos (2 * Real.pi * ζ * v)|
        ≤ 9 * Real.pi * |ξ - ζ| := by
    rw [← mul_sub, abs_mul, abs_of_nonneg hw0]
    calc
      w * |Real.cos (2 * Real.pi * ξ * v) -
          Real.cos (2 * Real.pi * ζ * v)|
          ≤ (9 / 4) * |Real.cos (2 * Real.pi * ξ * v) -
              Real.cos (2 * Real.pi * ζ * v)| :=
            mul_le_mul_of_nonneg_right hw1 (abs_nonneg _)
      _ ≤ (9 / 4) * (4 * Real.pi * |ξ - ζ|) :=
            mul_le_mul_of_nonneg_left hcos (by norm_num)
      _ = 9 * Real.pi * |ξ - ζ| := by ring
  change ‖w * Real.cos (2 * Real.pi * ξ * v) -
      w * Real.cos (2 * Real.pi * ζ * v)‖ ≤ _
  simpa only [Real.norm_eq_abs] using hpoint

/-- Global Lipschitz bound for the active high-band kernel.  For all real
frequencies, the kernel changes by at most 12*pi*|xi-zeta|.  This follows
from the compact support interval length 4/3 and the uniform integrand
bound 9*pi*|xi-zeta|. -/
theorem highBandKernel_lipschitz (ξ ζ : ℝ) :
    |highBandKernel ξ - highBandKernel ζ|
      ≤ 12 * Real.pi * |ξ - ζ| := by
  let f : ℝ → ℝ := fun v =>
    (highThetaBand v * v ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * ξ * v)) -
      (highThetaBand v * v ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * ζ * v))
  have hsub := intervalIntegral.integral_sub
    (highBandKernel_integrable ξ) (highBandKernel_integrable ζ)
  have hkernel :
      (∫ v in (2 / 3 : ℝ)..2, f v) =
        highBandKernel ξ - highBandKernel ζ := by
    dsimp [f, highBandKernel]
    exact hsub
  have hbound :
      ∀ v ∈ Set.uIoc (2 / 3 : ℝ) 2,
        ‖f v‖ ≤ 9 * Real.pi * |ξ - ζ| := by
    intro v hv
    exact highBandKernel_integrand_difference_bound ξ ζ v hv
  have hnorm :=
    intervalIntegral.norm_integral_le_of_norm_le_const
      (a := (2 / 3 : ℝ)) (b := (2 : ℝ))
      (C := 9 * Real.pi * |ξ - ζ|) hbound
  rw [hkernel] at hnorm
  calc
    |highBandKernel ξ - highBandKernel ζ|
        ≤ (9 * Real.pi * |ξ - ζ|) * |(2 : ℝ) - 2 / 3| := by
          simpa only [Real.norm_eq_abs] using hnorm
    _ = 12 * Real.pi * |ξ - ζ| := by norm_num; ring


/-- Uniform pointwise bound for the compactly supported kernel integrand. -/
private theorem highBandKernel_integrand_abs_bound
    (ξ v : ℝ)
    (hv : v ∈ Set.uIoc (2 / 3 : ℝ) 2) :
    ‖highThetaBand v * v ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * ξ * v)‖ ≤ 9 / 4 := by
  rw [Set.uIoc_of_le (by norm_num : (2 / 3 : ℝ) ≤ 2)] at hv
  have hvpos : 0 < v := by
    rcases hv with ⟨hvlo, _⟩
    linarith
  have hband0 : 0 ≤ highThetaBand v :=
    highThetaBand_nonneg v (le_of_lt hvpos)
  have hband1 : highThetaBand v ≤ 1 := highThetaBand_le_one v
  have hpow0 : 0 ≤ v ^ (-2 : ℝ) :=
    Real.rpow_nonneg hvpos.le _
  have hpow1 : v ^ (-2 : ℝ) ≤ 9 / 4 := by
    rcases hv with ⟨hvlo, _⟩
    calc
      v ^ (-2 : ℝ) ≤ (2 / 3 : ℝ) ^ (-2 : ℝ) :=
        Real.rpow_le_rpow_of_nonpos (by norm_num) hvlo.le (by norm_num)
      _ = 9 / 4 := by norm_num
  have hw0 : 0 ≤ highThetaBand v * v ^ (-2 : ℝ) :=
    mul_nonneg hband0 hpow0
  have hw1 : highThetaBand v * v ^ (-2 : ℝ) ≤ 9 / 4 := by
    calc
      highThetaBand v * v ^ (-2 : ℝ)
          ≤ 1 * v ^ (-2 : ℝ) :=
            mul_le_mul_of_nonneg_right hband1 hpow0
      _ ≤ 1 * (9 / 4) :=
            mul_le_mul_of_nonneg_left hpow1 (by norm_num)
      _ = 9 / 4 := by ring
  have hcos : ‖Real.cos (2 * Real.pi * ξ * v)‖ ≤ 1 := by
    simpa only [Real.norm_eq_abs] using
      (Real.abs_cos_le_one (2 * Real.pi * ξ * v))
  calc
    ‖highThetaBand v * v ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * ξ * v)‖
        = |highThetaBand v * v ^ (-2 : ℝ)| *
            ‖Real.cos (2 * Real.pi * ξ * v)‖ := by
              rw [norm_mul, Real.norm_eq_abs]
    _ = (highThetaBand v * v ^ (-2 : ℝ)) *
          ‖Real.cos (2 * Real.pi * ξ * v)‖ := by
            rw [abs_of_nonneg hw0]
    _ ≤ (9 / 4) * 1 :=
      mul_le_mul hw1 hcos (by positivity) (by norm_num)
    _ = 9 / 4 := by ring

/-- The active kernel is uniformly bounded in magnitude by 3. -/
theorem highBandKernel_abs_le_three (ξ : ℝ) :
    |highBandKernel ξ| ≤ 3 := by
  have hbound :
      ∀ v ∈ Set.uIoc (2 / 3 : ℝ) 2,
        ‖highThetaBand v * v ^ (-2 : ℝ) *
            Real.cos (2 * Real.pi * ξ * v)‖ ≤ 9 / 4 := by
    intro v hv
    exact highBandKernel_integrand_abs_bound ξ v hv
  have hnorm :=
    intervalIntegral.norm_integral_le_of_norm_le_const
      (a := (2 / 3 : ℝ)) (b := (2 : ℝ))
      (C := 9 / 4) hbound
  calc
    |highBandKernel ξ|
        ≤ (9 / 4) * |(2 : ℝ) - 2 / 3| := by
          simpa only [highBandKernel, Real.norm_eq_abs] using hnorm
    _ = 3 := by norm_num

/-- Evenness of the high-band Fourier kernel. -/
theorem highBandKernel_even (ξ : ℝ) :
    highBandKernel (-ξ) = highBandKernel ξ := by
  unfold highBandKernel
  apply intervalIntegral.integral_congr
  intro v _
  show highThetaBand v * v ^ (-2 : ℝ) * Real.cos (2 * Real.pi * (-ξ) * v) =
    highThetaBand v * v ^ (-2 : ℝ) * Real.cos (2 * Real.pi * ξ * v)
  rw [show 2 * Real.pi * (-ξ) * v =
      -(2 * Real.pi * ξ * v) by ring, Real.cos_neg]

/-- Grid/interpolation corollary: a kernel value evaluated at a nearby
grid point has absolute error at most 12*pi times the grid spacing. -/
theorem highBandKernel_grid_error
    (ξ ζ δ : ℝ) (hgrid : |ξ - ζ| ≤ δ) :
    |highBandKernel ξ - highBandKernel ζ|
      ≤ 12 * Real.pi * δ := by
  exact (highBandKernel_lipschitz ξ ζ).trans
    (mul_le_mul_of_nonneg_left hgrid (by positivity))

end ThreeTen
end DirichletDivisor
