module

public import DirichletDivisor.FrequencyLocalized.HighBandKernelTrapezoid
public import DirichletDivisor.FrequencyLocalized.FixedPointArith

@[expose] public section

open MeasureTheory
open scoped Real

/-!
# Certified fixed-point samples for the high-band trapezoidal evaluator

The periodic trapezoid samples the complex integrand
w(v) * exp(i*phase), where w(v)=highThetaBand(v)*v^(-2).
This module isolates the fixed-point arithmetic contract for each sample:
a certified real weight, a certified unit-modulus phase, and one rounded
Gaussian multiplication. It then propagates entrywise sample errors through
the finite normalized sample mean and the real trapezoidal kernel value.

The construction of the weight approximants is deliberately a separate
task. The cutoff is the integrated Gevrey bump
highThetaBand(v)=∫_{3v-5}^{6v-5} eta(u) du, not just eta(v).
-/

namespace DirichletDivisor
namespace ThreeTen

open GFx

/-- One fixed-point product sample: rounded weight times rounded phase. -/
def highBandKernelFixedPointSample
    (p : ℕ) (weight phase : GFx) : GFx :=
  GFx.mulR p weight phase

/-- Error of one rounded high-band sample from separate certified weight
and phase approximations. The exact real weight is in [0,9/4], and the exact
phase is in the closed unit disk. -/
theorem highBandKernelFixedPointSample_error
    (p : ℕ) (weight phase : GFx) (w : ℝ) (z : ℂ)
    (εw εz : ℝ)
    (hw0 : 0 ≤ w) (hwBound : w ≤ 9 / 4)
    (hεw : 0 ≤ εw) (hεz : 0 ≤ εz)
    (hz : ‖z‖ ≤ 1)
    (hweight : ‖GFx.val p weight - (w : ℂ)‖ ≤ εw)
    (hphase : ‖GFx.val p phase - z‖ ≤ εz) :
    ‖GFx.val p (highBandKernelFixedPointSample p weight phase) -
        (w : ℂ) * z‖ ≤
      1 / 2 ^ p + εw * (1 + εz) + (9 / 4) * εz := by
  let a : ℂ := GFx.val p weight
  let b : ℂ := GFx.val p phase
  have hb : ‖b‖ ≤ 1 + εz := by
    calc
      ‖b‖ = ‖z + (b - z)‖ := by congr 1; ring
      _ ≤ ‖z‖ + ‖b - z‖ := norm_add_le _ _
      _ ≤ 1 + εz := by linarith
  have hwNorm : ‖(w : ℂ)‖ = w := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hw0]
  have hprod :
      ‖a * b - (w : ℂ) * z‖ ≤
        εw * (1 + εz) + (9 / 4) * εz := by
    have hfactor :
        a * b - (w : ℂ) * z =
          (a - (w : ℂ)) * b + (w : ℂ) * (b - z) := by ring
    calc
      ‖a * b - (w : ℂ) * z‖
        = ‖(a - (w : ℂ)) * b + (w : ℂ) * (b - z)‖ := by rw [hfactor]
      _ ≤ ‖(a - (w : ℂ)) * b‖ +
            ‖(w : ℂ) * (b - z)‖ := norm_add_le _ _
      _ = ‖a - (w : ℂ)‖ * ‖b‖ +
            w * ‖b - z‖ := by rw [norm_mul, norm_mul, hwNorm]
      _ ≤ εw * (1 + εz) + w * εz := by
        apply add_le_add
        · exact mul_le_mul hweight hb (norm_nonneg _) (by positivity)
        · exact mul_le_mul_of_nonneg_left hphase hw0
      _ ≤ εw * (1 + εz) + (9 / 4) * εz :=
        add_le_add_left
          (mul_le_mul_of_nonneg_right hwBound hεz) _
  have hround := GFx.mulR_error p weight phase
  calc
    ‖GFx.val p (highBandKernelFixedPointSample p weight phase) -
        (w : ℂ) * z‖
      ≤ ‖GFx.val p (GFx.mulR p weight phase) -
            GFx.val p weight * GFx.val p phase‖ +
          ‖GFx.val p weight * GFx.val p phase - (w : ℂ) * z‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ p + (εw * (1 + εz) + (9 / 4) * εz) :=
      add_le_add hround hprod
    _ = 1 / 2 ^ p + εw * (1 + εz) + (9 / 4) * εz := by ring

/-- The fixed-point approximation to the complex sample mean. -/
noncomputable def highBandKernelFixedPointDiscreteMean
    (p M : ℕ) (samples : ℕ → GFx) : ℂ :=
  (M : ℂ)⁻¹ *
    ∑ j ∈ Finset.range M, GFx.val p (samples j)

/-- The real trapezoidal value obtained from fixed-point samples. -/
noncomputable def highBandKernelFixedPointTrapezoidValue
    (p M : ℕ) (samples : ℕ → GFx) : ℝ :=
  (4 / 3 : ℝ) *
    (highBandKernelFixedPointDiscreteMean p M samples).re

/-- Entrywise sample accuracy transfers unchanged to the normalized finite
complex mean. The same number M of samples appears in the numerator and
normalization, so there is no additional M factor. -/
theorem highBandKernelFixedPointDiscreteMean_error
    (p M : ℕ) (hM : 0 < M) (ξ : ℝ) (samples : ℕ → GFx)
    (ε : ℝ) (hε : 0 ≤ ε)
    (hsample : ∀ j ∈ Finset.range M,
      ‖GFx.val p (samples j) -
        highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)‖ ≤ ε) :
    ‖highBandKernelFixedPointDiscreteMean p M samples -
        highBandKernelDiscreteMean M ξ‖ ≤ ε := by
  let a : ℂ := (M : ℂ)⁻¹
  have hMne : (M : ℂ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  have hsum :
      (∑ j ∈ Finset.range M, GFx.val p (samples j)) -
        (∑ j ∈ Finset.range M,
          highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)) =
        ∑ j ∈ Finset.range M,
          (GFx.val p (samples j) -
            highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)) := by
    rw [Finset.sum_sub_distrib]
  have hsumNorm :
      ‖∑ j ∈ Finset.range M,
          (GFx.val p (samples j) -
            highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j))‖
        ≤ (M : ℝ) * ε := by
    calc
      ‖∑ j ∈ Finset.range M,
          (GFx.val p (samples j) -
            highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j))‖
        ≤ ∑ j ∈ Finset.range M,
            ‖GFx.val p (samples j) -
              highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)‖ :=
          norm_sum_le _ _
      _ ≤ ∑ _j ∈ Finset.range M, ε := by
        apply Finset.sum_le_sum
        intro j hj
        exact hsample j hj
      _ = (M : ℝ) * ε := by simp
  have hnormA : ‖a‖ = 1 / (M : ℝ) := by
    dsimp [a]
    rw [norm_inv, Complex.norm_natCast, Real.norm_eq_abs,
      abs_of_pos (Nat.cast_pos.mpr hM)]
    ring
  have hmean :
      highBandKernelFixedPointDiscreteMean p M samples -
          highBandKernelDiscreteMean M ξ =
        a * (∑ j ∈ Finset.range M,
          (GFx.val p (samples j) -
            highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j))) := by
    simp only [highBandKernelFixedPointDiscreteMean,
      highBandKernelDiscreteMean, a]
    rw [← mul_sub, hsum]
  rw [hmean, norm_mul, hnormA]
  have hden : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  calc
    (1 / (M : ℝ)) *
        ‖∑ j ∈ Finset.range M,
          (GFx.val p (samples j) -
            highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j))‖
      ≤ (1 / (M : ℝ)) * ((M : ℝ) * ε) :=
        mul_le_mul_of_nonneg_left hsumNorm (by positivity)
    _ = ε := by
      field_simp

/-- An entrywise fixed-point sample error ε causes at most 4ε/3 absolute
error in the real trapezoidal value. -/
theorem highBandKernelFixedPointTrapezoidValue_error
    (p M : ℕ) (hM : 0 < M) (ξ : ℝ) (samples : ℕ → GFx)
    (ε : ℝ) (hε : 0 ≤ ε)
    (hsample : ∀ j ∈ Finset.range M,
      ‖GFx.val p (samples j) -
        highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)‖ ≤ ε) :
    |highBandKernelTrapezoidValue M ξ -
        highBandKernelFixedPointTrapezoidValue p M samples| ≤
      (4 / 3 : ℝ) * ε := by
  have hmean := highBandKernelFixedPointDiscreteMean_error
    p M hM ξ samples ε hε hsample
  unfold highBandKernelTrapezoidValue
    highBandKernelFixedPointTrapezoidValue
  rw [← mul_sub]
  rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 4 / 3)]
  calc
    |(highBandKernelDiscreteMean M ξ).re -
        (highBandKernelFixedPointDiscreteMean p M samples).re|
      ≤ ‖highBandKernelDiscreteMean M ξ -
          highBandKernelFixedPointDiscreteMean p M samples‖ :=
        Complex.abs_re_le_norm _
    _ ≤ ε := by
      simpa only [norm_sub_rev] using hmean

/-- The analytic alias error and the certified fixed-point sample error
add without an extra sample-count factor. -/
theorem highBandKernelFixedPointTrapezoid_total_error
    (p M : ℕ) (hM : 0 < M) (U ξ : ℝ)
    (hU : 0 ≤ U) (hξ : |ξ| ≤ U)
    (hMU : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ))
    (hA : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)))
    (samples : ℕ → GFx) (ε : ℝ) (hε : 0 ≤ ε)
    (hsample : ∀ j ∈ Finset.range M,
      ‖GFx.val p (samples j) -
        highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)‖ ≤ ε) :
    |highBandKernel ξ -
        highBandKernelFixedPointTrapezoidValue p M samples| ≤
      highBandAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ +
        (4 / 3 : ℝ) * ε := by
  have hanalytic := highBandKernelTrapezoidValue_error
    M hM U ξ hU hξ hMU hA
  have hfixed := highBandKernelFixedPointTrapezoidValue_error
    p M hM ξ samples ε hε hsample
  calc
    |highBandKernel ξ -
        highBandKernelFixedPointTrapezoidValue p M samples|
      ≤ |highBandKernel ξ - highBandKernelTrapezoidValue M ξ| +
          |highBandKernelTrapezoidValue M ξ -
            highBandKernelFixedPointTrapezoidValue p M samples| :=
        abs_sub_le _ _ _
    _ ≤ highBandAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ +
          (4 / 3 : ℝ) * ε :=
        add_le_add hanalytic hfixed

end ThreeTen
end DirichletDivisor
