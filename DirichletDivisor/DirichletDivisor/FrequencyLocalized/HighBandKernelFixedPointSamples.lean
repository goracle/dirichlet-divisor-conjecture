module

public import DirichletDivisor.FrequencyLocalized.HighBandKernelTrapezoid
public import DirichletDivisor.FrequencyLocalized.HighBandKernelTrapezoidError
public import DirichletDivisor.FrequencyLocalized.FixedPointArith
public import DirichletDivisor.FrequencyLocalized.FixedPointExpWide
public import DirichletDivisor.FrequencyLocalized.FixedPointRealExp
public import DirichletDivisor.FrequencyLocalized.FixedPointBump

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
        add_le_add le_rfl
          (mul_le_mul_of_nonneg_right hwBound hεz)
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
    rw [norm_inv, Complex.norm_natCast, one_div]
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
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  calc
    |(highBandKernelDiscreteMean M ξ).re -
        (highBandKernelFixedPointDiscreteMean p M samples).re|
      ≤ ‖highBandKernelDiscreteMean M ξ -
          highBandKernelFixedPointDiscreteMean p M samples‖ :=
        by
          have h := Complex.abs_re_le_norm (highBandKernelDiscreteMean M ξ -
            highBandKernelFixedPointDiscreteMean p M samples)
          rwa [Complex.sub_re] at h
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
      highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ +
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
    _ ≤ highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ +
          (4 / 3 : ℝ) * ε :=
        add_le_add hanalytic hfixed



/-- Entrywise certificate for a complete rounded weight-phase sample table.
The exact factorization of the periodized integrand is supplied explicitly;
this separates the fixed-point arithmetic proof from the Gevrey weight
evaluation proof. -/
theorem highBandKernelFixedPointProductSamples_entrywise_error
    (p M : ℕ) (ξ εw εz : ℝ)
    (weights phases : ℕ → GFx)
    (w : ℕ → ℝ) (z : ℕ → ℂ)
    (hεw : 0 ≤ εw) (hεz : 0 ≤ εz)
    (hw0 : ∀ j ∈ Finset.range M, 0 ≤ w j)
    (hwBound : ∀ j ∈ Finset.range M, w j ≤ 9 / 4)
    (hz : ∀ j ∈ Finset.range M, ‖z j‖ ≤ 1)
    (hweight : ∀ j ∈ Finset.range M,
      ‖GFx.val p (weights j) - (w j : ℂ)‖ ≤ εw)
    (hphase : ∀ j ∈ Finset.range M,
      ‖GFx.val p (phases j) - z j‖ ≤ εz)
    (hfactor : ∀ j ∈ Finset.range M,
      highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j) =
        (w j : ℂ) * z j) :
    ∀ j ∈ Finset.range M,
      ‖GFx.val p
          (highBandKernelFixedPointSample p (weights j) (phases j)) -
        highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)‖ ≤
        1 / 2 ^ p + εw * (1 + εz) + (9 / 4) * εz := by
  intro j hj
  rw [hfactor j hj]
  exact highBandKernelFixedPointSample_error
    p (weights j) (phases j) (w j) (z j) εw εz
    (hw0 j hj) (hwBound j hj) hεw hεz (hz j hj)
    (hweight j hj) (hphase j hj)

/-- End-to-end single-kernel error from certified weight and phase samples.
The arithmetic contribution is one fixed-point rounding per node plus the
certified real-weight and phase errors; the Fourier aliasing term is
independent of the number of nodes. -/
theorem highBandKernelFixedPointTrapezoid_total_error_of_factors
    (p M : ℕ) (hM : 0 < M) (U ξ : ℝ)
    (hU : 0 ≤ U) (hξ : |ξ| ≤ U)
    (hMU : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ))
    (hA : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)))
    (weights phases : ℕ → GFx) (w : ℕ → ℝ) (z : ℕ → ℂ)
    (εw εz : ℝ) (hεw : 0 ≤ εw) (hεz : 0 ≤ εz)
    (hw0 : ∀ j ∈ Finset.range M, 0 ≤ w j)
    (hwBound : ∀ j ∈ Finset.range M, w j ≤ 9 / 4)
    (hz : ∀ j ∈ Finset.range M, ‖z j‖ ≤ 1)
    (hweight : ∀ j ∈ Finset.range M,
      ‖GFx.val p (weights j) - (w j : ℂ)‖ ≤ εw)
    (hphase : ∀ j ∈ Finset.range M,
      ‖GFx.val p (phases j) - z j‖ ≤ εz)
    (hfactor : ∀ j ∈ Finset.range M,
      highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j) =
        (w j : ℂ) * z j) :
    |highBandKernel ξ -
        highBandKernelFixedPointTrapezoidValue p M
          (fun j => highBandKernelFixedPointSample p
            (weights j) (phases j))| ≤
      highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ +
        (4 / 3 : ℝ) *
          (1 / 2 ^ p + εw * (1 + εz) + (9 / 4) * εz) := by
  apply highBandKernelFixedPointTrapezoid_total_error
    p M hM U ξ hU hξ hMU hA
    (fun j => highBandKernelFixedPointSample p (weights j) (phases j))
    (1 / 2 ^ p + εw * (1 + εz) + (9 / 4) * εz)
    (by positivity)
  exact highBandKernelFixedPointProductSamples_entrywise_error
    p M ξ εw εz weights phases w z hεw hεz
    hw0 hwBound hz hweight hphase hfactor

/-- Transfer a uniform certified fixed-point approximation of the kernel
through the actual dyadic interiors. The once-per-product common pair set is
charged once, exactly as in the analytic grid-error theorem. -/
theorem highBandDyadicInteriorPairSet_fixedPointKernel_sum_error
    (N Y : ℕ) (U H ε : ℝ) (J : ℕ)
    (approx : ℝ → ℝ)
    (hH : 0 < H) (hU : 0 ≤ U) (hε : 0 ≤ ε)
    (happrox : ∀ ξ : ℝ, |ξ| ≤ U →
      |highBandKernel ξ - approx ξ| ≤ ε) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p approx)| ≤
      (J : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H) * ε := by
  apply highBandDyadicInteriorPairSet_approx_error
    N Y U H ε J approx hH hε
  intro j hj p hp
  apply happrox
  have hT : 0 < H * (2 : ℝ) ^ (j + 1) := by positivity
  have hHT : H ≤ H * (2 : ℝ) ^ (j + 1) := by
    have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
      one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
    calc
      H = H * 1 := by ring
      _ ≤ H * (2 : ℝ) ^ (j + 1) :=
        mul_le_mul_of_nonneg_left hpow hH.le
  exact highBandBandInteriorPairSet_frequency_abs_le
    N Y U H (H * (2 : ℝ) ^ (j + 1)) hT hU hp



/-- The unnormalized Gevrey bump takes values in [0,1]. -/
theorem highBandFixedPoint_bump_nonneg_le_one (u : ℝ) :
    0 ≤ bump u ∧ bump u ≤ 1 := by
  constructor
  · exact bump_nonneg u
  · by_cases hu : u ^ 2 < 1
    · rw [bump_eq_exp u hu]
      apply Real.exp_le_one_iff.mpr
      have hden : 0 < 1 - u ^ 2 := by linarith
      exact neg_nonpos.mpr (one_div_pos.mpr hden).le
    · have harg : 1 - u ^ 2 ≤ 0 := by linarith
      unfold bump expNegInvGlue
      simp [harg]

/-- The reciprocal of the normalizing mass is positive and at most four. -/
theorem highBandFixedPoint_bumpMass_inv_bounds :
    0 < bumpMass⁻¹ ∧ bumpMass⁻¹ ≤ 4 := by
  constructor
  · exact inv_pos.mpr bumpMass_pos
  · calc bumpMass⁻¹ ≤ ((1 / 4 : ℝ))⁻¹ := inv_anti₀ (by norm_num) bumpMass_ge
      _ = 4 := by norm_num

/-- Fixed-point approximation to the normalized Gevrey bump at a dyadic
argument. The reciprocal of the fixed normalizing mass is supplied with a
certificate. -/
def highBandKernelFixedPointEtaDyadic
    (p q : ℕ) (U : ℤ) (massInv : GFx) : GFx :=
  GFx.mulR q (GFx.bumpDyadicFixed p q U) massInv

/-- A certified normalized eta value from the dyadic bump evaluator. All
N-dependent work is confined to the dyadic bump sample; massInv is a
precision-dependent approximation to the fixed scalar 1/bumpMass. -/
theorem highBandKernelFixedPointEtaDyadic_error
    (p q : ℕ) (U : ℤ) (massInv : GFx)
    (hqp : 2 * p ≤ q)
    (hU : U * U < (2 : ℤ) ^ (2 * p))
    (hbudget :
      (4 : ℝ) ^ (2 * p) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p)
    (εm : ℝ) (hεm : 0 ≤ εm)
    (hmassInv :
      ‖GFx.val q massInv - (bumpMass⁻¹ : ℂ)‖ ≤ εm) :
    ‖GFx.val q
        (highBandKernelFixedPointEtaDyadic p q U massInv) -
        (eta ((U : ℝ) / 2 ^ p) : ℂ)‖ ≤
      1 / 2 ^ q +
        (1 / 2 ^ p +
          (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
            (4 + εm) + εm := by
  let u : ℝ := (U : ℝ) / 2 ^ p
  let w : ℝ := bump u
  let m : ℝ := bumpMass⁻¹
  let a : ℂ := GFx.val q (GFx.bumpDyadicFixed p q U)
  let c : ℂ := GFx.val q massInv
  have hw0 : 0 ≤ w := (highBandFixedPoint_bump_nonneg_le_one u).1
  have hw1 : w ≤ 1 := (highBandFixedPoint_bump_nonneg_le_one u).2
  have hm0 : 0 ≤ m := (highBandFixedPoint_bumpMass_inv_bounds).1.le
  have hm1 : m ≤ 4 := (highBandFixedPoint_bumpMass_inv_bounds).2
  have hBump :
      ‖a - (w : ℂ)‖ ≤
        1 / 2 ^ p +
          (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q) := by
    simpa [a, u, w] using
      (GFx.bumpDyadicFixed_error_to_bump
        p q U hqp hU hbudget)
  have hMass : ‖c - (m : ℂ)‖ ≤ εm := by
    simpa [c, m] using hmassInv
  have hcNorm : ‖c‖ ≤ 4 + εm := by
    calc
      ‖c‖ = ‖(m : ℂ) + (c - (m : ℂ))‖ := by
        congr 1
        ring
      _ ≤ ‖(m : ℂ)‖ + ‖c - (m : ℂ)‖ := norm_add_le _ _
      _ ≤ 4 + εm := by
        rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hm0]
        linarith
  have hprod :
      ‖a * c - (w * m : ℝ)‖ ≤
        (1 / 2 ^ p +
          (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
            (4 + εm) + εm := by
    have hfactor :
        a * c - (w : ℂ) * (m : ℂ) =
          (a - (w : ℂ)) * c + (w : ℂ) * (c - (m : ℂ)) := by ring
    calc
      ‖a * c - (w * m : ℝ)‖
        = ‖(a - (w : ℂ)) * c + (w : ℂ) * (c - (m : ℂ))‖ := by
          rw [← hfactor, Complex.ofReal_mul]
      _ ≤ ‖(a - (w : ℂ)) * c‖ +
            ‖(w : ℂ) * (c - (m : ℂ))‖ := norm_add_le _ _
      _ = ‖a - (w : ℂ)‖ * ‖c‖ +
            w * ‖c - (m : ℂ)‖ := by
          rw [norm_mul, norm_mul, Complex.norm_real,
            Real.norm_eq_abs, abs_of_nonneg hw0]
      _ ≤ (1 / 2 ^ p +
            (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
              (4 + εm) + w * εm := by
          apply add_le_add
          · exact mul_le_mul hBump hcNorm (norm_nonneg _) (by positivity)
          · exact mul_le_mul_of_nonneg_left hMass hw0
      _ ≤ (1 / 2 ^ p +
            (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
              (4 + εm) + εm :=
          by linarith [mul_le_mul_of_nonneg_right hw1 hεm]
  have hround := GFx.mulR_error q (GFx.bumpDyadicFixed p q U) massInv
  have heta : eta u = w * m := by
    simp [eta, u, w, m, div_eq_mul_inv]
  calc
    ‖GFx.val q
        (highBandKernelFixedPointEtaDyadic p q U massInv) -
        (eta u : ℂ)‖
      ≤ ‖GFx.val q
            (GFx.mulR q (GFx.bumpDyadicFixed p q U) massInv) -
            GFx.val q (GFx.bumpDyadicFixed p q U) *
              GFx.val q massInv‖ +
          ‖a * c - (eta u : ℂ)‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q +
          ((1 / 2 ^ p +
            (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
              (4 + εm) + εm) := by
        apply add_le_add hround
        simpa [a, c, heta] using hprod
    _ = 1 / 2 ^ q +
          (1 / 2 ^ p +
            (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
              (4 + εm) + εm := by ring



/-! ## The integrated cutoff is a difference of primitive values -/

/-- Exact primitive of the normalized Gevrey bump. -/
noncomputable def highBandEtaPrimitive (x : ℝ) : ℝ :=
  ∫ u in (-1 : ℝ)..x, eta u

/-- The difference of two primitive values is the eta integral over the
interval between their endpoints. -/
theorem highBandEtaPrimitive_sub (a b : ℝ) :
    highBandEtaPrimitive b - highBandEtaPrimitive a =
      ∫ u in a..b, eta u := by
  have hsplit :=
    intervalIntegral.integral_add_adjacent_intervals
      (eta_intervalIntegrable (-1) a) (eta_intervalIntegrable a b)
  dsimp [highBandEtaPrimitive]
  calc
    (∫ u in (-1 : ℝ)..b, eta u) -
        (∫ u in (-1 : ℝ)..a, eta u)
      = ((∫ u in (-1 : ℝ)..a, eta u) +
          (∫ u in a..b, eta u)) -
            (∫ u in (-1 : ℝ)..a, eta u) := by rw [← hsplit]
    _ = ∫ u in a..b, eta u := by ring

/-- The active high-band cutoff is exactly the primitive difference. -/
theorem highThetaBand_eq_etaPrimitive (v : ℝ) :
    highThetaBand v =
      highBandEtaPrimitive (6 * v - 5) -
        highBandEtaPrimitive (3 * v - 5) := by
  rw [highThetaBand_eq_intervalIntegral]
  symm
  exact highBandEtaPrimitive_sub (3 * v - 5) (6 * v - 5)

/-- A uniform primitive approximation with error epsilon transfers to the
integrated active cutoff with error 2*epsilon. -/
theorem highThetaBand_primitiveApprox_error
    (primitiveApprox : ℝ → ℝ) (ε v : ℝ)
    (hε : 0 ≤ ε)
    (hprimitive : ∀ x : ℝ,
      |primitiveApprox x - highBandEtaPrimitive x| ≤ ε) :
    |(primitiveApprox (6 * v - 5) -
        primitiveApprox (3 * v - 5)) - highThetaBand v| ≤
      2 * ε := by
  let a : ℝ := 3 * v - 5
  let b : ℝ := 6 * v - 5
  have hA := hprimitive a
  have hB := hprimitive b
  rw [highThetaBand_eq_etaPrimitive]
  change |(primitiveApprox b - primitiveApprox a) -
      (highBandEtaPrimitive b - highBandEtaPrimitive a)| ≤ _
  have e : (primitiveApprox b - primitiveApprox a) -
      (highBandEtaPrimitive b - highBandEtaPrimitive a) =
      (primitiveApprox b - highBandEtaPrimitive b) -
        (primitiveApprox a - highBandEtaPrimitive a) := by ring
  rw [e]
  calc
    |(primitiveApprox b - highBandEtaPrimitive b) -
        (primitiveApprox a - highBandEtaPrimitive a)| ≤
      |primitiveApprox b - highBandEtaPrimitive b| +
        |primitiveApprox a - highBandEtaPrimitive a| :=
      abs_sub _ _
    _ ≤ ε + ε := add_le_add hB hA
    _ = 2 * ε := by ring

/-- Approximation to the full real high-band Poisson weight from a
primitive table. The factor 9/4 is the sharp elementary upper bound for
v^(-2) on the support interval [2/3,2]. -/
noncomputable def highBandKernelWeightFromPrimitive
    (primitiveApprox : ℝ → ℝ) (v : ℝ) : ℝ :=
  (primitiveApprox (6 * v - 5) -
    primitiveApprox (3 * v - 5)) * v ^ (-2 : ℝ)

/-- Endpoint primitive accuracy epsilon gives full high-band weight accuracy
at most 9*epsilon/2 on the supported interval. -/
theorem highBandKernelWeightFromPrimitive_error
    (primitiveApprox : ℝ → ℝ) (ε v : ℝ)
    (hε : 0 ≤ ε) (hvlo : 2 / 3 ≤ v) (hvhi : v ≤ 2)
    (hprimitive : ∀ x : ℝ,
      |primitiveApprox x - highBandEtaPrimitive x| ≤ ε) :
    |highBandKernelWeightFromPrimitive primitiveApprox v -
        highThetaBand v * v ^ (-2 : ℝ)| ≤
      (9 / 2 : ℝ) * ε := by
  have hvpos : 0 < v := by linarith
  have hcut := highThetaBand_primitiveApprox_error
    primitiveApprox ε v hε hprimitive
  have hpow0 : 0 ≤ v ^ (-2 : ℝ) :=
    Real.rpow_nonneg hvpos.le _
  have hpow1 : v ^ (-2 : ℝ) ≤ 9 / 4 := by
    calc
      v ^ (-2 : ℝ) ≤ (2 / 3 : ℝ) ^ (-2 : ℝ) :=
        Real.rpow_le_rpow_of_nonpos (by norm_num) hvlo (by norm_num)
      _ = 9 / 4 := by norm_num
  calc
    |highBandKernelWeightFromPrimitive primitiveApprox v -
        highThetaBand v * v ^ (-2 : ℝ)|
      = |(primitiveApprox (6 * v - 5) -
            primitiveApprox (3 * v - 5)) -
          highThetaBand v| * v ^ (-2 : ℝ) := by
            rw [highBandKernelWeightFromPrimitive]
            rw [show
              ((primitiveApprox (6 * v - 5) -
                primitiveApprox (3 * v - 5)) * v ^ (-2 : ℝ)) -
                highThetaBand v * v ^ (-2 : ℝ) =
              ((primitiveApprox (6 * v - 5) -
                primitiveApprox (3 * v - 5)) - highThetaBand v) *
                v ^ (-2 : ℝ) by ring]
            rw [abs_mul, abs_of_nonneg hpow0]
    _ ≤ (2 * ε) * (9 / 4) :=
      mul_le_mul hcut hpow1 hpow0 (le_trans (abs_nonneg _) hcut)
    _ = (9 / 2 : ℝ) * ε := by ring

/-- Fixed-point oscillatory phase produced by the range-reduced wide
complex exponential routine. -/
def highBandKernelFixedPointPhase (p : ℕ) (T : ℤ) : GFx :=
  GFx.expIwide p T

/-- The wide complex exponential gives a certified phase value at scale
p+2. An additional bound for the rational phase argument transfers this
to the exact oscillatory phase needed by a high-band sample. -/
theorem highBandKernelFixedPointPhase_error
    (p : ℕ) (hp : 5 ≤ p) (T : ℤ) (θ εθ : ℝ)
    (hT : |(T : ℝ)| ≤ 4 * 2 ^ p)
    (hεθ : 0 ≤ εθ)
    (hphase :
      ‖Complex.exp
          (Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ)) -
        Complex.exp (Complex.I * (θ : ℂ))‖ ≤ εθ) :
    ‖GFx.val (p + 2) (highBandKernelFixedPointPhase p T) -
        Complex.exp (Complex.I * (θ : ℂ))‖ ≤
      (18 * (((p + 2 : ℕ) : ℝ) + 4) + 4) / 2 ^ (p + 2) + εθ := by
  have hw := GFx.expIwide_error p hp T hT
  calc
    ‖GFx.val (p + 2) (highBandKernelFixedPointPhase p T) -
        Complex.exp (Complex.I * (θ : ℂ))‖
      ≤ ‖GFx.val (p + 2) (GFx.expIwide p T) -
            Complex.exp
              (Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ))‖ +
          ‖Complex.exp
              (Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ)) -
            Complex.exp (Complex.I * (θ : ℂ))‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ (18 * (((p + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p + 2) + εθ :=
      add_le_add hw hphase

/-- Fixed-point real exponential produced by range-reduced repeated
squaring. The argument certificate below is intentionally explicit: it
isolates the rational exponent reduction from the fixed-point Horner and
squaring arithmetic. -/
def highBandKernelFixedPointRealExp
    (q k : ℕ) (T : ℤ) : GFx :=
  GFx.expRealWide q k T

/-- Certified real exponential at an exact target once the rational
range-reduced exponent has been related to that target. -/
theorem highBandKernelFixedPointRealExp_error
    (p q k : ℕ) (T : ℤ) (x εx : ℝ)
    (hT : |(T : ℝ)| ≤ 2 ^ q) (hTneg : (T : ℤ) ≤ 0)
    (hbudget :
      (4 : ℝ) ^ k * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p)
    (hεx : 0 ≤ εx)
    (harg :
      ‖Complex.exp ((((T : ℝ) / 2 ^ q : ℝ) : ℂ)) ^ (2 ^ k) -
        (Real.exp (-x) : ℂ)‖ ≤ εx) :
    ‖GFx.val q (highBandKernelFixedPointRealExp q k T) -
        (Real.exp (-x) : ℂ)‖ ≤
      1 / 2 ^ p + εx := by
  have hw := GFx.expRealWide_error_le p q k T hT hTneg hbudget
  calc
    ‖GFx.val q (highBandKernelFixedPointRealExp q k T) -
        (Real.exp (-x) : ℂ)‖
      ≤ ‖GFx.val q (GFx.expRealWide q k T) -
            Complex.exp ((((T : ℝ) / 2 ^ q : ℝ) : ℂ)) ^ (2 ^ k)‖ +
          ‖Complex.exp ((((T : ℝ) / 2 ^ q : ℝ) : ℂ)) ^ (2 ^ k) -
            (Real.exp (-x) : ℂ)‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ p + εx :=
      add_le_add hw harg



/-- End-to-end high-band fixed-point trapezoid certificate from an
approximated primitive. At each equally spaced quadrature node, the caller
supplies a real coordinate, a fixed-point phase, and the exact factorization
of the periodized integrand. The weight certificate is obtained from the
two primitive endpoint values. -/
theorem highBandKernelFixedPointTrapezoid_total_error_of_primitive
    (p M : ℕ) (hM : 0 < M) (U ξ : ℝ)
    (hU : 0 ≤ U) (hξ : |ξ| ≤ U)
    (hMU : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ))
    (hA : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)))
    (v : ℕ → ℝ) (primitiveApprox : ℝ → ℝ)
    (weights phases : ℕ → GFx) (z : ℕ → ℂ)
    (εF εarith εz : ℝ)
    (hεF : 0 ≤ εF) (hεarith : 0 ≤ εarith) (hεz : 0 ≤ εz)
    (hv : ∀ j ∈ Finset.range M, 2 / 3 ≤ v j ∧ v j ≤ 2)
    (hprimitive : ∀ x : ℝ,
      |primitiveApprox x - highBandEtaPrimitive x| ≤ εF)
    (harith : ∀ j ∈ Finset.range M,
      ‖GFx.val p (weights j) -
        (highBandKernelWeightFromPrimitive primitiveApprox (v j) : ℂ)‖
          ≤ εarith)
    (hz : ∀ j ∈ Finset.range M, ‖z j‖ ≤ 1)
    (hphase : ∀ j ∈ Finset.range M,
      ‖GFx.val p (phases j) - z j‖ ≤ εz)
    (hfactor : ∀ j ∈ Finset.range M,
      highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j) =
        ((highThetaBand (v j) * (v j) ^ (-2 : ℝ) : ℝ) : ℂ) * z j) :
    |highBandKernel ξ -
        highBandKernelFixedPointTrapezoidValue p M
          (fun j => highBandKernelFixedPointSample p (weights j) (phases j))| ≤
      highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ +
        (4 / 3 : ℝ) *
          (1 / 2 ^ p +
            (εarith + (9 / 2 : ℝ) * εF) * (1 + εz) +
            (9 / 4) * εz) := by
  let εsample : ℝ :=
    1 / 2 ^ p +
      (εarith + (9 / 2 : ℝ) * εF) * (1 + εz) +
      (9 / 4) * εz
  have hsample : ∀ j ∈ Finset.range M,
      ‖GFx.val p
          (highBandKernelFixedPointSample p (weights j) (phases j)) -
        highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)‖
          ≤ εsample := by
    intro j hj
    obtain ⟨hvlo, hvhi⟩ := hv j hj
    have hW := highBandKernelWeightFromPrimitive_error
      primitiveApprox εF (v j) hεF hvlo hvhi hprimitive
    have hweight :
        ‖GFx.val p (weights j) -
          ((highThetaBand (v j) * (v j) ^ (-2 : ℝ) : ℝ) : ℂ)‖ ≤
          εarith + (9 / 2 : ℝ) * εF := by
      have hW' : ‖((highBandKernelWeightFromPrimitive primitiveApprox (v j) : ℝ) : ℂ) -
          ((highThetaBand (v j) * (v j) ^ (-2 : ℝ) : ℝ) : ℂ)‖ ≤ (9 / 2 : ℝ) * εF := by
        rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
        exact hW
      calc
        _ = ‖(GFx.val p (weights j) -
              ((highBandKernelWeightFromPrimitive primitiveApprox (v j) : ℝ) : ℂ)) +
            (((highBandKernelWeightFromPrimitive primitiveApprox (v j) : ℝ) : ℂ) -
              ((highThetaBand (v j) * (v j) ^ (-2 : ℝ) : ℝ) : ℂ))‖ := by
          congr 1; ring
        _ ≤ _ := norm_add_le _ _
        _ ≤ _ := add_le_add (harith j hj) hW'
    rw [hfactor j hj]
    exact highBandKernelFixedPointSample_error
      p (weights j) (phases j)
      (highThetaBand (v j) * (v j) ^ (-2 : ℝ)) (z j)
      (εarith + (9 / 2 : ℝ) * εF) εz
      (mul_nonneg (highThetaBand_nonneg (v j) (by linarith))
        (Real.rpow_nonneg (by linarith) _))
      (by
        have hpow0 : 0 ≤ (v j) ^ (-2 : ℝ) :=
          Real.rpow_nonneg (by linarith) _
        have hpow : (v j) ^ (-2 : ℝ) ≤ 9 / 4 := by
          calc
            (v j) ^ (-2 : ℝ) ≤ (2 / 3 : ℝ) ^ (-2 : ℝ) :=
              Real.rpow_le_rpow_of_nonpos (by norm_num) hvlo (by norm_num)
            _ = 9 / 4 := by norm_num
        have hband : highThetaBand (v j) ≤ 1 :=
          highThetaBand_le_one (v j)
        calc
          highThetaBand (v j) * (v j) ^ (-2 : ℝ)
              ≤ 1 * (v j) ^ (-2 : ℝ) :=
            mul_le_mul_of_nonneg_right hband hpow0
          _ ≤ 1 * (9 / 4) :=
            mul_le_mul_of_nonneg_left hpow (by norm_num)
          _ = 9 / 4 := by ring)
      (add_nonneg hεarith (mul_nonneg (by norm_num) hεF))
      hεz (hz j hj) hweight (hphase j hj)
  simpa [εsample] using
    (highBandKernelFixedPointTrapezoid_total_error
      p M hM U ξ hU hξ hMU hA
      (fun j => highBandKernelFixedPointSample p (weights j) (phases j))
      εsample (by positivity) hsample)



theorem highBandKernelPeriod_pos' : (0 : ℝ) < highBandKernelPeriod := by
  unfold highBandKernelPeriod
  norm_num

/-- Real representative in (2/3, 2] of the j-th equally spaced circle node. -/
noncomputable def highBandKernelGridNodeCoordinate (M j : ℕ) : ℝ :=
  toIocMod highBandKernelPeriod_pos' (2 / 3 : ℝ)
    ((j : ℝ) * highBandKernelPeriod / (M : ℝ))

theorem highBandKernelGridNodeCoordinate_mem (M j : ℕ) :
    2 / 3 ≤ highBandKernelGridNodeCoordinate M j ∧
      highBandKernelGridNodeCoordinate M j ≤ 2 := by
  have h := toIocMod_mem_Ioc highBandKernelPeriod_pos' (2 / 3 : ℝ)
    ((j : ℝ) * highBandKernelPeriod / (M : ℝ))
  have hp : (2 / 3 : ℝ) + highBandKernelPeriod = 2 := by
    unfold highBandKernelPeriod
    norm_num
  unfold highBandKernelGridNodeCoordinate
  constructor
  · exact h.1.le
  · have := h.2
    linarith


/-- Integer numerator for the real trapezoid node in the fundamental
interval (2/3,2]. Low indices are translated by one period; high indices
already lie in the chosen interval. -/
def highBandKernelGridNodeNumerator (M j : ℕ) : ℤ :=
  if 2 * j ≤ M then (4 : ℤ) * j + 4 * M else (4 : ℤ) * j

/-- The common positive denominator of every rational trapezoid node. -/
def highBandKernelGridNodeDenominator (M : ℕ) : ℤ :=
  3 * M

/-- Every real representative used by the trapezoidal evaluator is exactly
the rational number formed by the integer numerator over 3M. -/
theorem highBandKernelGridNodeCoordinate_eq_rational
    (M j : ℕ) (hM : 0 < M) (hj : j < M) :
    highBandKernelGridNodeCoordinate M j =
      (highBandKernelGridNodeNumerator M j : ℝ) /
        (highBandKernelGridNodeDenominator M : ℝ) := by
  let t : ℝ := (j : ℝ) * highBandKernelPeriod / (M : ℝ)
  let c : ℝ :=
    (highBandKernelGridNodeNumerator M j : ℝ) /
      (highBandKernelGridNodeDenominator M : ℝ)
  have hMcast : 0 < (M : ℝ) := by exact_mod_cast hM
  have hperiod : highBandKernelPeriod = 4 / 3 := by
    unfold highBandKernelPeriod
    norm_num
  have hp : (2 / 3 : ℝ) + highBandKernelPeriod = 2 := by
    rw [hperiod]
    norm_num
  change toIocMod highBandKernelPeriod_pos' (2 / 3 : ℝ) t = c
  rw [toIocMod_eq_iff]
  by_cases hcut : 2 * j ≤ M
  · have hnum :
        (highBandKernelGridNodeNumerator M j : ℝ) =
          4 * (j : ℝ) + 4 * (M : ℝ) := by
      simp [highBandKernelGridNodeNumerator, hcut]
      push_cast
      ring
    have hc : c = t + 4 / 3 := by
      dsimp [c, highBandKernelGridNodeDenominator]
      rw [hnum, hperiod]
      dsimp [t]
      field_simp
      <;> ring
    have ht0 : 0 ≤ t := by
      dsimp [t]
      rw [hperiod]
      positivity
    have htBound : t ≤ 2 / 3 := by
      dsimp [t]
      rw [hperiod]
      apply (div_le_iff₀ hMcast).2
      have hcutCast : 2 * (j : ℝ) ≤ (M : ℝ) := by
        exact_mod_cast hcut
      nlinarith
    refine ⟨?_, ⟨-1, ?_⟩⟩
    · change 2 / 3 < c ∧ c ≤ 2 / 3 + highBandKernelPeriod
      rw [hc]
      constructor <;> linarith [ht0, htBound, hp]
    · rw [hc]
      dsimp [t]
      rw [hperiod]
      simp
      ring
  · have hcut' : M < 2 * j := by omega
    have hnum :
        (highBandKernelGridNodeNumerator M j : ℝ) =
          4 * (j : ℝ) := by
      simp [highBandKernelGridNodeNumerator, hcut]
      push_cast
      ring
    have hc : c = t := by
      dsimp [c, highBandKernelGridNodeDenominator]
      rw [hnum, hperiod]
      dsimp [t]
      field_simp
      <;> ring
    have htBound : 2 / 3 < t := by
      dsimp [t]
      rw [hperiod]
      apply (lt_div_iff₀ hMcast).2
      have hcutCast : (M : ℝ) < 2 * (j : ℝ) := by
        exact_mod_cast hcut'
      nlinarith
    have htUpper : t < 4 / 3 := by
      dsimp [t]
      rw [hperiod]
      apply (div_lt_iff₀ hMcast).2
      have hjCast : (j : ℝ) < (M : ℝ) := by
        exact_mod_cast hj
      nlinarith
    refine ⟨?_, ⟨0, ?_⟩⟩
    · change 2 / 3 < c ∧ c ≤ 2 / 3 + highBandKernelPeriod
      rw [hc]
      constructor
      · exact htBound
      · rw [hp]
        exact le_trans htUpper.le (by norm_num : (4 / 3 : ℝ) ≤ 2)
    · rw [hc]
      dsimp [t]
      simp
theorem highBandKernelGridNodeCoordinate_coe (M j : ℕ) :
    ((highBandKernelGridNodeCoordinate M j : ℝ) :
        AddCircle highBandKernelPeriod) = highBandKernelGridPoint M j := by
  unfold highBandKernelGridNodeCoordinate highBandKernelGridPoint
  rw [← self_sub_toIocDiv_zsmul highBandKernelPeriod_pos' (2 / 3 : ℝ)
    ((j : ℝ) * highBandKernelPeriod / (M : ℝ))]
  rw [AddCircle.coe_sub, AddCircle.coe_zsmul, AddCircle.coe_period,
    smul_zero, sub_zero]

/-- Exact oscillatory phase at a real representative of a trapezoid node. -/
noncomputable def highBandKernelGridNodePhase
    (M j : ℕ) (ξ : ℝ) : ℂ :=
  Complex.exp
    (Complex.I *
      ((2 * Real.pi * ξ *
        highBandKernelGridNodeCoordinate M j : ℝ) : ℂ))

/-- The exact high-band sample phase has unit modulus. -/
theorem highBandKernelGridNodePhase_norm
    (M j : ℕ) (ξ : ℝ) :
    ‖highBandKernelGridNodePhase M j ξ‖ = 1 := by
  unfold highBandKernelGridNodePhase
  rw [Complex.norm_exp]
  have hreal :
      (Complex.I *
        ((2 * Real.pi * ξ *
          highBandKernelGridNodeCoordinate M j : ℝ) : ℂ)).re = 0 := by
    simp [Complex.mul_re]
  rw [hreal]
  simp

theorem highBandKernelPeriodicFunction_gridPoint_factor'
    (M j : ℕ) (ξ : ℝ) :
    highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j) =
      ((highThetaBand (highBandKernelGridNodeCoordinate M j) *
        (highBandKernelGridNodeCoordinate M j) ^ (-2 : ℝ) : ℝ) : ℂ) *
        highBandKernelGridNodePhase M j ξ := by
  rw [← highBandKernelGridNodeCoordinate_coe]
  have hmem : highBandKernelGridNodeCoordinate M j ∈
      Set.Ioc (2 / 3 : ℝ) (2 / 3 + highBandKernelPeriod) :=
    toIocMod_mem_Ioc highBandKernelPeriod_pos' (2 / 3 : ℝ)
      ((j : ℝ) * highBandKernelPeriod / (M : ℝ))
  unfold highBandKernelPeriodicFunction
  show AddCircle.liftIoc highBandKernelPeriod (2 / 3 : ℝ)
    (highBandKernelPeriodicIntegrand ξ)
    ((highBandKernelGridNodeCoordinate M j : ℝ) :
      AddCircle highBandKernelPeriod) = _
  rw [AddCircle.liftIoc_coe_apply hmem]
  unfold highBandKernelPeriodicIntegrand highBandKernelGridNodePhase
  rw [mul_comm Complex.I]

/-- End-to-end fixed-point trapezoid certificate with the actual circle
grid nodes. The primitive approximation certifies the cutoff weight, and
the phase approximants are compared directly with the exact oscillatory
phase at the real representative. No extra sample-factorization premise is
needed: it follows from the periodized-integrand definition. -/
theorem highBandKernelFixedPointTrapezoid_total_error_of_grid_nodes
    (p M : ℕ) (hM : 0 < M) (U ξ : ℝ)
    (hU : 0 ≤ U) (hξ : |ξ| ≤ U)
    (hMU : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ))
    (hA : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)))
    (primitiveApprox : ℝ → ℝ)
    (weights phases : ℕ → GFx)
    (εF εarith εz : ℝ)
    (hεF : 0 ≤ εF) (hεarith : 0 ≤ εarith) (hεz : 0 ≤ εz)
    (hprimitive : ∀ x : ℝ,
      |primitiveApprox x - highBandEtaPrimitive x| ≤ εF)
    (harith : ∀ j ∈ Finset.range M,
      ‖GFx.val p (weights j) -
        (highBandKernelWeightFromPrimitive primitiveApprox
          (highBandKernelGridNodeCoordinate M j) : ℂ)‖ ≤ εarith)
    (hphase : ∀ j ∈ Finset.range M,
      ‖GFx.val p (phases j) -
        highBandKernelGridNodePhase M j ξ‖ ≤ εz) :
    |highBandKernel ξ -
        highBandKernelFixedPointTrapezoidValue p M
          (fun j => highBandKernelFixedPointSample p (weights j) (phases j))| ≤
      highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ +
        (4 / 3 : ℝ) *
          (1 / 2 ^ p +
            (εarith + (9 / 2 : ℝ) * εF) * (1 + εz) +
            (9 / 4) * εz) := by
  apply highBandKernelFixedPointTrapezoid_total_error_of_primitive
    p M hM U ξ hU hξ hMU hA
    (fun j => highBandKernelGridNodeCoordinate M j) primitiveApprox
    weights phases (fun j => highBandKernelGridNodePhase M j ξ)
    εF εarith εz hεF hεarith hεz
  · intro j hj
    exact highBandKernelGridNodeCoordinate_mem M j
  · exact hprimitive
  · exact harith
  · intro j hj
    exact (highBandKernelGridNodePhase_norm M j ξ).le
  · exact hphase
  · intro j hj
    exact highBandKernelPeriodicFunction_gridPoint_factor' M j ξ

end ThreeTen
end DirichletDivisor
