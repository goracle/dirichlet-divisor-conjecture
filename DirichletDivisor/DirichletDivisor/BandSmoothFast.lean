import DirichletDivisor.BandSmoothDecomp
import DirichletDivisor.BandOverhang

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset
open MeasureTheory

/-! # Fast evaluation of the actual truncated smoothed oscillatory sum

This file adds the quantitative estimate to the exact identity in BandSmoothDecomp.
The local cutoff retains reciprocal-column decay in the Taylor coefficients; columns
outside that range are discarded using sinc decay. The high-frequency overhang and
the raw Fourier tail also retain the box-spline decay, so the natural cutoff is on
the order of Y/h rather than the much larger unsmoothed absolute-tail scale.
-/

/-- Sum of the monomial fast-evaluation constants needed by a Taylor expansion. -/
noncomputable def fastConstPSum (_S T : ℝ) (d : ℕ) : ℝ :=
  ∑ k ∈ Finset.range d,
    fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T

theorem fastConstPSum_nonneg (_S T : ℝ) (d : ℕ) (hT : 0 ≤ T) :
    0 ≤ fastConstPSum _S T d := by
  unfold fastConstPSum
  apply Finset.sum_nonneg
  intro k hk
  exact fastConstP_nonneg (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T hT

/-- The aggregate Taylor-evaluation constant is monotone in the band endpoint. -/
theorem fastConstPSum_mono (_S T T' : ℝ) (d : ℕ)
    (hT : 0 ≤ T) (hTT' : T ≤ T') :
    fastConstPSum _S T d ≤ fastConstPSum _S T' d := by
  unfold fastConstPSum
  apply Finset.sum_le_sum
  intro k hk
  exact fastConstP_mono (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T T'
    (by have hk0 : 0 ≤ (k : ℝ) := Nat.cast_nonneg k; linarith)
    hT hTT'

/-- The factorial-weighted Taylor error is exponentially bounded with a
constant independent of the global cutoff S.  The local monomial cap is what
makes the exponent proportional to h r T rather than S. -/
theorem fastErrBand_exp_le
    (h : ℝ) (hh : 0 < h) (r d : ℕ) (S A T N : ℝ)
    (hT : 1 ≤ T) (hN : 0 < N) :
    fastErrBand h r d S A T N
      ≤ fastGrowthConstant * N ^ (-A) *
          Real.exp (16 * Real.pi * ((r : ℝ) * h) * T) := by
  classical
  let z : ℝ := (2 * Real.pi * ((r : ℝ) * h)) * (8 * T)
  have hrad : 0 ≤ 2 * Real.pi * ((r : ℝ) * h) := by positivity
  have hT0 : 0 ≤ 8 * T := by positivity
  have hz0 : 0 ≤ z := by dsimp [z]; positivity
  have hz : z = 16 * Real.pi * ((r : ℝ) * h) * T := by
    dsimp [z]
    ring
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN.le _
  have hK0 : 0 ≤ fastGrowthConstant := fastGrowthConstant_nonneg
  have hterm : ∀ k ∈ Finset.range d,
      (2 * Real.pi * ((r : ℝ) * h)) ^ k / (k.factorial : ℝ) *
          (fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T * N ^ (-A))
        ≤ fastGrowthConstant * N ^ (-A) *
            (z ^ k / (k.factorial : ℝ)) := by
    intro k hk
    have hfast := fastConstP_local_growth_le T k hT
    have hconst :
        fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T * N ^ (-A)
          ≤ fastGrowthConstant * (8 * T) ^ k * N ^ (-A) :=
      mul_le_mul_of_nonneg_right hfast hNA
    have hcoef0 :
        0 ≤ (2 * Real.pi * ((r : ℝ) * h)) ^ k / (k.factorial : ℝ) := by
      positivity
    calc
      _ ≤ (2 * Real.pi * ((r : ℝ) * h)) ^ k / (k.factorial : ℝ) *
          (fastGrowthConstant * (8 * T) ^ k * N ^ (-A)) :=
        mul_le_mul_of_nonneg_left hconst hcoef0
      _ = fastGrowthConstant * N ^ (-A) *
          (((2 * Real.pi * ((r : ℝ) * h)) ^ k * (8 * T) ^ k) /
            (k.factorial : ℝ)) := by
        ring
      _ = fastGrowthConstant * N ^ (-A) *
          (((2 * Real.pi * ((r : ℝ) * h) * (8 * T)) ^ k) /
            (k.factorial : ℝ)) := by
        rw [← mul_pow]
  unfold fastErrBand
  calc
    ∑ k ∈ Finset.range d,
        (2 * Real.pi * ((r : ℝ) * h)) ^ k / (k.factorial : ℝ) *
          (fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T * N ^ (-A))
      ≤ ∑ k ∈ Finset.range d,
          fastGrowthConstant * N ^ (-A) *
            (z ^ k / (k.factorial : ℝ)) :=
        Finset.sum_le_sum hterm
    _ = fastGrowthConstant * N ^ (-A) *
        ∑ k ∈ Finset.range d, z ^ k / (k.factorial : ℝ) := by
      rw [← Finset.mul_sum]
    _ ≤ fastGrowthConstant * N ^ (-A) * Real.exp z :=
      mul_le_mul_of_nonneg_left (Real.sum_le_exp_of_nonneg hz0 d)
        (mul_nonneg hK0 hNA)
    _ = fastGrowthConstant * N ^ (-A) *
        Real.exp (16 * Real.pi * ((r : ℝ) * h) * T) := by rw [hz]

/-- Logarithmic control of the exponential envelope.  If the total smoothing
scale satisfies `16 π r h T ≤ κ log N`, the factorial-weighted
Taylor error is bounded by `fastGrowthConstant * N^(κ-A)`.
In particular, the loss is controlled by the scale ratio, not by `S`
or the Taylor degree `d`. -/
theorem fastErrBand_log_le
    (h : ℝ) (hh : 0 < h) (r d : ℕ) (S A T N κ : ℝ)
    (hT : 1 ≤ T) (hN : 0 < N)
    (hscale : 16 * Real.pi * ((r : ℝ) * h) * T ≤ κ * Real.log N) :
    fastErrBand h r d S A T N
      ≤ fastGrowthConstant * N ^ (κ - A) := by
  have hexp := fastErrBand_exp_le h hh r d S A T N hT hN
  have hExpBase :
      Real.exp (16 * Real.pi * ((r : ℝ) * h) * T) ≤ N ^ κ := by
    calc
      Real.exp (16 * Real.pi * ((r : ℝ) * h) * T)
          ≤ Real.exp (κ * Real.log N) :=
        Real.exp_le_exp.mpr hscale
      _ = N ^ κ := by
        rw [Real.rpow_def_of_pos hN]
        congr 1
        ring
  have hcoef : 0 ≤ fastGrowthConstant * N ^ (-A) :=
    mul_nonneg fastGrowthConstant_nonneg (Real.rpow_nonneg hN.le _)
  calc
    fastErrBand h r d S A T N
        ≤ fastGrowthConstant * N ^ (-A) *
            Real.exp (16 * Real.pi * ((r : ℝ) * h) * T) := hexp
    _ ≤ fastGrowthConstant * N ^ (-A) * N ^ κ :=
      mul_le_mul_of_nonneg_left hExpBase hcoef
    _ = fastGrowthConstant * (N ^ (-A) * N ^ κ) := by ring
    _ = fastGrowthConstant * N ^ (-A + κ) := by
      rw [← Real.rpow_add hN]
    _ = fastGrowthConstant * N ^ (κ - A) := by
      congr 1
      congr 1
      ring

theorem fastConstP_le_PSum (_S T : ℝ) (d k : ℕ) (hT : 0 ≤ T) (hk : k < d) :
    fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T ≤ fastConstPSum _S T d := by
  unfold fastConstPSum
  exact Finset.single_le_sum
    (s := Finset.range d)
    (f := fun i : ℕ => fastConstP (max 0 ((i : ℝ) - 1)) ((i : ℝ) - 2) T)
    (a := k)
    (fun i hi => fastConstP_nonneg (max 0 ((i : ℝ) - 1)) ((i : ℝ) - 2) T hT)
    (Finset.mem_range.mpr hk)

/-- A coarse but explicit bound for the Taylor-weighted fast-column error.
It separates the universal Taylor coefficient growth from the finite sum of
locally capped monomial evaluator constants:
`fastErrBand ≤ d · max(1,2πrh)^d · fastConstPSum(T,d) · N^{-A}`. -/
theorem fastErrBand_coarse_le
    (h : ℝ) (hh : 0 < h) (r d : ℕ) (S A T N : ℝ)
    (hT : 0 ≤ T) (hN : 0 < N) :
    fastErrBand h r d S A T N
      ≤ (d : ℝ) * (max 1 (2 * Real.pi * ((r : ℝ) * h)) ^ d) *
          (fastConstPSum S T d * N ^ (-A)) := by
  classical
  let x : ℝ := 2 * Real.pi * ((r : ℝ) * h)
  let q : ℝ := max 1 x
  have hx0 : 0 ≤ x := by
    dsimp [x]
    positivity
  have hq1 : 1 ≤ q := by
    dsimp [q]
    exact le_max_left _ _
  have hxq : x ≤ q := by
    dsimp [q]
    exact le_max_right _ _
  have hq0 : 0 ≤ q := le_trans (by norm_num) hq1
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN.le _
  have hKsum : 0 ≤ fastConstPSum S T d :=
    fastConstPSum_nonneg S T d hT
  have hterm : ∀ k ∈ Finset.range d,
      x ^ k / (k.factorial : ℝ) *
          (fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T * N ^ (-A))
        ≤ q ^ d * (fastConstPSum S T d * N ^ (-A)) := by
    intro k hk
    have hklt : k < d := Finset.mem_range.1 hk
    have hkle : k ≤ d := Nat.le_of_lt hklt
    have hpow1 : x ^ k ≤ q ^ k := pow_le_pow_left₀ hx0 hxq k
    have hpow2 : q ^ k ≤ q ^ d := pow_le_pow_right₀ hq1 hkle
    have hpow : x ^ k ≤ q ^ d := hpow1.trans hpow2
    have hfac : (1 : ℝ) ≤ (k.factorial : ℝ) := by
      have hfacNat : 1 ≤ k.factorial := by
        have hpos := Nat.factorial_pos k
        omega
      exact_mod_cast hfacNat
    have hfac0 : (0 : ℝ) < (k.factorial : ℝ) := by
      exact_mod_cast (Nat.factorial_pos k)
    have hcoef : x ^ k / (k.factorial : ℝ) ≤ q ^ d := by
      apply (div_le_iff₀ hfac0).2
      calc
        x ^ k = x ^ k * 1 := by ring
        _ ≤ q ^ d * (k.factorial : ℝ) :=
          mul_le_mul hpow hfac (by positivity) (pow_nonneg hq0 d)
    have hK : fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
        ≤ fastConstPSum S T d :=
      fastConstP_le_PSum S T d k hT hklt
    have hK0 : 0 ≤ fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T :=
      fastConstP_nonneg (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T hT
    have hK' : fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T * N ^ (-A)
        ≤ fastConstPSum S T d * N ^ (-A) :=
      mul_le_mul_of_nonneg_right hK hNA
    exact mul_le_mul hcoef hK'
      (mul_nonneg hK0 hNA) (pow_nonneg hq0 d)
  unfold fastErrBand
  calc
    ∑ k ∈ Finset.range d,
        x ^ k / (k.factorial : ℝ) *
          (fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T * N ^ (-A))
      ≤ ∑ _k ∈ Finset.range d,
          q ^ d * (fastConstPSum S T d * N ^ (-A)) :=
        Finset.sum_le_sum hterm
    _ = (d : ℝ) * (q ^ d * (fastConstPSum S T d * N ^ (-A))) := by simp
    _ = (d : ℝ) * q ^ d * (fastConstPSum S T d * N ^ (-A)) := by ring
    _ = (d : ℝ) * (max 1 (2 * Real.pi * ((r : ℝ) * h)) ^ d) *
          (fastConstPSum S T d * N ^ (-A)) := by simp [q, x]

/-- The smoothed column-frequency sum is bounded by the coefficient mass.
The box-spline Fourier multiplier has absolute value at most one. 
 Use a convenient larger endpoint in the coarse Taylor envelope. -/
theorem fastErrBand_coarse_le_of_upper
    (h : ℝ) (hh : 0 < h) (r d : ℕ) (S A T T' N : ℝ)
    (hT : 0 ≤ T) (hTT' : T ≤ T') (hN : 0 < N) :
    fastErrBand h r d S A T N
      ≤ (d : ℝ) * (max 1 (2 * Real.pi * ((r : ℝ) * h)) ^ d) *
          (fastConstPSum S T' d * N ^ (-A)) := by
  have hcoarse := fastErrBand_coarse_le h hh r d S A T N hT hN
  have hsum := fastConstPSum_mono S T T' d hT hTT'
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN.le _
  have hpref : 0 ≤ (d : ℝ) * max 1 (2 * Real.pi * ((r : ℝ) * h)) ^ d := by
    positivity
  have hscaled :
      (d : ℝ) * max 1 (2 * Real.pi * ((r : ℝ) * h)) ^ d *
          (fastConstPSum S T d * N ^ (-A))
        ≤ (d : ℝ) * max 1 (2 * Real.pi * ((r : ℝ) * h)) ^ d *
          (fastConstPSum S T' d * N ^ (-A)) := by
    apply mul_le_mul_of_nonneg_left _ hpref
    exact mul_le_mul_of_nonneg_right hsum hNA
  exact hcoarse.trans hscaled

theorem hiFSmooth_abs_le (c : ℕ → ℝ) (C : ℝ)
    (Y : ℕ) (hc : ∀ a ∈ Icc 1 Y, |c a| ≤ C) (hC : 0 ≤ C)
    (h : ℝ) (hh : 0 < h) (r : ℕ) (N : ℝ) (n : ℕ) :
    |hiFSmooth c h r N Y n| ≤ (Y : ℝ) * C := by
  letI : MeasureTheory.IsProbabilityMeasure (unifH h) :=
    (compactMeanZero_unifH hh).prob
  unfold hiFSmooth
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  have hterm : ∀ a ∈ Icc 1 Y,
      |c a * (cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r *
        Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))))| ≤ C := by
    intro a ha
    have hsm : |cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ)))| ^ r ≤ 1 :=
      pow_le_one₀ (abs_nonneg _)
        (abs_cosM_le_one (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))))
    have hcos : |Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))| ≤ 1 :=
      Real.abs_cos_le_one _
    have hmul :
        |cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ)))| ^ r *
          |Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))| ≤ 1 := by
      calc
        _ ≤ 1 * 1 :=
          mul_le_mul hsm hcos (abs_nonneg _) zero_le_one
        _ = 1 := by norm_num
    rw [abs_mul, abs_mul, abs_pow]
    calc
      |c a| *
          (|cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ)))| ^ r *
            |Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))|)
        ≤ C * 1 :=
          mul_le_mul (hc a ha) hmul (by positivity) hC
      _ = C := by ring
  calc
    ∑ a ∈ Icc 1 Y,
        |c a * (cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r *
          Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))))|
      ≤ ∑ a ∈ Icc 1 Y, C := Finset.sum_le_sum (fun a ha => hterm a ha)
    _ = (Y : ℝ) * C := by simp

/-- A column-frequency sum is suppressed once the frequency lies beyond the
box-spline scale.  The estimate keeps the sinc factor instead of replacing it
by the trivial bound one. -/
theorem hiFSmooth_abs_le_decay
    (c : ℕ → ℝ) (C : ℝ) (Y : ℕ)
    (hc : ∀ a ∈ Icc 1 Y, |c a| ≤ C) (hC : 0 ≤ C)
    (h : ℝ) (hh : 0 < h) (r : ℕ) (N : ℝ) (n : ℕ)
    (B X0 : ℝ) (hN : 0 < N) (hX0 : 0 < X0)
    (hXr : N ^ B ≤ X0 ^ r)
    (hfreq : X0 * (Y : ℝ) ≤ 2 * Real.pi * (n : ℝ) * h) :
    |hiFSmooth c h r N Y n| ≤ (Y : ℝ) * C * N ^ (-B) := by
  have hNB : 0 ≤ N ^ (-B) := Real.rpow_nonneg hN.le _
  have hσ : ∀ a ∈ Icc 1 Y,
      |cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r| ≤ N ^ (-B) := by
    intro a ha
    have ha0 : 0 < (a : ℝ) := by
      exact_mod_cast (Finset.mem_Icc.1 ha).1
    have haY : (a : ℝ) ≤ (Y : ℝ) := by
      exact_mod_cast (Finset.mem_Icc.1 ha).2
    have hnum : X0 * (a : ℝ) ≤ 2 * Real.pi * (n : ℝ) * h :=
      (mul_le_mul_of_nonneg_left haY hX0.le).trans hfreq
    have hch : X0 ≤ 2 * Real.pi * ((n : ℝ) / (a : ℝ)) * h := by
      rw [show 2 * Real.pi * ((n : ℝ) / (a : ℝ)) * h
        = (2 * Real.pi * (n : ℝ) * h) / (a : ℝ) by ring]
      exact (le_div_iff₀ ha0).2 (by nlinarith [hnum])
    exact sigma_pow_small (c := 2 * Real.pi * ((n : ℝ) / (a : ℝ)))
      r hh hX0 hch hN hXr
  letI : MeasureTheory.IsProbabilityMeasure (unifH h) :=
    (compactMeanZero_unifH hh).prob
  unfold hiFSmooth
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  have hterm : ∀ a ∈ Icc 1 Y,
      |c a * (cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r *
        Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))))|
        ≤ C * N ^ (-B) := by
    intro a ha
    have hcos : |Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))| ≤ 1 :=
      Real.abs_cos_le_one _
    rw [abs_mul, abs_mul]
    calc
      |c a| *
          (|cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r| *
            |Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))|)
        ≤ C * (N ^ (-B) * 1) :=
          mul_le_mul (hc a ha)
            (mul_le_mul (hσ a ha) hcos (abs_nonneg _) hNB)
            (by positivity) hC
      _ = C * N ^ (-B) := by rw [mul_one]
  calc
    ∑ a ∈ Icc 1 Y,
        |c a * (cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r *
          Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))))|
      ≤ ∑ a ∈ Icc 1 Y, C * N ^ (-B) :=
        Finset.sum_le_sum (fun a ha => hterm a ha)
    _ = (Y : ℝ) * C * N ^ (-B) := by simp; ring

theorem smooth_overhang_le
    (H : ℝ) (hH : 0 < H) (J : ℕ) (Hmax Mc : ℕ)
    (hHmax : 1 ≤ Hmax) (hMc : Hmax ≤ Mc)
    (h : ℝ) (hh : 0 < h) (r : ℕ) (N : ℝ) (Y : ℕ)
    (c : ℕ → ℝ) (C : ℝ) (hC : 0 ≤ C)
    (hc : ∀ a ∈ Icc 1 Y, |c a| ≤ C) :
    |∑ j ∈ Finset.range J, ∑ n ∈ Ioc Hmax Mc,
        partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n|
      ≤ (J : ℝ) * ((Y : ℝ) * C / (Hmax : ℝ)) := by
  have hYC : 0 ≤ (Y : ℝ) * C := mul_nonneg (Nat.cast_nonneg _) hC
  have hterm : ∀ j ∈ Finset.range J,
      |∑ n ∈ Ioc Hmax Mc,
        partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n|
        ≤ (Y : ℝ) * C / (Hmax : ℝ) := by
    intro j _
    have hT : 0 < H * 2 ^ j := mul_pos hH (by positivity)
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      ∑ n ∈ Ioc Hmax Mc,
          |partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n|
        ≤ ∑ n ∈ Ioc Hmax Mc,
            (Y : ℝ) * C * (1 / ((n : ℝ) ^ 2)) := by
          apply Finset.sum_le_sum
          intro n hn
          have hn0 : 0 ≤ (n : ℝ) := Nat.cast_nonneg n
          rw [abs_mul, abs_of_nonneg (partWeight_nonneg' _ _ hT hn0)]
          calc
            partWeight (H * 2 ^ j) (n : ℝ) * |hiFSmooth c h r N Y n|
              ≤ (1 / ((n : ℝ) ^ 2)) * ((Y : ℝ) * C) :=
                mul_le_mul (partWeight_le_inv_sq _ _ hT hn0)
                  (hiFSmooth_abs_le c C Y hc hC h hh r N n)
                  (abs_nonneg _) (by positivity)
            _ = (Y : ℝ) * C * (1 / ((n : ℝ) ^ 2)) := by ring
      _ = (Y : ℝ) * C *
          ∑ n ∈ Ioc Hmax Mc, 1 / ((n : ℝ) ^ 2) := by
            rw [Finset.mul_sum]
      _ ≤ (Y : ℝ) * C * (1 / (Hmax : ℝ)) :=
          mul_le_mul_of_nonneg_left
            (inv_sq_tail Hmax Mc hHmax hMc) hYC
      _ = (Y : ℝ) * C / (Hmax : ℝ) := by ring
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc
    ∑ j ∈ Finset.range J,
        |∑ n ∈ Ioc Hmax Mc,
          partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n|
      ≤ ∑ j ∈ Finset.range J, (Y : ℝ) * C / (Hmax : ℝ) :=
        Finset.sum_le_sum hterm
    _ = (J : ℝ) * ((Y : ℝ) * C / (Hmax : ℝ)) := by simp

/-- The smoothed overhang has an extra factor N^(-B) when
X0*Y ≤ 2*pi*Hmax*h.  This decay lets the frequency cutoff sit at the
natural Y/h scale rather than at the much larger absolute-tail scale. -/
theorem smooth_overhang_small_le
    (H : ℝ) (hH : 0 < H) (J : ℕ) (Hmax Mc : ℕ)
    (hHmax : 1 ≤ Hmax) (hMc : Hmax ≤ Mc)
    (h : ℝ) (hh : 0 < h) (r : ℕ) (N : ℝ) (Y : ℕ)
    (B X0 : ℝ) (hN : 0 < N) (hX0 : 0 < X0)
    (hXr : N ^ B ≤ X0 ^ r)
    (hscale : X0 * (Y : ℝ) ≤ 2 * Real.pi * (Hmax : ℝ) * h)
    (c : ℕ → ℝ) (C : ℝ) (hC : 0 ≤ C)
    (hc : ∀ a ∈ Icc 1 Y, |c a| ≤ C) :
    |∑ j ∈ Finset.range J, ∑ n ∈ Ioc Hmax Mc,
        partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n|
      ≤ (J : ℝ) * ((Y : ℝ) * C * N ^ (-B) / (Hmax : ℝ)) := by
  have hYC : 0 ≤ (Y : ℝ) * C := mul_nonneg (Nat.cast_nonneg _) hC
  have hNB : 0 ≤ N ^ (-B) := Real.rpow_nonneg hN.le _
  have hfactor : 0 ≤ (Y : ℝ) * C * N ^ (-B) := mul_nonneg hYC hNB
  have hterm : ∀ j ∈ Finset.range J,
      |∑ n ∈ Ioc Hmax Mc,
        partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n|
        ≤ (Y : ℝ) * C * N ^ (-B) / (Hmax : ℝ) := by
    intro j _
    have hT : 0 < H * 2 ^ j := mul_pos hH (by positivity)
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      ∑ n ∈ Ioc Hmax Mc,
          |partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n|
        ≤ ∑ n ∈ Ioc Hmax Mc,
            ((Y : ℝ) * C * N ^ (-B)) * (1 / ((n : ℝ) ^ 2)) := by
          apply Finset.sum_le_sum
          intro n hn
          have hn0 : 0 ≤ (n : ℝ) := Nat.cast_nonneg n
          have hnH : (Hmax : ℝ) ≤ (n : ℝ) := by
            exact_mod_cast (Finset.mem_Ioc.1 hn).1.le
          have hfreq : X0 * (Y : ℝ) ≤ 2 * Real.pi * (n : ℝ) * h := by
            calc
              X0 * (Y : ℝ) ≤ 2 * Real.pi * (Hmax : ℝ) * h := hscale
              _ ≤ 2 * Real.pi * (n : ℝ) * h :=
                mul_le_mul_of_nonneg_right
                  (mul_le_mul_of_nonneg_left hnH (by positivity)) hh.le
          have hcoef := hiFSmooth_abs_le_decay c C Y hc hC h hh r N n B X0
            hN hX0 hXr hfreq
          rw [abs_mul, abs_of_nonneg (partWeight_nonneg' _ _ hT hn0)]
          calc
            partWeight (H * 2 ^ j) (n : ℝ) * |hiFSmooth c h r N Y n|
              ≤ (1 / ((n : ℝ) ^ 2)) * ((Y : ℝ) * C * N ^ (-B)) :=
                mul_le_mul (partWeight_le_inv_sq _ _ hT hn0) hcoef
                  (abs_nonneg _) (by positivity)
            _ = ((Y : ℝ) * C * N ^ (-B)) * (1 / ((n : ℝ) ^ 2)) := by ring
      _ = ((Y : ℝ) * C * N ^ (-B)) *
          ∑ n ∈ Ioc Hmax Mc, 1 / ((n : ℝ) ^ 2) := by
            rw [Finset.mul_sum]
      _ ≤ ((Y : ℝ) * C * N ^ (-B)) * (1 / (Hmax : ℝ)) :=
          mul_le_mul_of_nonneg_left
            (inv_sq_tail Hmax Mc hHmax hMc) hfactor
      _ = (Y : ℝ) * C * N ^ (-B) / (Hmax : ℝ) := by ring
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc
    ∑ j ∈ Finset.range J,
        |∑ n ∈ Ioc Hmax Mc,
          partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n|
      ≤ ∑ j ∈ Finset.range J,
          (Y : ℝ) * C * N ^ (-B) / (Hmax : ℝ) :=
        Finset.sum_le_sum hterm
    _ = (J : ℝ) * ((Y : ℝ) * C * N ^ (-B) / (Hmax : ℝ)) := by simp

/-- The finite truncated oscillatory sum with the dyadic smoothed bands
replaced by their per-column fast evaluators. -/
noncomputable def oscTruncSmoothFast
    (h : ℝ) (r : ℕ) (N : ℝ) (Y Hmax J : ℕ)
    (H A B X0 : ℝ) (d : ℕ) : ℝ :=
  -(1 / (2 * Real.pi ^ 2)) *
    ((∑ n ∈ Icc 1 Hmax,
        middleWeight H n * hiFSmooth (cfun Y) h r N Y n) +
      ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        cfun Y a * evalBandLocal h r d B A X0 (H * 2 ^ j) N a)

/-- **Fast evaluation of the actual truncated smoothed oscillatory sum.**
The error is the sum of (i) the Taylor-plus-fast-column error over all retained
bands and columns and (ii) the overhang and raw tail beyond Hmax.  Under
X0*Y ≤ 2*pi*Hmax*h, both tails gain the factor N^(-B). -/
theorem oscTrunc_smooth_fast_error
    {h : ℝ} (hh : 0 < h) (r d : ℕ) (hr : 1 ≤ r)
    (S A B H Tmax N X0 : ℝ) (J m Hmax Mc Y : ℕ)
    (hH1 : 1 ≤ H) (hHT : H * 2 ^ J ≤ Tmax)
    (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ H)
    (hmHm : m ≤ Hmax) (hHmaxMc : Hmax ≤ Mc)
    (hJ : (Hmax : ℝ) ≤ H * 2 ^ J)
    (hM : 4 * Tmax ≤ (Mc : ℝ))
    (hN1 : 1 ≤ N) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ H)
    (hS0 : 0 ≤ S) (hSd : (d : ℝ) ≤ S)
    (hX0 : 0 < X0) (hXr : N ^ B ≤ X0 ^ r)
    (hscale : X0 * (Y : ℝ) ≤ 2 * Real.pi * (Hmax : ℝ) * h)
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ)) :
    |oscTrunc h r N Y Mc - oscTruncSmoothFast h r N Y Hmax J H A B X0 d|
      ≤ 1 / (2 * Real.pi ^ 2) *
        ((J : ℝ) * (Y : ℝ) *
            ((Y : ℝ) * (2 * N ^ (-B) + fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) +
          ((J : ℝ) + 1) *
            ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ))) := by
  have hH0 : 0 < H := by linarith
  have hN0 : 0 < N := by linarith
  have hHmax1 : 1 ≤ Hmax := hm1.trans hmHm
  let F : ℝ := ∑ n ∈ Icc 1 Hmax,
    (1 / (n : ℝ) ^ 2) * hiFSmooth (cfun Y) h r N Y n
  let mid : ℝ := ∑ n ∈ Icc 1 Hmax,
    middleWeight H n * hiFSmooth (cfun Y) h r N Y n
  let bands : ℝ := ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
    cfun Y a * smBand h r (H * 2 ^ j) N m Mc a
  let evals : ℝ := ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
    cfun Y a * evalBandLocal h r d B A X0 (H * 2 ^ j) N a
  let overhang : ℝ := ∑ j ∈ Finset.range J, ∑ n ∈ Ioc Hmax Mc,
    partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth (cfun Y) h r N Y n
  let rawTail : ℝ := ∑ n ∈ Ioc Hmax Mc,
    (1 / (n : ℝ) ^ 2) * hiFSmooth (cfun Y) h r N Y n
  have hdecomp : F = mid + bands - overhang := by
    dsimp [F, mid, bands, overhang]
    exact weighted_band_smooth_decomp H (by linarith) J m Hmax Mc
      hmH hmHm hHmaxMc hJ h r N Y (cfun Y)
  have hdisj : Disjoint (Icc 1 Hmax) (Ioc Hmax Mc) := by
    apply Finset.disjoint_left.mpr
    intro n hn1 hn2
    exact (not_lt_of_ge (Finset.mem_Icc.1 hn1).2) (Finset.mem_Ioc.1 hn2).1
  have hunion : Icc 1 Hmax ∪ Ioc Hmax Mc = Icc 1 Mc := by
    ext n
    simp only [Finset.mem_union, Finset.mem_Icc, Finset.mem_Ioc]
    omega
  have hsplit :
      (∑ n ∈ Icc 1 Mc, (1 / (n : ℝ) ^ 2) * hiFSmooth (cfun Y) h r N Y n)
        = F + rawTail := by
    dsimp [F, rawTail]
    rw [← hunion, Finset.sum_union hdisj]
  have htailFactor : 0 ≤ (Y : ℝ) * (Y : ℝ) * N ^ (-B) := by positivity
  have hrawTail :
      |rawTail| ≤ (Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ) := by
    dsimp [rawTail]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      ∑ n ∈ Ioc Hmax Mc,
          |(1 / (n : ℝ) ^ 2) * hiFSmooth (cfun Y) h r N Y n|
        ≤ ∑ n ∈ Ioc Hmax Mc,
            ((Y : ℝ) * (Y : ℝ) * N ^ (-B)) *
              (1 / ((n : ℝ) ^ 2)) := by
          apply Finset.sum_le_sum
          intro n hn
          have hn0 : 0 ≤ (n : ℝ) := Nat.cast_nonneg n
          have hnH : (Hmax : ℝ) ≤ (n : ℝ) := by
            exact_mod_cast (Finset.mem_Ioc.1 hn).1.le
          have hfreq : X0 * (Y : ℝ) ≤ 2 * Real.pi * (n : ℝ) * h := by
            calc
              X0 * (Y : ℝ) ≤ 2 * Real.pi * (Hmax : ℝ) * h := hscale
              _ ≤ 2 * Real.pi * (n : ℝ) * h :=
                mul_le_mul_of_nonneg_right
                  (mul_le_mul_of_nonneg_left hnH (by positivity)) hh.le
          have hcoef :=
            hiFSmooth_abs_le_decay (cfun Y) (Y : ℝ) Y
              (fun a _ => cfun_abs_le Y a) (Nat.cast_nonneg Y)
              h hh r N n B X0 hN0 hX0 hXr hfreq
          rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ (1 / (n : ℝ) ^ 2))]
          calc
            (1 / (n : ℝ) ^ 2) * |hiFSmooth (cfun Y) h r N Y n|
              ≤ (1 / (n : ℝ) ^ 2) *
                  ((Y : ℝ) * (Y : ℝ) * N ^ (-B)) :=
                mul_le_mul_of_nonneg_left hcoef (by positivity)
            _ = ((Y : ℝ) * (Y : ℝ) * N ^ (-B)) *
                (1 / (n : ℝ) ^ 2) := by ring
      _ = ((Y : ℝ) * (Y : ℝ) * N ^ (-B)) *
          ∑ n ∈ Ioc Hmax Mc, 1 / ((n : ℝ) ^ 2) := by
            rw [Finset.mul_sum]
      _ ≤ ((Y : ℝ) * (Y : ℝ) * N ^ (-B)) *
          (1 / (Hmax : ℝ)) :=
        mul_le_mul_of_nonneg_left
          (inv_sq_tail Hmax Mc hHmax1 hHmaxMc) htailFactor
      _ = (Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ) := by ring
  have hglobal :=
    weighted_band_smooth_eval_error hh r d hr S A B H Tmax N X0 J m Mc Y
      hH1 hHT hm1 hmH hM hN1 hA hB hTl hS0 hSd hX0 hXr hdX
      (cfun Y) (Y : ℝ) (Nat.cast_nonneg Y)
      (fun a _ => cfun_abs_le Y a)
  have hsub : bands - evals =
      ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        cfun Y a * (smBand h r (H * 2 ^ j) N m Mc a -
          evalBandLocal h r d B A X0 (H * 2 ^ j) N a) := by
    dsimp [bands, evals]
    simp only [mul_sub, Finset.sum_sub_distrib]
  have hbandErr :
      |bands - evals| ≤
        (J : ℝ) * (Y : ℝ) *
          ((Y : ℝ) * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) := by
    rw [hsub]
    exact hglobal
  have hover :=
    smooth_overhang_small_le H hH0 J Hmax Mc hHmax1 hHmaxMc
      h hh r N Y B X0 hN0 hX0 hXr hscale
      (cfun Y) (Y : ℝ) (Nat.cast_nonneg Y)
      (fun a ha => cfun_abs_le Y a)
  have hcombined : |F - (mid + evals)| ≤
      (J : ℝ) * (Y : ℝ) *
          ((Y : ℝ) * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) +
        (J : ℝ) *
          ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ)) := by
    have heq : F - (mid + evals) = (bands - evals) - overhang := by
      rw [hdecomp]
      dsimp [bands, evals, overhang, mid, F]
      ring
    rw [heq]
    calc
      |(bands - evals) + (-overhang)| ≤ |bands - evals| + |-overhang| :=
        abs_add_le _ _
      _ = |bands - evals| + |overhang| := by rw [abs_neg]
      _ ≤
        (J : ℝ) * (Y : ℝ) *
            ((Y : ℝ) * (2 * N ^ (-B) +
              fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) +
          (J : ℝ) *
            ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ)) :=
        add_le_add hbandErr hover
  have hcombinedTail :
      |(F + rawTail) - (mid + evals)| ≤
        (J : ℝ) * (Y : ℝ) *
            ((Y : ℝ) * (2 * N ^ (-B) +
              fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) +
          ((J : ℝ) + 1) *
            ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ)) := by
    have heq : (F + rawTail) - (mid + evals) =
        (F - (mid + evals)) + rawTail := by ring
    rw [heq]
    calc
      |(F - (mid + evals)) + rawTail|
        ≤ |F - (mid + evals)| + |rawTail| := abs_add_le _ _
      _ ≤
          ((J : ℝ) * (Y : ℝ) *
              ((Y : ℝ) * (2 * N ^ (-B) +
                fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) +
            (J : ℝ) *
              ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ))) +
            ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ)) :=
          add_le_add hcombined hrawTail
      _ = (J : ℝ) * (Y : ℝ) *
            ((Y : ℝ) * (2 * N ^ (-B) +
              fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) +
          ((J : ℝ) + 1) *
            ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ)) := by ring
  have hosc :
      oscTrunc h r N Y Mc - oscTruncSmoothFast h r N Y Hmax J H A B X0 d =
        -(1 / (2 * Real.pi ^ 2)) * ((F + rawTail) - (mid + evals)) := by
    dsimp [oscTruncSmoothFast, mid, evals]
    rw [oscTrunc_smooth_regroup, hsplit]
    ring
  have hk : 0 ≤ 1 / (2 * Real.pi ^ 2) := by positivity
  rw [hosc, abs_mul, abs_neg, abs_of_nonneg hk]
  exact mul_le_mul_of_nonneg_left hcombinedTail hk

/-- **Fast approximation of the smoothed partial mean S.**
This composes the original box-spline Fourier truncation bound with the
smoothed-band evaluator.  The main term is the explicit elementary term plus
the middle-frequency contribution and the per-column fast band evaluations. -/
theorem smoothS_box_fast_approx
    {h : ℝ} (hh : 0 < h) (r d : ℕ) (hr : 1 ≤ r)
    (N : ℝ) (hN : (r : ℝ) * h ≤ N)
    (Y X : ℕ) (hX : N + (r : ℝ) * h ≤ (X : ℝ))
    (S A B H Tmax X0 : ℝ) (J m Hmax Mc : ℕ)
    (hH1 : 1 ≤ H) (hHT : H * 2 ^ J ≤ Tmax)
    (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ H)
    (hmHm : m ≤ Hmax) (hHmaxMc : Hmax ≤ Mc)
    (hJ : (Hmax : ℝ) ≤ H * 2 ^ J)
    (hM : 4 * Tmax ≤ (Mc : ℝ))
    (hN1 : 1 ≤ N) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ H)
    (hS0 : 0 ≤ S) (hSd : (d : ℝ) ≤ S)
    (hX0 : 0 < X0) (hXr : N ^ B ≤ X0 ^ r)
    (hscale : X0 * (Y : ℝ) ≤ 2 * Real.pi * (Hmax : ℝ) * h)
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ)) :
    |smoothS (boxSpline h r) N Y X -
        (elemBox h r N Y + oscTruncSmoothFast h r N Y Hmax J H A B X0 d)|
      ≤
        1 / (2 * Real.pi ^ 2) *
          ∑ a ∈ Ioc 0 Y,
            (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
              (1 / (Mc : ℝ))) +
        1 / (2 * Real.pi ^ 2) *
          ((J : ℝ) * (Y : ℝ) *
              ((Y : ℝ) * (2 * N ^ (-B) + fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) +
            ((J : ℝ) + 1) *
              ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ))) := by
  have hHmax1 : 1 ≤ Hmax := hm1.trans hmHm
  have hMc1 : (1 : ℝ) ≤ (Mc : ℝ) := by
    have hn : (1 : ℕ) ≤ Mc := hHmax1.trans hHmaxMc
    exact_mod_cast hn
  have htrunc :=
    smoothS_box_approx hh r N hN Y X hX (M := Mc) hMc1
  have hfast :=
    oscTrunc_smooth_fast_error hh r d hr S A B H Tmax N X0
      J m Hmax Mc Y hH1 hHT hm1 hmH hmHm hHmaxMc hJ hM
      hN1 hA hB hTl hS0 hSd hX0 hXr hscale hdX
  have heq :
      smoothS (boxSpline h r) N Y X -
          (elemBox h r N Y + oscTruncSmoothFast h r N Y Hmax J H A B X0 d)
        =
        (smoothS (boxSpline h r) N Y X -
            (elemBox h r N Y + oscTrunc h r N Y Mc)) +
          (oscTrunc h r N Y Mc -
            oscTruncSmoothFast h r N Y Hmax J H A B X0 d) := by
    ring
  rw [heq]
  exact (abs_add_le _ _).trans (add_le_add htrunc hfast)


/-- Absorb the exponential factor into a real power.  This scalar lemma is kept
independent of the large oscillatory-sum expressions below. -/
lemma fastGrowth_exp_to_power
    (N A κ z : ℝ) (hN : 0 < N)
    (hz : z ≤ κ * Real.log N) :
    N ^ (-A) * Real.exp z ≤ N ^ (κ - A) := by
  have hExp : Real.exp z ≤ N ^ κ := by
    calc
      Real.exp z ≤ Real.exp (κ * Real.log N) :=
        Real.exp_le_exp.mpr hz
      _ = N ^ κ := by
        rw [Real.rpow_def_of_pos hN]
        congr 1
        ring
  calc
    N ^ (-A) * Real.exp z ≤ N ^ (-A) * N ^ κ :=
      mul_le_mul_of_nonneg_left hExp (Real.rpow_nonneg hN.le _)
    _ = N ^ (-A + κ) := by rw [← Real.rpow_add hN]
    _ = N ^ (κ - A) := by congr 1; ring

/-- Explicit Fourier truncation and fast-evaluation error budget for the
power-sized smoothed approximation. -/
@[irreducible] noncomputable def smoothSBoxFastPowerBudget
    (h N A B κ : ℝ) (r : ℕ) (J Hmax Mc Y : ℕ) : ℝ :=
  1 / (2 * Real.pi ^ 2) *
    ∑ a ∈ Ioc 0 Y,
      (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
        (1 / (Mc : ℝ))) +
  1 / (2 * Real.pi ^ 2) *
    ((J : ℝ) * (Y : ℝ) *
        ((Y : ℝ) * (2 * N ^ (-B) +
          fastGrowthConstant * N ^ (κ - A))) +
      ((J : ℝ) + 1) *
        ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ)))

/-- Unfold the named power budget into its Fourier-tail and band-error terms. -/
theorem smoothSBoxFastPowerBudget_eq
    (h N A B κ : ℝ) (r : ℕ) (J Hmax Mc Y : ℕ) :
    smoothSBoxFastPowerBudget h N A B κ r J Hmax Mc Y =
      1 / (2 * Real.pi ^ 2) *
        ∑ a ∈ Ioc 0 Y,
          (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
            (1 / (Mc : ℝ))) +
      1 / (2 * Real.pi ^ 2) *
        ((J : ℝ) * (Y : ℝ) *
            ((Y : ℝ) * (2 * N ^ (-B) +
              fastGrowthConstant * N ^ (κ - A))) +
          ((J : ℝ) + 1) *
            ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ))) := by
  unfold smoothSBoxFastPowerBudget
  rfl


/-- Power-sized approximation of the smoothed partial mean.  Its named
right-hand-side budget is exactly the explicit Fourier-tail plus band-error
expression in the budget specification theorem. -/
theorem smoothS_box_fast_approx_power
    {h : ℝ} (hh : 0 < h) (r d : ℕ) (hr : 1 ≤ r)
    (N : ℝ) (hN : (r : ℝ) * h ≤ N)
    (Y X : ℕ) (hX : N + (r : ℝ) * h ≤ (X : ℝ))
    (S A B H Tmax X0 κ : ℝ) (J m Hmax Mc : ℕ)
    (hH1 : 1 ≤ H) (hHT : H * 2 ^ J ≤ Tmax)
    (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ H)
    (hmHm : m ≤ Hmax) (hHmaxMc : Hmax ≤ Mc)
    (hJ : (Hmax : ℝ) ≤ H * 2 ^ J)
    (hM : 4 * Tmax ≤ (Mc : ℝ))
    (hN1 : 1 ≤ N) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ H)
    (hS0 : 0 ≤ S) (hSd : (d : ℝ) ≤ S)
    (hX0 : 0 < X0) (hXr : N ^ B ≤ X0 ^ r)
    (hscale : X0 * (Y : ℝ) ≤ 2 * Real.pi * (Hmax : ℝ) * h)
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ))
    (hpowScale : 8 * (r : ℝ) * X0 ≤ κ * Real.log N) :
    |smoothS (boxSpline h r) N Y X -
        (elemBox h r N Y + oscTruncSmoothFast h r N Y Hmax J H A B X0 d)|
      ≤ smoothSBoxFastPowerBudget h N A B κ r J Hmax Mc Y := by
  have hOld :=
    smoothS_box_fast_approx hh r d hr N hN Y X hX S A B H Tmax X0
      J m Hmax Mc hH1 hHT hm1 hmH hmHm hHmaxMc hJ hM
      hN1 hA hB hTl hS0 hSd hX0 hXr hscale hdX
  have hN0 : 0 < N := lt_of_lt_of_le zero_lt_one hN1
  have hscalar :=
    fastGrowth_exp_to_power N A κ (8 * (r : ℝ) * X0) hN0 hpowScale
  have hfast :
      fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)
        ≤ fastGrowthConstant * N ^ (κ - A) := by
    calc
      fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)
          = fastGrowthConstant *
              (N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)) := by ring
      _ ≤ fastGrowthConstant * N ^ (κ - A) :=
        mul_le_mul_of_nonneg_left hscalar fastGrowthConstant_nonneg
  have hbase :
      2 * N ^ (-B) +
          fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)
        ≤ 2 * N ^ (-B) +
          fastGrowthConstant * N ^ (κ - A) :=
    add_le_add_right hfast (2 * N ^ (-B))
  have hY :
      (Y : ℝ) *
          (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))
        ≤ (Y : ℝ) *
          (2 * N ^ (-B) + fastGrowthConstant * N ^ (κ - A)) :=
    mul_le_mul_of_nonneg_left hbase (Nat.cast_nonneg Y)
  have hJY : 0 ≤ (J : ℝ) * (Y : ℝ) :=
    mul_nonneg (Nat.cast_nonneg J) (Nat.cast_nonneg Y)
  have hmain :
      (J : ℝ) * (Y : ℝ) *
          ((Y : ℝ) * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)))
        ≤
      (J : ℝ) * (Y : ℝ) *
          ((Y : ℝ) * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (κ - A))) :=
    mul_le_mul_of_nonneg_left hY hJY
  have hbudget :
      (J : ℝ) * (Y : ℝ) *
          ((Y : ℝ) * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) +
        ((J : ℝ) + 1) *
          ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ))
      ≤
      (J : ℝ) * (Y : ℝ) *
          ((Y : ℝ) * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (κ - A))) +
        ((J : ℝ) + 1) *
          ((Y : ℝ) * (Y : ℝ) * N ^ (-B) / (Hmax : ℝ)) :=
    add_le_add hmain le_rfl
  have hk : 0 ≤ 1 / (2 * Real.pi ^ 2) :=
    div_nonneg zero_le_one (mul_nonneg (by norm_num) (sq_nonneg _))
  have hscaled := mul_le_mul_of_nonneg_left hbudget hk
  have hfinal :=
    hOld.trans (add_le_add_right hscaled
      (1 / (2 * Real.pi ^ 2) *
        ∑ a ∈ Ioc 0 Y,
          (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
            (1 / (Mc : ℝ)))))
  rw [smoothSBoxFastPowerBudget_eq]
  exact hfinal 




/-- The finite Fourier truncation tail inherits the same box-spline decay
as the high-frequency tail.  The scale condition puts every column ratio
below 1 / X0, and N^B ≤ X0^r converts its r-th power to N^(-B). -/
theorem smoothSBoxFourierTail_le
    (h : ℝ) (hh : 0 < h) (r : ℕ)
    (N B X0 : ℝ) (Y Hmax Mc : ℕ)
    (hN : 0 < N) (hX0 : 0 < X0)
    (hXr : N ^ B ≤ X0 ^ r)
    (hHmax : 1 ≤ Hmax) (hHmaxMc : Hmax ≤ Mc)
    (hscale : X0 * (Y : ℝ) ≤ 2 * Real.pi * (Hmax : ℝ) * h) :
    ∑ a ∈ Ioc 0 Y,
      (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
        (1 / (Mc : ℝ)))
      ≤ (Y : ℝ) ^ 2 * N ^ (-B) / (Mc : ℝ) := by
  have hMcNat : 1 ≤ Mc := hHmax.trans hHmaxMc
  have hMcCast : (1 : ℝ) ≤ (Mc : ℝ) := by exact_mod_cast hMcNat
  have hMcPos : 0 < (Mc : ℝ) := lt_of_lt_of_le zero_lt_one hMcCast
  have hHmaxMcCast : (Hmax : ℝ) ≤ (Mc : ℝ) := by exact_mod_cast hHmaxMc
  have hscaleMc : X0 * (Y : ℝ) ≤ 2 * Real.pi * h * (Mc : ℝ) := by
    calc
      X0 * (Y : ℝ) ≤ 2 * Real.pi * (Hmax : ℝ) * h := hscale
      _ ≤ 2 * Real.pi * (Mc : ℝ) * h :=
        mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hHmaxMcCast (by positivity)) hh.le
      _ = 2 * Real.pi * h * (Mc : ℝ) := by ring
  have hden : 0 < 2 * Real.pi * h * (Mc : ℝ) := by positivity
  have hNpow : 0 < N ^ B := Real.rpow_pos_of_pos hN B
  have hInvPow : (1 / X0) ^ r ≤ N ^ (-B) := by
    calc
      (1 / X0) ^ r = 1 / X0 ^ r := by simp
      _ ≤ 1 / (N ^ B) := one_div_le_one_div_of_le hNpow hXr
      _ = N ^ (-B) := by rw [one_div, ← Real.rpow_neg hN.le B]
  have hInvMc : 0 ≤ 1 / (Mc : ℝ) :=
    div_nonneg zero_le_one hMcPos.le
  have hNneg : 0 ≤ N ^ (-B) := Real.rpow_nonneg hN.le _
  have hterm : ∀ a ∈ Ioc 0 Y,
      (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
        (1 / (Mc : ℝ)))
        ≤ (Y : ℝ) * N ^ (-B) / (Mc : ℝ) := by
    intro a ha
    have haY : (a : ℝ) ≤ (Y : ℝ) := by
      exact_mod_cast (Finset.mem_Ioc.1 ha).2
    have hmul : (a : ℝ) * X0 ≤ 2 * Real.pi * h * (Mc : ℝ) := by
      calc
        (a : ℝ) * X0 ≤ (Y : ℝ) * X0 :=
          mul_le_mul_of_nonneg_right haY hX0.le
        _ = X0 * (Y : ℝ) := by ring
        _ ≤ 2 * Real.pi * h * (Mc : ℝ) := hscaleMc
    have hratio : (a : ℝ) / (2 * Real.pi * h * (Mc : ℝ)) ≤ 1 / X0 := by
      apply (div_le_iff₀ hden).2
      calc
        (a : ℝ) ≤ (2 * Real.pi * h * (Mc : ℝ)) / X0 :=
          (le_div_iff₀ hX0).2 hmul
        _ = 1 / X0 * (2 * Real.pi * h * (Mc : ℝ)) := by ring
    have hratioPow :
        ((a : ℝ) / (2 * Real.pi * h * (Mc : ℝ))) ^ r
          ≤ N ^ (-B) :=
      (pow_le_pow_left₀ (by positivity) hratio r).trans hInvPow
    have hfactor :=
      mul_le_mul_of_nonneg_right hratioPow hInvMc
    have ha0 : 0 ≤ (a : ℝ) := Nat.cast_nonneg a
    have hright0 : 0 ≤ N ^ (-B) * (1 / (Mc : ℝ)) :=
      mul_nonneg hNneg hInvMc
    calc
      (a : ℝ) *
          (((a : ℝ) / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
            (1 / (Mc : ℝ)))
        ≤ (a : ℝ) * (N ^ (-B) * (1 / (Mc : ℝ))) :=
          mul_le_mul_of_nonneg_left hfactor ha0
      _ ≤ (Y : ℝ) * (N ^ (-B) * (1 / (Mc : ℝ))) :=
        mul_le_mul_of_nonneg_right haY hright0
      _ = (Y : ℝ) * N ^ (-B) / (Mc : ℝ) := by ring
  calc
    ∑ a ∈ Ioc 0 Y,
        (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
          (1 / (Mc : ℝ)))
      ≤ ∑ a ∈ Ioc 0 Y, (Y : ℝ) * N ^ (-B) / (Mc : ℝ) :=
        Finset.sum_le_sum (fun a ha => hterm a ha)
    _ = (Y : ℝ) * ((Y : ℝ) * N ^ (-B) / (Mc : ℝ)) := by simp
    _ = (Y : ℝ) ^ 2 * N ^ (-B) / (Mc : ℝ) := by ring

/-- Once the geometric cutoff conditions hold, the explicit Fourier tail and
the smoothed-band overhang are both absorbed into the same power budget. -/
theorem smoothSBoxFastPowerBudget_compact_le
    (h : ℝ) (hh : 0 < h) (N A B κ X0 : ℝ) (r : ℕ)
    (J Hmax Mc Y : ℕ)
    (hN : 0 < N) (hX0 : 0 < X0)
    (hXr : N ^ B ≤ X0 ^ r)
    (hHmax : 1 ≤ Hmax) (hHmaxMc : Hmax ≤ Mc)
    (hscale : X0 * (Y : ℝ) ≤ 2 * Real.pi * (Hmax : ℝ) * h) :
    smoothSBoxFastPowerBudget h N A B κ r J Hmax Mc Y
      ≤ 1 / (2 * Real.pi ^ 2) *
        ((Y : ℝ) ^ 2 *
          ((3 * (J : ℝ) + 2) * N ^ (-B) +
            (J : ℝ) * fastGrowthConstant * N ^ (κ - A))) := by
  let q : ℝ := (Y : ℝ) ^ 2 * N ^ (-B)
  let G : ℝ := fastGrowthConstant * N ^ (κ - A)
  have hq0 : 0 ≤ q := by dsimp [q]; positivity
  have hHmaxCast : (1 : ℝ) ≤ (Hmax : ℝ) := by exact_mod_cast hHmax
  have hMcNat : 1 ≤ Mc := hHmax.trans hHmaxMc
  have hMcCast : (1 : ℝ) ≤ (Mc : ℝ) := by exact_mod_cast hMcNat
  have hHmax0 : 0 < (Hmax : ℝ) := lt_of_lt_of_le zero_lt_one hHmaxCast
  have hMc0 : 0 < (Mc : ℝ) := lt_of_lt_of_le zero_lt_one hMcCast
  have hdivH : q / (Hmax : ℝ) ≤ q := by
    apply (div_le_iff₀ hHmax0).2
    calc
      q = q * 1 := by ring
      _ ≤ q * (Hmax : ℝ) :=
        mul_le_mul_of_nonneg_left hHmaxCast hq0
  have hdivMc : q / (Mc : ℝ) ≤ q := by
    apply (div_le_iff₀ hMc0).2
    calc
      q = q * 1 := by ring
      _ ≤ q * (Mc : ℝ) :=
        mul_le_mul_of_nonneg_left hMcCast hq0
  have hTail :=
    smoothSBoxFourierTail_le h hh r N B X0 Y Hmax Mc
      hN hX0 hXr hHmax hHmaxMc hscale
  have hTailReduce :
      (∑ a ∈ Ioc 0 Y,
        (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
          (1 / (Mc : ℝ)))) ≤ q / (Mc : ℝ) := by
    simpa [q] using hTail
  have hTailSmall :
      (∑ a ∈ Ioc 0 Y,
        (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
          (1 / (Mc : ℝ)))) ≤ q :=
    hTailReduce.trans hdivMc
  have hband :
      (J : ℝ) * (Y : ℝ) *
          ((Y : ℝ) * (2 * N ^ (-B) + G)) +
        ((J : ℝ) + 1) * (q / (Hmax : ℝ))
      ≤ (Y : ℝ) ^ 2 *
          ((3 * (J : ℝ) + 1) * N ^ (-B) + (J : ℝ) * G) := by
    calc
      (J : ℝ) * (Y : ℝ) *
            ((Y : ℝ) * (2 * N ^ (-B) + G)) +
          ((J : ℝ) + 1) * (q / (Hmax : ℝ))
        ≤ (J : ℝ) * (Y : ℝ) *
              ((Y : ℝ) * (2 * N ^ (-B) + G)) +
            ((J : ℝ) + 1) * q :=
          add_le_add le_rfl
            (mul_le_mul_of_nonneg_left hdivH (by positivity))
      _ = (Y : ℝ) ^ 2 *
            ((3 * (J : ℝ) + 1) * N ^ (-B) + (J : ℝ) * G) := by
          dsimp [q]
          ring
  have hk : 0 ≤ 1 / (2 * Real.pi ^ 2) :=
    div_nonneg zero_le_one (mul_nonneg (by norm_num) (sq_nonneg _))
  calc
    smoothSBoxFastPowerBudget h N A B κ r J Hmax Mc Y
      = 1 / (2 * Real.pi ^ 2) *
          (∑ a ∈ Ioc 0 Y,
            (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
              (1 / (Mc : ℝ)))) +
        1 / (2 * Real.pi ^ 2) *
          ((J : ℝ) * (Y : ℝ) *
              ((Y : ℝ) * (2 * N ^ (-B) + G)) +
            ((J : ℝ) + 1) * (q / (Hmax : ℝ))) := by
          rw [smoothSBoxFastPowerBudget_eq]
          congr 2 <;> dsimp [G, q]
          <;> ring
    _ ≤ 1 / (2 * Real.pi ^ 2) * q +
          1 / (2 * Real.pi ^ 2) *
            ((Y : ℝ) ^ 2 *
              ((3 * (J : ℝ) + 1) * N ^ (-B) + (J : ℝ) * G)) :=
      add_le_add
        (mul_le_mul_of_nonneg_left hTailSmall hk)
        (mul_le_mul_of_nonneg_left hband hk)
    _ = 1 / (2 * Real.pi ^ 2) *
          ((Y : ℝ) ^ 2 *
            ((3 * (J : ℝ) + 2) * N ^ (-B) +
              (J : ℝ) * fastGrowthConstant * N ^ (κ - A))) := by
        dsimp [q, G]
        ring



/-- Compact power-sized smoothed approximation with the Fourier truncation
tail and high-frequency overhang absorbed into the same Y-squared budget. -/
theorem smoothS_box_fast_approx_compact
    {h : ℝ} (hh : 0 < h) (r d : ℕ) (hr : 1 ≤ r)
    (N : ℝ) (hN : (r : ℝ) * h ≤ N)
    (Y X : ℕ) (hX : N + (r : ℝ) * h ≤ (X : ℝ))
    (S A B H Tmax X0 κ : ℝ) (J m Hmax Mc : ℕ)
    (hH1 : 1 ≤ H) (hHT : H * 2 ^ J ≤ Tmax)
    (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ H)
    (hmHm : m ≤ Hmax) (hHmaxMc : Hmax ≤ Mc)
    (hJ : (Hmax : ℝ) ≤ H * 2 ^ J)
    (hM : 4 * Tmax ≤ (Mc : ℝ))
    (hN1 : 1 ≤ N) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ H)
    (hS0 : 0 ≤ S) (hSd : (d : ℝ) ≤ S)
    (hX0 : 0 < X0) (hXr : N ^ B ≤ X0 ^ r)
    (hscale : X0 * (Y : ℝ) ≤ 2 * Real.pi * (Hmax : ℝ) * h)
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ))
    (hpowScale : 8 * (r : ℝ) * X0 ≤ κ * Real.log N) :
    |smoothS (boxSpline h r) N Y X -
        (elemBox h r N Y + oscTruncSmoothFast h r N Y Hmax J H A B X0 d)|
      ≤ 1 / (2 * Real.pi ^ 2) *
          ((Y : ℝ) ^ 2 *
            ((3 * (J : ℝ) + 2) * N ^ (-B) +
              (J : ℝ) * fastGrowthConstant * N ^ (κ - A))) := by
  have hN0 : 0 < N := lt_of_lt_of_le zero_lt_one hN1
  have hHmax1 : 1 ≤ Hmax := hm1.trans hmHm
  have hPower :=
    smoothS_box_fast_approx_power hh r d hr N hN Y X hX
      S A B H Tmax X0 κ J m Hmax Mc
      hH1 hHT hm1 hmH hmHm hHmaxMc hJ hM
      hN1 hA hB hTl hS0 hSd hX0 hXr hscale hdX hpowScale
  have hBudget :=
    smoothSBoxFastPowerBudget_compact_le h hh N A B κ X0 r J Hmax Mc Y
      hN0 hX0 hXr hHmax1 hHmaxMc hscale
  exact hPower.trans hBudget
end ThreeTen
end DirichletDivisor
