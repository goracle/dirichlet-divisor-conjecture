import DirichletDivisor.BandSmoothDecomp
import DirichletDivisor.BandOverhang

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset
open MeasureTheory

/-! # Fast evaluation of the actual truncated smoothed oscillatory sum

This file adds the missing quantitative estimate to the exact identity in
BandSmoothDecomp: the high-frequency overhang is bounded using the inverse-square
tail, and every retained smoothed band is replaced by the Taylor/fast evaluator.
The resulting theorem applies to the finite Fourier truncation appearing in
the box-spline formula for S.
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

/-- The fixed coefficient multiplying the monomial band constant. -/
noncomputable def fastColumnFactor : ℝ :=
  3 * (1 + (1 + 768 / dilC ^ 4)) * (1 / 2)
    + (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * (1 / 2)

/-- A uniform growth constant after choosing the local cap for each monomial. -/
noncomputable def fastGrowthConstant : ℝ :=
  (16 * (2 : ℝ) ^ 16) * (fastColumnFactor + 1) + 3

theorem fastColumnFactor_nonneg : 0 ≤ fastColumnFactor := by
  have hdc := dilC_pos
  unfold fastColumnFactor
  positivity

theorem fastGrowthConstant_nonneg : 0 ≤ fastGrowthConstant := by
  unfold fastGrowthConstant
  have h := fastColumnFactor_nonneg
  positivity

theorem local_dilKP_growth_le (k : ℕ) :
    dilKP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 1)
      ≤ (16 * (2 : ℝ) ^ 16) * (4 : ℝ) ^ (k : ℝ) := by
  have hk0 : 0 ≤ (k : ℝ) := Nat.cast_nonneg k
  have hcap : max 0 ((k : ℝ) - 1) ≤ (k : ℝ) := by
    apply max_le
    · exact hk0
    · linarith
  have hpowCap :
      (3 / 2 : ℝ) ^ max 0 ((k : ℝ) - 1) ≤ (2 : ℝ) ^ (k : ℝ) :=
    (Real.rpow_le_rpow_of_exponent_le (by norm_num) hcap).trans
      (Real.rpow_le_rpow (by norm_num) (by norm_num) hk0)
  have hpowMon :
      (3 / 2 : ℝ) ^ ((k : ℝ) - 1) ≤ (2 : ℝ) ^ (k : ℝ) :=
    (Real.rpow_le_rpow_of_exponent_le (by norm_num) (by linarith)).trans
      (Real.rpow_le_rpow (by norm_num) (by norm_num) hk0)
  have hprod :
      (3 / 2 : ℝ) ^ max 0 ((k : ℝ) - 1) *
        (3 / 2 : ℝ) ^ ((k : ℝ) - 1)
        ≤ (4 : ℝ) ^ (k : ℝ) := by
    calc
      _ ≤ (2 : ℝ) ^ (k : ℝ) * (2 : ℝ) ^ (k : ℝ) :=
        mul_le_mul hpowCap hpowMon (by positivity) (by positivity)
      _ = (4 : ℝ) ^ (k : ℝ) := by
        rw [← Real.mul_rpow (by norm_num) (by norm_num)]
        norm_num
  unfold dilKP
  calc
    (3 / 2 : ℝ) ^ ((k : ℝ) - 1) *
        ((16 * (3 / 2 : ℝ) ^ max 0 ((k : ℝ) - 1)) * 2 ^ 16)
      = (16 * (2 : ℝ) ^ 16) *
          ((3 / 2 : ℝ) ^ max 0 ((k : ℝ) - 1) *
            (3 / 2 : ℝ) ^ ((k : ℝ) - 1)) := by ring
    _ ≤ (16 * (2 : ℝ) ^ 16) * (4 : ℝ) ^ (k : ℝ) :=
      mul_le_mul_of_nonneg_left hprod (by positivity)

/-- The polynomial weight factor for the k-th Taylor monomial has at most
one extra factor of two beyond 2^k. -/
theorem wCap_local_growth_le (k : ℕ) :
    wCap ((k : ℝ) - 1) ≤ 2 * (2 : ℝ) ^ (k : ℝ) := by
  unfold wCap
  have hk0 : 0 ≤ (k : ℝ) := Nat.cast_nonneg k
  have hExp : |(k : ℝ) - 1| ≤ (k : ℝ) + 1 := by
    apply abs_le.mpr
    constructor <;> linarith
  have hpow := Real.rpow_le_rpow_of_exponent_le (x := (2 : ℝ)) (by norm_num) hExp
  have hshift : (2 : ℝ) ^ ((k : ℝ) + 1) =
      2 * (2 : ℝ) ^ (k : ℝ) := by
    rw [Real.rpow_add (by norm_num), Real.rpow_one]
    ring
  exact hpow.trans_eq hshift

theorem bandKP_local_growth_le (T : ℝ) (k : ℕ) (hT : 1 ≤ T) :
    bandKP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
      ≤ (16 * (2 : ℝ) ^ 16) * (8 * T) ^ (k : ℝ) := by
  have hT0 : 0 < T := by linarith
  have hk0 : 0 ≤ (k : ℝ) := Nat.cast_nonneg k
  have hbase : 0 ≤ (2 * T : ℝ) := by positivity
  have hbandExp : ((k : ℝ) - 2) + 1 + 1 = (k : ℝ) := by ring
  unfold bandKP
  rw [hbandExp, show ((k : ℝ) - 2) + 1 = (k : ℝ) - 1 by ring]
  calc
    (2 * T) ^ (k : ℝ) *
        dilKP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 1)
      ≤ (2 * T) ^ (k : ℝ) *
          ((16 * (2 : ℝ) ^ 16) * (4 : ℝ) ^ (k : ℝ)) :=
        mul_le_mul_of_nonneg_left (local_dilKP_growth_le k)
          (Real.rpow_nonneg hbase _)
    _ = (16 * (2 : ℝ) ^ 16) * ((2 * T) ^ (k : ℝ) * (4 : ℝ) ^ (k : ℝ)) := by ring
    _ = (16 * (2 : ℝ) ^ 16) * ((2 * T) * 4) ^ (k : ℝ) := by
      rw [← Real.mul_rpow (by positivity) (by norm_num)]
    _ = (16 * (2 : ℝ) ^ 16) * (8 * T) ^ (k : ℝ) := by
      rw [show (2 * T) * 4 = 8 * T by ring]

theorem fastWeight_local_growth_le (T : ℝ) (k : ℕ) (hT : 1 ≤ T) :
    (2 * T) ^ (((k : ℝ) - 2) + 1 + 1) *
        wCap (((k : ℝ) - 2) + 1)
      ≤ 2 * (8 * T) ^ (k : ℝ) := by
  have hk0 : 0 ≤ (k : ℝ) := Nat.cast_nonneg k
  have hT0 : 0 < T := by linarith
  have hbase : 0 ≤ (2 * T : ℝ) := by positivity
  rw [show ((k : ℝ) - 2) + 1 + 1 = (k : ℝ) by ring,
      show ((k : ℝ) - 2) + 1 = (k : ℝ) - 1 by ring]
  calc
    (2 * T) ^ (k : ℝ) * wCap ((k : ℝ) - 1)
      ≤ (2 * T) ^ (k : ℝ) * (2 * (2 : ℝ) ^ (k : ℝ)) :=
        mul_le_mul_of_nonneg_left (wCap_local_growth_le k)
          (Real.rpow_nonneg hbase _)
    _ = 2 * ((2 * T) ^ (k : ℝ) * (2 : ℝ) ^ (k : ℝ)) := by ring
    _ = 2 * ((2 * T) * 2) ^ (k : ℝ) := by
      rw [← Real.mul_rpow (by positivity) (by norm_num)]
    _ ≤ 2 * (8 * T) ^ (k : ℝ) := by
      apply mul_le_mul_of_nonneg_left _ (by norm_num)
      apply Real.rpow_le_rpow
      · positivity
      · nlinarith
      · exact hk0

theorem fastConstP_local_growth_le (T : ℝ) (k : ℕ) (hT : 1 ≤ T) :
    fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
      ≤ fastGrowthConstant * (8 * T) ^ k := by
  let Q : ℝ := (8 * T) ^ k
  have hQ1 : 1 ≤ Q := by
    dsimp [Q]
    exact one_le_pow₀ (by linarith)
  have hBand :
      bandKP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
        ≤ (16 * (2 : ℝ) ^ 16) * Q := by
    have h := bandKP_local_growth_le T k hT
    simpa only [Real.rpow_natCast, Q] using h
  have hWeight :
      (2 * T) ^ (((k : ℝ) - 2) + 1 + 1) *
          wCap (((k : ℝ) - 2) + 1)
        ≤ 2 * Q := by
    have h := fastWeight_local_growth_le T k hT
    simpa only [Real.rpow_natCast, Q] using h
  have hC : 0 ≤ fastColumnFactor := fastColumnFactor_nonneg
  have hcol :
      colConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
        ≤ (16 * (2 : ℝ) ^ 16) * Q * fastColumnFactor := by
    rw [colConstP_eq]
    dsimp [fastColumnFactor]
    exact mul_le_mul_of_nonneg_right hBand hC
  have hOne : 1 ≤ Q := hQ1
  calc
    fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
      = (colConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
          + bandKP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T) +
        ((2 * T) ^ (((k : ℝ) - 2) + 1 + 1) *
          wCap (((k : ℝ) - 2) + 1) + 1) := by
          unfold fastConstP
          ring
    _ ≤ ((16 * (2 : ℝ) ^ 16) * Q * fastColumnFactor
          + (16 * (2 : ℝ) ^ 16) * Q) + (2 * Q + Q) :=
      add_le_add (add_le_add hcol hBand) (add_le_add hWeight hOne)
    _ = fastGrowthConstant * Q := by
      unfold fastGrowthConstant
      ring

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
        rw [← Real.rpow_def_of_pos hN]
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

/-- The overhang of the smoothed dyadic partition beyond Hmax.
It has the same inverse-square tail as the unsmoothed overhang because the
box-spline multiplier is bounded by one. -/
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

/-- The finite truncated oscillatory sum with the dyadic smoothed bands
replaced by their per-column fast evaluators. -/
noncomputable def oscTruncSmoothFast
    (h : ℝ) (r : ℕ) (N : ℝ) (Y Hmax J : ℕ)
    (H A B : ℝ) (d : ℕ) : ℝ :=
  -(1 / (2 * Real.pi ^ 2)) *
    ((∑ n ∈ Icc 1 Hmax,
        middleWeight H n * hiFSmooth (cfun Y) h r N Y n) +
      ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        cfun Y a * evalBand h r d B A (H * 2 ^ j) N a)

/-- **Fast evaluation of the actual truncated smoothed oscillatory sum.**
The error is the sum of (i) the Taylor-plus-fast-column error over all retained
bands and columns and (ii) the inverse-square overhang beyond Hmax. -/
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
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ)) :
    |oscTrunc h r N Y Mc - oscTruncSmoothFast h r N Y Hmax J H A B d|
      ≤ 1 / (2 * Real.pi ^ 2) *
        ((J : ℝ) * (Y : ℝ) *
            ((Y : ℝ) * (2 * N ^ (-B) + fastErrBand h r d S A Tmax N)) +
          ((J : ℝ) + 1) * ((Y : ℝ) * (Y : ℝ) / (Hmax : ℝ))) := by
  have hH0 : 0 < H := by linarith
  have hHmax1 : 1 ≤ Hmax := hm1.trans hmHm
  let F : ℝ := ∑ n ∈ Icc 1 Hmax,
    (1 / (n : ℝ) ^ 2) * hiFSmooth (cfun Y) h r N Y n
  let mid : ℝ := ∑ n ∈ Icc 1 Hmax,
    middleWeight H n * hiFSmooth (cfun Y) h r N Y n
  let bands : ℝ := ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
    cfun Y a * smBand h r (H * 2 ^ j) N m Mc a
  let evals : ℝ := ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
    cfun Y a * evalBand h r d B A (H * 2 ^ j) N a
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
  have hrawTail : |rawTail| ≤ (Y : ℝ) * (Y : ℝ) / (Hmax : ℝ) := by
    dsimp [rawTail]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      ∑ n ∈ Ioc Hmax Mc,
          |(1 / (n : ℝ) ^ 2) * hiFSmooth (cfun Y) h r N Y n|
        ≤ ∑ n ∈ Ioc Hmax Mc,
            (Y : ℝ) * (Y : ℝ) * (1 / (n : ℝ) ^ 2) := by
          apply Finset.sum_le_sum
          intro n hn
          have hcoef :=
            hiFSmooth_abs_le (cfun Y) (Y : ℝ) Y
              (fun a _ => cfun_abs_le Y a) (Nat.cast_nonneg Y)
              h hh r N n
          rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ (1 / (n : ℝ) ^ 2))]
          calc
            (1 / (n : ℝ) ^ 2) * |hiFSmooth (cfun Y) h r N Y n|
              ≤ (1 / (n : ℝ) ^ 2) * ((Y : ℝ) * (Y : ℝ)) :=
                mul_le_mul_of_nonneg_left hcoef (by positivity)
            _ = (Y : ℝ) * (Y : ℝ) * (1 / (n : ℝ) ^ 2) := by ring
      _ = (Y : ℝ) * (Y : ℝ) *
          ∑ n ∈ Ioc Hmax Mc, 1 / (n : ℝ) ^ 2 := by rw [Finset.mul_sum]
      _ ≤ (Y : ℝ) * (Y : ℝ) * (1 / (Hmax : ℝ)) :=
        mul_le_mul_of_nonneg_left
          (inv_sq_tail Hmax Mc hHmax1 hHmaxMc) (by positivity)
      _ = (Y : ℝ) * (Y : ℝ) / (Hmax : ℝ) := by ring
  have hglobal :=
    weighted_band_smooth_eval_error hh r d hr S A B H Tmax N X0 J m Mc Y
      hH1 hHT hm1 hmH hM hN1 hA hB hTl hS0 hSd hX0 hXr hdX
      (cfun Y) (Y : ℝ) (Nat.cast_nonneg Y)
      (fun a _ => cfun_abs_le Y a)
  have hsub : bands - evals =
      ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        cfun Y a * (smBand h r (H * 2 ^ j) N m Mc a -
          evalBand h r d B A (H * 2 ^ j) N a) := by
    dsimp [bands, evals]
    simp only [mul_sub, Finset.sum_sub_distrib]
  have hbandErr :
      |bands - evals| ≤
        (J : ℝ) * (Y : ℝ) *
          ((Y : ℝ) * (2 * N ^ (-B) + fastErrBand h r d S A Tmax N)) := by
    rw [hsub]
    exact hglobal
  have hover :=
    smooth_overhang_le H hH0 J Hmax Mc hHmax1 hHmaxMc
      h hh r N Y (cfun Y) (Y : ℝ) (Nat.cast_nonneg Y)
      (fun a ha => cfun_abs_le Y a)
  have hcombined : |F - (mid + evals)| ≤
      (J : ℝ) * (Y : ℝ) *
          ((Y : ℝ) * (2 * N ^ (-B) + fastErrBand h r d S A Tmax N)) +
        (J : ℝ) * ((Y : ℝ) * (Y : ℝ) / (Hmax : ℝ)) := by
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
            ((Y : ℝ) * (2 * N ^ (-B) + fastErrBand h r d S A Tmax N)) +
          (J : ℝ) * ((Y : ℝ) * (Y : ℝ) / (Hmax : ℝ)) :=
        add_le_add hbandErr hover
  have hcombinedTail :
      |(F + rawTail) - (mid + evals)| ≤
        (J : ℝ) * (Y : ℝ) *
            ((Y : ℝ) * (2 * N ^ (-B) + fastErrBand h r d S A Tmax N)) +
          ((J : ℝ) + 1) * ((Y : ℝ) * (Y : ℝ) / (Hmax : ℝ)) := by
    have heq : (F + rawTail) - (mid + evals) =
        (F - (mid + evals)) + rawTail := by ring
    rw [heq]
    calc
      |(F - (mid + evals)) + rawTail|
        ≤ |F - (mid + evals)| + |rawTail| := abs_add_le _ _
      _ ≤
          ((J : ℝ) * (Y : ℝ) *
              ((Y : ℝ) * (2 * N ^ (-B) + fastErrBand h r d S A Tmax N)) +
            (J : ℝ) * ((Y : ℝ) * (Y : ℝ) / (Hmax : ℝ))) +
            (Y : ℝ) * (Y : ℝ) / (Hmax : ℝ) :=
          add_le_add hcombined hrawTail
      _ = (J : ℝ) * (Y : ℝ) *
            ((Y : ℝ) * (2 * N ^ (-B) + fastErrBand h r d S A Tmax N)) +
          ((J : ℝ) + 1) * ((Y : ℝ) * (Y : ℝ) / (Hmax : ℝ)) := by ring
  have hosc :
      oscTrunc h r N Y Mc - oscTruncSmoothFast h r N Y Hmax J H A B d =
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
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ)) :
    |smoothS (boxSpline h r) N Y X -
        (elemBox h r N Y + oscTruncSmoothFast h r N Y Hmax J H A B d)|
      ≤
        1 / (2 * Real.pi ^ 2) *
          ∑ a ∈ Ioc 0 Y,
            (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
              (1 / (Mc : ℝ))) +
        1 / (2 * Real.pi ^ 2) *
          ((J : ℝ) * (Y : ℝ) *
              ((Y : ℝ) * (2 * N ^ (-B) + fastErrBand h r d S A Tmax N)) +
            ((J : ℝ) + 1) * ((Y : ℝ) * (Y : ℝ) / (Hmax : ℝ))) := by
  have hHmax1 : 1 ≤ Hmax := hm1.trans hmHm
  have hMc1 : (1 : ℝ) ≤ (Mc : ℝ) := by
    have hn : (1 : ℕ) ≤ Mc := hHmax1.trans hHmaxMc
    exact_mod_cast hn
  have htrunc :=
    smoothS_box_approx hh r N hN Y X hX (M := Mc) hMc1
  have hfast :=
    oscTrunc_smooth_fast_error hh r d hr S A B H Tmax N X0
      J m Hmax Mc Y hH1 hHT hm1 hmH hmHm hHmaxMc hJ hM
      hN1 hA hB hTl hS0 hSd hX0 hXr hdX
  have heq :
      smoothS (boxSpline h r) N Y X -
          (elemBox h r N Y + oscTruncSmoothFast h r N Y Hmax J H A B d)
        =
        (smoothS (boxSpline h r) N Y X -
            (elemBox h r N Y + oscTrunc h r N Y Mc)) +
          (oscTrunc h r N Y Mc -
            oscTruncSmoothFast h r N Y Hmax J H A B d) := by
    ring
  rw [heq]
  exact (abs_add_le _ _).trans (add_le_add htrunc hfast)

/-- The same approximation with the Taylor-weighted column error replaced
by its coarse closed-form envelope. -/
theorem smoothS_box_fast_approx_coarse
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
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ)) :
    |smoothS (boxSpline h r) N Y X -
        (elemBox h r N Y + oscTruncSmoothFast h r N Y Hmax J H A B d)|
      ≤
        1 / (2 * Real.pi ^ 2) *
          ∑ a ∈ Ioc 0 Y,
            (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
              (1 / (Mc : ℝ))) +
        1 / (2 * Real.pi ^ 2) *
          ((J : ℝ) * (Y : ℝ) *
              ((Y : ℝ) *
                (2 * N ^ (-B) +
                  (d : ℝ) *
                    (max 1 (2 * Real.pi * ((r : ℝ) * h)) ^ d) *
                    (fastConstPSum S Tmax d * N ^ (-A)))) +
            ((J : ℝ) + 1) * ((Y : ℝ) * (Y : ℝ) / (Hmax : ℝ))) := by
  have hH0 : 0 ≤ H := by linarith
  have hTmax : 0 ≤ Tmax :=
    (mul_nonneg hH0 (by positivity)).trans hHT
  have hN0 : 0 < N := by linarith
  have hfast :=
    smoothS_box_fast_approx hh r d hr N hN Y X hX
      S A B H Tmax X0 J m Hmax Mc hH1 hHT hm1 hmH hmHm
      hHmaxMc hJ hM hN1 hA hB hTl hS0 hSd hX0 hXr hdX
  have hcoarse :=
    fastErrBand_coarse_le h hh r d S A Tmax N hTmax hN0
  let bandInner : ℝ :=
    (Y : ℝ) * (2 * N ^ (-B) + fastErrBand h r d S A Tmax N)
  let bandInnerCoarse : ℝ :=
    (Y : ℝ) *
      (2 * N ^ (-B) +
        (d : ℝ) * (max 1 (2 * Real.pi * ((r : ℝ) * h)) ^ d) *
          (fastConstPSum S Tmax d * N ^ (-A)))
  have hinner : bandInner ≤ bandInnerCoarse := by
    dsimp [bandInner, bandInnerCoarse]
    apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg Y)
    linarith [hcoarse]
  have hJY : 0 ≤ (J : ℝ) * (Y : ℝ) :=
    mul_nonneg (Nat.cast_nonneg J) (Nat.cast_nonneg Y)
  let bandTotal : ℝ := (J : ℝ) * (Y : ℝ) * bandInner
  let bandTotalCoarse : ℝ := (J : ℝ) * (Y : ℝ) * bandInnerCoarse
  have hband : bandTotal ≤ bandTotalCoarse := by
    dsimp [bandTotal, bandTotalCoarse]
    exact mul_le_mul_of_nonneg_left hinner hJY
  let overhangError : ℝ :=
    ((J : ℝ) + 1) * ((Y : ℝ) * (Y : ℝ) / (Hmax : ℝ))
  have htotal : bandTotal + overhangError ≤ bandTotalCoarse + overhangError := by
    exact add_le_add_left hband overhangError
  have hk : 0 ≤ 1 / (2 * Real.pi ^ 2) := by positivity
  have hscaled := mul_le_mul_of_nonneg_left htotal hk
  unfold oscTruncSmoothFast at hfast ⊢
  have hfinal :
      (1 / (2 * Real.pi ^ 2)) *
          ∑ a ∈ Ioc 0 Y,
            (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
              (1 / (Mc : ℝ))) +
        (1 / (2 * Real.pi ^ 2)) * (bandTotal + overhangError)
      ≤
      (1 / (2 * Real.pi ^ 2)) *
          ∑ a ∈ Ioc 0 Y,
            (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
              (1 / (Mc : ℝ))) +
        (1 / (2 * Real.pi ^ 2)) * (bandTotalCoarse + overhangError) := by
    exact add_le_add_right hscaled
      ((1 / (2 * Real.pi ^ 2)) *
        ∑ a ∈ Ioc 0 Y,
          (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
            (1 / (Mc : ℝ))))
  exact hfast.trans hfinal

/-- The smoothed partial-mean approximation with the factorial series summed:
the Taylor/fast-column contribution is now a single exponential in h r Tmax,
with a universal constant independent of S and d. -/
theorem smoothS_box_fast_approx_exp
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
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ)) :
    |smoothS (boxSpline h r) N Y X -
        (elemBox h r N Y + oscTruncSmoothFast h r N Y Hmax J H A B d)|
      ≤
        1 / (2 * Real.pi ^ 2) *
          ∑ a ∈ Ioc 0 Y,
            (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
              (1 / (Mc : ℝ))) +
        1 / (2 * Real.pi ^ 2) *
          ((J : ℝ) * (Y : ℝ) *
              ((Y : ℝ) *
                (2 * N ^ (-B) +
                  fastGrowthConstant * N ^ (-A) *
                    Real.exp (16 * Real.pi * ((r : ℝ) * h) * Tmax))) +
            ((J : ℝ) + 1) * ((Y : ℝ) * (Y : ℝ) / (Hmax : ℝ))) := by
  have hH0 : 0 ≤ H := by linarith
  have hTmax1 : 1 ≤ Tmax := by
    have h2J : (1 : ℝ) ≤ 2 ^ J := one_le_pow₀ (by norm_num)
    have hfac : 0 ≤ H * (2 ^ J - 1) :=
      mul_nonneg (by linarith) (by linarith)
    nlinarith [hHT, h2J, hfac]
  have hN0 : 0 < N := by linarith
  have hfast :=
    smoothS_box_fast_approx hh r d hr N hN Y X hX
      S A B H Tmax X0 J m Hmax Mc hH1 hHT hm1 hmH hmHm
      hHmaxMc hJ hM hN1 hA hB hTl hS0 hSd hX0 hXr hdX
  have hexp :=
    fastErrBand_exp_le h hh r d S A Tmax N hTmax1 hN0
  let bandInner : ℝ :=
    (Y : ℝ) * (2 * N ^ (-B) + fastErrBand h r d S A Tmax N)
  let bandInnerExp : ℝ :=
    (Y : ℝ) *
      (2 * N ^ (-B) +
        fastGrowthConstant * N ^ (-A) *
          Real.exp (16 * Real.pi * ((r : ℝ) * h) * Tmax))
  have hinner : bandInner ≤ bandInnerExp := by
    dsimp [bandInner, bandInnerExp]
    apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg Y)
    linarith [hexp]
  have hJY : 0 ≤ (J : ℝ) * (Y : ℝ) :=
    mul_nonneg (Nat.cast_nonneg J) (Nat.cast_nonneg Y)
  let bandTotal : ℝ := (J : ℝ) * (Y : ℝ) * bandInner
  let bandTotalExp : ℝ := (J : ℝ) * (Y : ℝ) * bandInnerExp
  have hband : bandTotal ≤ bandTotalExp := by
    dsimp [bandTotal, bandTotalExp]
    exact mul_le_mul_of_nonneg_left hinner hJY
  let overhangError : ℝ :=
    ((J : ℝ) + 1) * ((Y : ℝ) * (Y : ℝ) / (Hmax : ℝ))
  have htotal :
      bandTotal + overhangError ≤ bandTotalExp + overhangError :=
    add_le_add_left hband overhangError
  have hk : 0 ≤ 1 / (2 * Real.pi ^ 2) := by positivity
  have hscaled := mul_le_mul_of_nonneg_left htotal hk
  unfold oscTruncSmoothFast at hfast ⊢
  have hfinal :
      (1 / (2 * Real.pi ^ 2)) *
          ∑ a ∈ Ioc 0 Y,
            (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
              (1 / (Mc : ℝ))) +
        (1 / (2 * Real.pi ^ 2)) * (bandTotal + overhangError)
      ≤
      (1 / (2 * Real.pi ^ 2)) *
          ∑ a ∈ Ioc 0 Y,
            (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
              (1 / (Mc : ℝ))) +
        (1 / (2 * Real.pi ^ 2)) * (bandTotalExp + overhangError) := by
    exact add_le_add_right hscaled
      ((1 / (2 * Real.pi ^ 2)) *
        ∑ a ∈ Ioc 0 Y,
          (a : ℝ) * ((a / (2 * Real.pi * h * (Mc : ℝ))) ^ r *
            (1 / (Mc : ℝ))))
  exact hfast.trans hfinal

end ThreeTen
end DirichletDivisor
