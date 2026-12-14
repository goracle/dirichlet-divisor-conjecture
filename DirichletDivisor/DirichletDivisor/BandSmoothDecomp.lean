import DirichletDivisor.BandSmoothAssembly
import DirichletDivisor.BandFastAssembly
import DirichletDivisor.OscFastLink
import DirichletDivisor.ThreeTen.SmoothSBox
import DirichletDivisor.WeightDecomp

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-! # Exact dyadic decomposition for the frequency-smoothed Fourier sum

The truncated oscillatory term in the box-spline formula has Fourier multiplier
cosM (unifH h) (2π n/a)^r.  This file keeps that multiplier inside the
frequency sum, carries the partition-of-unity decomposition through unchanged,
and identifies the resulting band pieces with smBand.  Thus the new
per-band evaluator is attached to the actual smoothed Fourier sum, not to the
unsmoothed surrogate.
-/

/-- The column sum at frequency n with the box-spline smoothing multiplier. -/
noncomputable def hiFSmooth (c : ℕ → ℝ) (h : ℝ) (r : ℕ) (N : ℝ)
    (Y n : ℕ) : ℝ :=
  ∑ a ∈ Icc 1 Y, c a *
    (cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r *
      Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))))

/-- Swapping the frequency and column sums identifies a smooth band with
the sum of its column contributions. -/
theorem smooth_colSum_swap (c : ℕ → ℝ) (h : ℝ) (r : ℕ) (T N : ℝ)
    (m M Y : ℕ) :
    ∑ n ∈ Ioc m M, partWeight T (n : ℝ) * hiFSmooth c h r N Y n
      = ∑ a ∈ Icc 1 Y, c a * smBand h r T N m M a := by
  unfold hiFSmooth smBand
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro n _
  apply Finset.sum_congr rfl
  intro a _
  ring

/-- **Exact smoothed dyadic decomposition.**  The weighted Fourier sum through
Hmax is its middle contribution plus the J smoothed bands, minus the
part of those bands lying beyond Hmax. -/
theorem weighted_band_smooth_decomp
    (H : ℝ) (hH : 0 < H) (J : ℕ) (m Hmax Mc : ℕ)
    (hmH : (m : ℝ) ≤ H) (hmHm : m ≤ Hmax) (hHM : Hmax ≤ Mc)
    (hJ : (Hmax : ℝ) ≤ H * 2 ^ J)
    (h : ℝ) (r : ℕ) (N : ℝ) (Y : ℕ) (c : ℕ → ℝ) :
    ∑ n ∈ Icc 1 Hmax, (1 / (n : ℝ) ^ 2) * hiFSmooth c h r N Y n
      = ∑ n ∈ Icc 1 Hmax, middleWeight H n * hiFSmooth c h r N Y n
        + ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
            c a * smBand h r (H * 2 ^ j) N m Mc a
        - ∑ j ∈ Finset.range J, ∑ n ∈ Ioc Hmax Mc,
            partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n := by
  rw [weighted_sum_decomp H hH J Hmax hJ (hiFSmooth c h r N Y)]
  have hj : ∀ j ∈ Finset.range J,
      ∑ n ∈ Icc 1 Hmax, partWeight (H * 2 ^ j) (n : ℝ) *
          hiFSmooth c h r N Y n
        = (∑ a ∈ Icc 1 Y, c a * smBand h r (H * 2 ^ j) N m Mc a)
          - ∑ n ∈ Ioc Hmax Mc,
              partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n := by
    intro j _
    have h2j : (1 : ℝ) ≤ 2 ^ j := one_le_pow₀ (by norm_num)
    have hTj : H ≤ H * 2 ^ j := by
      have hprod : 0 ≤ H * (2 ^ j - 1) :=
        mul_nonneg hH.le (sub_nonneg.mpr h2j)
      nlinarith
    calc
      ∑ n ∈ Icc 1 Hmax, partWeight (H * 2 ^ j) (n : ℝ) *
          hiFSmooth c h r N Y n
        = (∑ n ∈ Ioc m Mc, partWeight (H * 2 ^ j) (n : ℝ) *
              hiFSmooth c h r N Y n)
            - ∑ n ∈ Ioc Hmax Mc,
                partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n :=
          band_sum_trunc (H * 2 ^ j) (by positivity) m Hmax Mc
            (hmH.trans hTj) hmHm hHM _
      _ = (∑ a ∈ Icc 1 Y, c a * smBand h r (H * 2 ^ j) N m Mc a)
            - ∑ n ∈ Ioc Hmax Mc,
                partWeight (H * 2 ^ j) (n : ℝ) * hiFSmooth c h r N Y n := by
          rw [smooth_colSum_swap]
  rw [Finset.sum_congr rfl hj, Finset.sum_sub_distrib]
  ring

/-- Regroup the finite smoothed Fourier sum in oscTrunc by frequency.
The coefficient cfun Y a is exactly a on the summation range. -/
theorem oscTrunc_smooth_regroup (h : ℝ) (r : ℕ) (N : ℝ) (Y M : ℕ) :
    oscTrunc h r N Y M
      = -(1 / (2 * Real.pi ^ 2)) *
          ∑ n ∈ Icc 1 M, (1 / (n : ℝ) ^ 2) *
            hiFSmooth (cfun Y) h r N Y n := by
  have hsum (a : ℕ) :
      (∑ n ∈ Finset.range (M + 1), oscInner h r N (a : ℝ) n)
        = ∑ n ∈ Icc 1 M, oscInner h r N (a : ℝ) n :=
    sum_range_succ_eq_icc
      (fun n => oscInner h r N (a : ℝ) n) (by simp [oscInner]) M
  have hcol (n : ℕ) :
      ∑ a ∈ Ioc 0 Y, (a : ℝ) * oscInner h r N (a : ℝ) n
        = (1 / (n : ℝ) ^ 2) * hiFSmooth (cfun Y) h r N Y n := by
    unfold oscInner hiFSmooth
    rw [← icc_one_eq_ioc Y]
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro a ha
    have hay : a ≤ Y := (Finset.mem_Icc.1 ha).2
    have hcf : cfun Y a = (a : ℝ) := by
      unfold cfun
      rw [Nat.min_eq_left hay]
    rw [hcf]
    ring
  have hswap :
      ∑ a ∈ Ioc 0 Y, (a : ℝ) *
          ∑ n ∈ Icc 1 M, oscInner h r N (a : ℝ) n
        = ∑ n ∈ Icc 1 M, (1 / (n : ℝ) ^ 2) *
            hiFSmooth (cfun Y) h r N Y n := by
    calc
      ∑ a ∈ Ioc 0 Y, (a : ℝ) *
          ∑ n ∈ Icc 1 M, oscInner h r N (a : ℝ) n
        = ∑ a ∈ Ioc 0 Y, ∑ n ∈ Icc 1 M,
            (a : ℝ) * oscInner h r N (a : ℝ) n := by
          simp_rw [Finset.mul_sum]
      _ = ∑ n ∈ Icc 1 M, ∑ a ∈ Ioc 0 Y,
            (a : ℝ) * oscInner h r N (a : ℝ) n := by
          rw [Finset.sum_comm]
      _ = ∑ n ∈ Icc 1 M, (1 / (n : ℝ) ^ 2) *
            hiFSmooth (cfun Y) h r N Y n := by
          apply Finset.sum_congr rfl
          intro n _
          exact hcol n
  unfold oscTrunc
  simp_rw [hsum]
  rw [hswap]

end ThreeTen
end DirichletDivisor
