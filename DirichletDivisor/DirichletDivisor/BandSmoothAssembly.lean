import DirichletDivisor.BandSmoothEval

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-! # Global aggregation of the smoothed band evaluator

The pointwise theorem `band_eval_error` controls one band and one column.  This file
sums that estimate over all columns `a ≤ Y` and all dyadic bands
`T = H * 2^j`.  The largest band controls the monomial fast-evaluation constant,
so the resulting bound is uniform in both indices.
-/

/-- **Global smoothed-band evaluation error.**  Summing the per-column estimate over
`a ≤ Y` and the first `J` dyadic bands costs only the number of terms, while the
fast-evaluation constant is evaluated at the largest scale `Tmax`. -/
theorem weighted_band_smooth_eval_error
    {h : ℝ} (hh : 0 < h) (r d : ℕ) (hr : 1 ≤ r)
    (S A B H Tmax N X0 : ℝ) (J : ℕ) (m M Y : ℕ)
    (hH1 : 1 ≤ H) (hHT : H * 2 ^ J ≤ Tmax)
    (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ H) (hM : 4 * Tmax ≤ (M : ℝ))
    (hN1 : 1 ≤ N) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ H)
    (hS0 : 0 ≤ S) (hSd : (d : ℝ) ≤ S)
    (hX0 : 0 < X0) (hXr : N ^ B ≤ X0 ^ r)
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ))
    (c : ℕ → ℝ) (C : ℝ) (hC : 0 ≤ C)
    (hc : ∀ a ∈ Icc 1 Y, |c a| ≤ C) :
    |∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        c a * (smBand h r (H * 2 ^ j) N m M a
          - evalBandLocal h r d B A X0 (H * 2 ^ j) N a)|
      ≤ (J : ℝ) * (Y : ℝ) *
          (C * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) := by
  have hH0 : 0 ≤ H := by linarith
  have hterm : ∀ j ∈ Finset.range J, ∀ a ∈ Icc 1 Y,
      |c a * (smBand h r (H * 2 ^ j) N m M a
        - evalBandLocal h r d B A X0 (H * 2 ^ j) N a)|
        ≤ C * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)) := by
    intro j hj a ha
    let Tj : ℝ := H * 2 ^ j
    have hj' : j ≤ J := (Finset.mem_range.1 hj).le
    have hpowj : (1 : ℝ) ≤ 2 ^ j := one_le_pow₀ (by norm_num)
    have hpowJ : (2 : ℝ) ^ j ≤ 2 ^ J :=
      pow_le_pow_right₀ (by norm_num) hj'
    have hTj : H ≤ Tj := by
      dsimp [Tj]
      calc H = H * 1 := by ring
        _ ≤ H * 2 ^ j := mul_le_mul_of_nonneg_left hpowj hH0
    have hTj1 : 1 ≤ Tj := hH1.trans hTj
    have hTjTmax : Tj ≤ Tmax := by
      dsimp [Tj]
      exact (mul_le_mul_of_nonneg_left hpowJ hH0).trans hHT
    have hmj : (m : ℝ) ≤ Tj := hmH.trans hTj
    have hMTj : 4 * Tj ≤ (M : ℝ) := by
      calc 4 * Tj ≤ 4 * Tmax :=
          mul_le_mul_of_nonneg_left hTjTmax (by norm_num)
        _ ≤ (M : ℝ) := hM
    have hTlj : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ Tj :=
      hTl.trans hTj
    have ha1 : (1 : ℕ) ≤ a := (Finset.mem_Icc.1 ha).1
    have hband :
        |smBand h r Tj N m M a - evalBandLocal h r d B A X0 Tj N a|
          ≤ 2 * N ^ (-B) +
              fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0) :=
      band_eval_error_local hh r d hr S A B Tj N X0 hTj1 m M a ha1
        hm1 hmj hMTj hN1 hA hB hTlj hS0 hSd hX0 hXr hdX
    rw [abs_mul]
    calc |c a| * |smBand h r Tj N m M a - evalBandLocal h r d B A X0 Tj N a|
        ≤ C * |smBand h r Tj N m M a - evalBandLocal h r d B A X0 Tj N a| :=
          mul_le_mul_of_nonneg_right (hc a ha) (abs_nonneg _)
      _ ≤ C * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)) :=
          mul_le_mul_of_nonneg_left hband hC
  have hinner : ∀ j ∈ Finset.range J,
      |∑ a ∈ Icc 1 Y,
          c a * (smBand h r (H * 2 ^ j) N m M a
            - evalBandLocal h r d B A X0 (H * 2 ^ j) N a)|
        ≤ ∑ a ∈ Icc 1 Y,
          C * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)) := by
    intro j hj
    calc
      |∑ a ∈ Icc 1 Y,
          c a * (smBand h r (H * 2 ^ j) N m M a
            - evalBandLocal h r d B A X0 (H * 2 ^ j) N a)|
          ≤ ∑ a ∈ Icc 1 Y,
              |c a * (smBand h r (H * 2 ^ j) N m M a
                - evalBandLocal h r d B A X0 (H * 2 ^ j) N a)| :=
            Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ a ∈ Icc 1 Y,
          C * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)) :=
        Finset.sum_le_sum (fun a ha => hterm j hj a ha)
  calc
    |∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        c a * (smBand h r (H * 2 ^ j) N m M a
          - evalBandLocal h r d B A X0 (H * 2 ^ j) N a)|
      ≤ ∑ j ∈ Finset.range J,
          |∑ a ∈ Icc 1 Y,
            c a * (smBand h r (H * 2 ^ j) N m M a
              - evalBandLocal h r d B A X0 (H * 2 ^ j) N a)| :=
          Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
          C * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)) :=
        Finset.sum_le_sum hinner
    _ = (J : ℝ) * ((Y : ℝ) *
          (C * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)))) := by simp
    _ = (J : ℝ) * (Y : ℝ) *
          (C * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) := by ring


/-- The global smoothed-band error in pure power form. -/
theorem weighted_band_smooth_eval_error_power
    {h : ℝ} (hh : 0 < h) (r d : ℕ) (hr : 1 ≤ r)
    (S A B H Tmax N X0 κ : ℝ) (J : ℕ) (m M Y : ℕ)
    (hH1 : 1 ≤ H) (hHT : H * 2 ^ J ≤ Tmax)
    (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ H) (hM : 4 * Tmax ≤ (M : ℝ))
    (hN1 : 1 ≤ N) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ H)
    (hS0 : 0 ≤ S) (hSd : (d : ℝ) ≤ S)
    (hX0 : 0 < X0) (hXr : N ^ B ≤ X0 ^ r)
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ))
    (hscale : 8 * (r : ℝ) * X0 ≤ κ * Real.log N)
    (c : ℕ → ℝ) (C : ℝ) (hC : 0 ≤ C)
    (hc : ∀ a ∈ Icc 1 Y, |c a| ≤ C) :
    |∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        c a * (smBand h r (H * 2 ^ j) N m M a
          - evalBandLocal h r d B A X0 (H * 2 ^ j) N a)|
      ≤ (J : ℝ) * (Y : ℝ) *
          (C * (2 * N ^ (-B) + fastGrowthConstant * N ^ (κ - A))) := by
  have hglobal :=
    weighted_band_smooth_eval_error hh r d hr S A B H Tmax N X0 J m M Y
      hH1 hHT hm1 hmH hM hN1 hA hB hTl hS0 hSd hX0 hXr hdX c C hC hc
  have hN0 : 0 < N := by linarith
  have hExp : Real.exp (8 * (r : ℝ) * X0) ≤ N ^ κ := by
    calc
      Real.exp (8 * (r : ℝ) * X0) ≤ Real.exp (κ * Real.log N) :=
        Real.exp_le_exp.mpr hscale
      _ = N ^ κ := by
        rw [← Real.rpow_def_of_pos hN0]
        congr 1
        ring
  have hpow :
      N ^ (-A) * Real.exp (8 * (r : ℝ) * X0) ≤ N ^ (κ - A) := by
    calc
      N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)
          ≤ N ^ (-A) * N ^ κ :=
        mul_le_mul_of_nonneg_left hExp (Real.rpow_nonneg hN0.le _)
      _ = N ^ (-A + κ) := by rw [← Real.rpow_add hN0]
      _ = N ^ (κ - A) := by congr 1; ring
  have hfast :
      fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)
        ≤ fastGrowthConstant * N ^ (κ - A) :=
    calc
      fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)
          = fastGrowthConstant *
              (N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)) := by ring
      _ ≤ fastGrowthConstant * N ^ (κ - A) :=
        mul_le_mul_of_nonneg_left hpow fastGrowthConstant_nonneg
  have hinner :
      C * (2 * N ^ (-B) +
          fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))
        ≤ C * (2 * N ^ (-B) +
          fastGrowthConstant * N ^ (κ - A)) := by
    apply mul_le_mul_of_nonneg_left _ hC
    exact add_le_add_left hfast (2 * N ^ (-B))
  have hJY : 0 ≤ (J : ℝ) * (Y : ℝ) := by positivity
  calc
    |∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        c a * (smBand h r (H * 2 ^ j) N m M a
          - evalBandLocal h r d B A X0 (H * 2 ^ j) N a)|
      ≤ (J : ℝ) * (Y : ℝ) *
          (C * (2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0))) :=
      hglobal
    _ ≤ (J : ℝ) * (Y : ℝ) *
          (C * (2 * N ^ (-B) + fastGrowthConstant * N ^ (κ - A))) :=
      mul_le_mul_of_nonneg_left hinner hJY

end ThreeTen
end DirichletDivisor
