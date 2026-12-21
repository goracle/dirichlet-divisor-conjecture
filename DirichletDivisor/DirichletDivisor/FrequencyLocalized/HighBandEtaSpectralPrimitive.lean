module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaFourierCoefficients

@[expose] public section

/-!
# Spectral primitive: stretched-exponential Fourier tails

The Fourier coefficients of the period-two normalized Gevrey bump decay like
exp(-sqrt(2|n|)).  This module isolates a useful tail estimate: once the
frequency lies above a cutoff L, its coefficient is bounded by
exp(-sqrt(L)) times a reciprocal-square majorant.  The same statement holds
on both sides of the integer spectrum.  It is the first uniform estimate
needed to replace the quadratic-size left-grid primitive by a logarithmic
Fourier truncation.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- For L ≤ n, split the available stretched-exponential decay into a
cutoff factor exp(-sqrt(L)) and a summable residual exp(-sqrt(n)/3). -/
theorem highBandEtaFourier_sqrt_split
    (L n : ℕ) (hLn : L ≤ n) :
    Real.sqrt (2 * (n : ℝ)) ≥
      Real.sqrt (L : ℝ) + Real.sqrt (n : ℝ) / 3 := by
  have hLnR : (L : ℝ) ≤ (n : ℝ) := by exact_mod_cast hLn
  have hn : 0 ≤ (n : ℝ) := by positivity
  have hsqrt2 : (4 / 3 : ℝ) ≤ Real.sqrt 2 := by
    have hsquare := Real.sq_sqrt (show (0 : ℝ) ≤ 2 by norm_num)
    have hsquare' : (4 / 3 : ℝ) ^ 2 ≤ 2 := by norm_num
    nlinarith [Real.sqrt_nonneg (2 : ℝ), hsquare]
  have hsqrtmul :
      Real.sqrt (2 * (n : ℝ)) =
        Real.sqrt 2 * Real.sqrt (n : ℝ) := by
    rw [Real.sqrt_mul (show (0 : ℝ) ≤ (2 : ℝ) by norm_num)]
  have hroot : Real.sqrt (L : ℝ) ≤ Real.sqrt (n : ℝ) :=
    Real.sqrt_le_sqrt hLnR
  rw [hsqrtmul]
  calc
    Real.sqrt 2 * Real.sqrt (n : ℝ)
        ≥ (4 / 3 : ℝ) * Real.sqrt (n : ℝ) :=
          mul_le_mul_of_nonneg_right hsqrt2 (Real.sqrt_nonneg _)
    _ ≥ Real.sqrt (L : ℝ) + Real.sqrt (n : ℝ) / 3 := by
          nlinarith [hroot]

/-- Positive-frequency Fourier coefficients have a reciprocal-square
majorant, with the cutoff dependence isolated as exp(-sqrt(L)). -/
theorem highBandEtaFourierCoeff_pos_cutoff_bound_eventually
    (L : ℕ) :
    ∀ᶠ n : ℕ in Filter.atTop,
      L ≤ n →
        ‖highBandEtaPeriodicFourierCoeff (n : ℤ)‖ ≤
          2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
            (((n : ℝ) ^ 2)⁻¹) := by
  have hdecay :=
    highBand_exp_neg_sqrt_nat_le_inv_sq_eventually
      (1 / 3 : ℝ) (by norm_num)
  filter_upwards [hdecay] with n hn hLn
  have hcoeff := highBandEtaPeriodicFourierCoeff_norm_le (n : ℤ)
  have habs : |((n : ℤ) : ℝ)| = (n : ℝ) :=
    abs_of_nonneg (by positivity)
  rw [habs] at hcoeff
  have hsplit := highBandEtaFourier_sqrt_split L n hLn
  have hexp :
      Real.exp (-Real.sqrt (2 * (n : ℝ))) ≤
        Real.exp (-Real.sqrt (L : ℝ)) *
          Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
    calc
      Real.exp (-Real.sqrt (2 * (n : ℝ)))
          ≤ Real.exp (-Real.sqrt (L : ℝ) -
              (1 / 3 : ℝ) * Real.sqrt (n : ℝ)) :=
            Real.exp_le_exp.mpr (by nlinarith [hsplit])
      _ = Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
            rw [← Real.exp_add]
            congr 1
            ring
  calc
    ‖highBandEtaPeriodicFourierCoeff (n : ℤ)‖
        ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * (n : ℝ))) := hcoeff
    _ ≤ 2 ^ 15 *
          (Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ))) :=
          mul_le_mul_of_nonneg_left hexp (by positivity)
    _ ≤ 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
          (((n : ℝ) ^ 2)⁻¹) := by
          have hmul := mul_le_mul_of_nonneg_left hn
            (Real.exp_pos (-Real.sqrt (L : ℝ))).le
          calc
            2 ^ 15 *
                (Real.exp (-Real.sqrt (L : ℝ)) *
                  Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)))
                = (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                    Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by ring
            _ ≤ (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                  (((n : ℝ) ^ 2)⁻¹) :=
              mul_le_mul_of_nonneg_left hn
                (mul_nonneg (by positivity)
                  (Real.exp_pos (-Real.sqrt (L : ℝ))).le)
            _ = 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
                  (((n : ℝ) ^ 2)⁻¹) := by ring

/-- Negative-frequency Fourier coefficients satisfy the same cutoff
majorant. -/
theorem highBandEtaFourierCoeff_neg_cutoff_bound_eventually
    (L : ℕ) :
    ∀ᶠ n : ℕ in Filter.atTop,
      L ≤ n →
        ‖highBandEtaPeriodicFourierCoeff (-(n : ℤ))‖ ≤
          2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
            (((n : ℝ) ^ 2)⁻¹) := by
  have hdecay :=
    highBand_exp_neg_sqrt_nat_le_inv_sq_eventually
      (1 / 3 : ℝ) (by norm_num)
  filter_upwards [hdecay] with n hn hLn
  have hcoeff := highBandEtaPeriodicFourierCoeff_norm_le (-(n : ℤ))
  have habs : |((-(n : ℤ) : ℤ) : ℝ)| = (n : ℝ) := by
    rw [Int.cast_neg, abs_neg]
    exact abs_of_nonneg (by positivity)
  rw [habs] at hcoeff
  have hsplit := highBandEtaFourier_sqrt_split L n hLn
  have hexp :
      Real.exp (-Real.sqrt (2 * (n : ℝ))) ≤
        Real.exp (-Real.sqrt (L : ℝ)) *
          Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
    calc
      Real.exp (-Real.sqrt (2 * (n : ℝ)))
          ≤ Real.exp (-Real.sqrt (L : ℝ) -
              (1 / 3 : ℝ) * Real.sqrt (n : ℝ)) :=
            Real.exp_le_exp.mpr (by nlinarith [hsplit])
      _ = Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
            rw [← Real.exp_add]
            congr 1
            ring
  calc
    ‖highBandEtaPeriodicFourierCoeff (-(n : ℤ))‖
        ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * (n : ℝ))) := hcoeff
    _ ≤ 2 ^ 15 *
          (Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ))) :=
          mul_le_mul_of_nonneg_left hexp (by positivity)
    _ ≤ 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
          (((n : ℝ) ^ 2)⁻¹) := by
          calc
            2 ^ 15 *
                (Real.exp (-Real.sqrt (L : ℝ)) *
                  Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)))
                = (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                    Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by ring
            _ ≤ (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                  (((n : ℝ) ^ 2)⁻¹) := by
              exact mul_le_mul_of_nonneg_left hn
                (mul_nonneg (by positivity)
                  (Real.exp_pos (-Real.sqrt (L : ℝ))).le)
            _ = 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
                  (((n : ℝ) ^ 2)⁻¹) := by ring

end ThreeTen
end DirichletDivisor
