module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralFloorGrid

@[expose] public section

/-!
# Spectral high-band interior error budget

The dual-cached eta spectral floor-grid evaluator replaces the legacy
trapezoid in the once-per-product dyadic interior sum.  Its already-proved
O(N^-2) estimate is stronger than the high-band ledger's required 1/N
interior error budget.  This module closes that precision interface without
reopening the evaluator or its analytic estimates.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The dual-cached spectral floor-grid replacement of the complete
once-per-product dyadic interior sum has error at most 1/N for all
sufficiently large N.  This is the precision-budget form needed by the
high-band interior/tail assembly. -/
theorem highBandEtaSpectralDyadicInteriorPairSumError_le_inv :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        |(∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1)),
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p) -
          (∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1)),
              highBandPairKernelApproxContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p
                (highBandEtaSpectralKernelFloorGridValue N))| ≤
          1 / (N : ℝ) := by
  obtain ⟨C, Nerr, hC, hNerr, herr⟩ :=
    highBandEtaSpectralDyadicInteriorPairSumError_le_inv_sq
  let N₀ : ℝ := max Nerr (max C 2)
  have hN₀ : 2 ≤ N₀ := le_trans (le_max_right _ _) (le_max_right _ _)
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y H hN hY hH
  have hNerr' : Nerr ≤ (N : ℝ) :=
    le_trans (le_max_left Nerr (max C 2)) hN
  have hCmax : max C 2 ≤ (N : ℝ) :=
    le_trans (le_max_right Nerr (max C 2)) hN
  have hCN : C ≤ (N : ℝ) :=
    le_trans (le_max_left C 2) hCmax
  have hNpos : 0 < (N : ℝ) :=
    lt_of_lt_of_le (by norm_num) (le_trans hN₀ hN)
  have herror := herr N Y H hNerr' hY hH
  have hratio :
      C / (N : ℝ) ^ 2 ≤ (N : ℝ) / (N : ℝ) ^ 2 :=
    div_le_div_of_nonneg_right hCN (sq_nonneg (N : ℝ))
  have hcancel :
      (N : ℝ) / (N : ℝ) ^ 2 = 1 / (N : ℝ) := by
    field_simp
  exact herror.trans (hratio.trans (le_of_eq hcancel))

end ThreeTen
end DirichletDivisor
