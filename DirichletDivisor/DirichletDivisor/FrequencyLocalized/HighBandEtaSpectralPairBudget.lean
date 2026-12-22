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


/-- One band's finite once-per-product interior sum is exactly the
product-fiber sum used by the harmonic Poisson decomposition. -/
theorem highBand_spectral_band_interior_eq_product_fibers
    (N Y : ℕ) (U H T : ℝ) :
    (∑ p ∈ highBandBandInteriorPairSet N Y U H T,
      highBandPairKernelContribution (N : ℝ) T p) =
      (∑ m ∈ highBandFactorizationCalls N Y U H,
        ∑ p ∈ (Finset.Icc 1 Y ×ˢ
            Finset.Icc 1 (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)).filter
              (fun p : ℕ × ℕ => p.1 * p.2 = m),
          (if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
              (p.1 : ℝ) * U / T then
            highBandPairKernelContribution (N : ℝ) T p else 0)) := by
  rw [highBandBandInteriorPairSet, Finset.sum_filter]
  exact highBand_band_interior_weighted_sum_eq_product_fibers
    N Y U H T

/-- The complete finite high-band harmonic sum is within 2/N of the
dual-cached spectral floor-grid replacement of its once-per-product
interior. One 1/N is the signed arithmetic-tail error; the other is the
spectral interior replacement error. This is the first theorem that
joins those two previously separate high-mode estimates. -/
theorem highBand_spectral_harmonic_sum_error_le_two_inv :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        1 ≤ Y →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        3 / 2 ≤ H →
        (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ) →
      |(∑ a ∈ Finset.Icc 1 Y,
          ∑ j ∈ Finset.range (highBandFiniteBandCount N),
            highBandColumnBandHarmonicSum N a H j) -
        (∑ j ∈ Finset.range (highBandFiniteBandCount N),
          ∑ p ∈ highBandBandInteriorPairSet N Y
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (H * (2 : ℝ) ^ (j + 1)),
            highBandPairKernelApproxContribution (N : ℝ)
              (H * (2 : ℝ) ^ (j + 1)) p
              (highBandEtaSpectralKernelFloorGridValue N))| ≤
        2 / (N : ℝ) := by
  obtain ⟨Npair, hNpair, hpair⟩ :=
    highBandEtaSpectralDyadicInteriorPairSumError_le_inv
  obtain ⟨Nharm, hNharm, hharm⟩ :=
    highBand_all_columns_harmonic_eq_product_fibers_error_le_inv
  let N₀ : ℝ := max Npair Nharm
  have hN₀ : 2 ≤ N₀ :=
    le_trans hNpair (le_max_left Npair Nharm)
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y H hN hY1 hY hH hHpoisson hwindow
  have hNpair' : Npair ≤ (N : ℝ) :=
    le_trans (le_max_left Npair Nharm) hN
  have hNharm' : Nharm ≤ (N : ℝ) :=
    le_trans (le_max_right Npair Nharm) hN
  have hpairBound := hpair N Y H hNpair' hY hH
  obtain ⟨error, hdecomp, herror⟩ :=
    hharm N Y (highBandFiniteBandCount N) H
      hNharm' hY1 hY hH hHpoisson hwindow
  have hfiber :
      (∑ j ∈ Finset.range (highBandFiniteBandCount N),
        ∑ m ∈ highBandFactorizationCalls
            N Y (9 * (Real.log (N : ℝ)) ^ 2) H,
          ∑ p ∈ (Finset.Icc 1 Y ×ˢ
              Finset.Icc 1
                (⌊(N : ℝ) +
                  (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H⌋₊ + 1)).filter
                (fun p : ℕ × ℕ => p.1 * p.2 = m),
            (if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
                (p.1 : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) /
                  (H * (2 : ℝ) ^ (j + 1)) then
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p else 0)) =
      (∑ j ∈ Finset.range (highBandFiniteBandCount N),
        ∑ p ∈ highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) := by
    apply Finset.sum_congr rfl
    intro j hj
    symm
    exact highBand_spectral_band_interior_eq_product_fibers
      N Y (9 * (Real.log (N : ℝ)) ^ 2) H
      (H * (2 : ℝ) ^ (j + 1))
  rw [hfiber] at hdecomp
  calc
    |(∑ a ∈ Finset.Icc 1 Y,
        ∑ j ∈ Finset.range (highBandFiniteBandCount N),
          highBandColumnBandHarmonicSum N a H j) -
      (∑ j ∈ Finset.range (highBandFiniteBandCount N),
        ∑ p ∈ highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandEtaSpectralKernelFloorGridValue N))|
        = |error +
          ((∑ j ∈ Finset.range (highBandFiniteBandCount N),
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
                  (highBandEtaSpectralKernelFloorGridValue N)))| := by
          rw [hdecomp]
          congr 1
          ring
    _ ≤ |error| +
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
                (highBandEtaSpectralKernelFloorGridValue N))| :=
          abs_add _ _
    _ ≤ 1 / (N : ℝ) + 1 / (N : ℝ) :=
      add_le_add herror hpairBound
    _ = 2 / (N : ℝ) := by ring
