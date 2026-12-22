module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralFloorGrid
public import DirichletDivisor.FrequencyLocalized.HighBandWindowCost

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



/-- The lower-column-restricted once-per-product interior replacement has
an eventual 1/N error bound.  This is the cutoff-compatible counterpart of
the unrestricted dyadic pair budget. -/
theorem highBandEtaSpectralDyadicInteriorPairSumError_le_inv_of_column_lower_bound
    :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y A : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        |(∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ (highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p) -
          (∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ (highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
              highBandPairKernelApproxContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p
                (highBandEtaSpectralKernelFloorGridValue N))| ≤
          1 / (N : ℝ) := by
  obtain ⟨C, Nerr, hC, hNerr, herr⟩ :=
    highBandEtaSpectralDyadicInteriorPairSumError_le_inv_sq_of_column_lower_bound
  let N₀ : ℝ := max Nerr (max C 2)
  have hN₀ : 2 ≤ N₀ := le_trans (le_max_right _ _) (le_max_right _ _)
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y A H hN hY hH
  have hNerr' : Nerr ≤ (N : ℝ) :=
    le_trans (le_max_left Nerr (max C 2)) hN
  have hCmax : max C 2 ≤ (N : ℝ) :=
    le_trans (le_max_right Nerr (max C 2)) hN
  have hCN : C ≤ (N : ℝ) :=
    le_trans (le_max_left C 2) hCmax
  have hNpos : 0 < (N : ℝ) :=
    lt_of_lt_of_le (by norm_num) (le_trans hN₀ hN)
  have herror := herr N Y A H hNerr' hY hH
  have hratio :
      C / (N : ℝ) ^ 2 ≤ (N : ℝ) / (N : ℝ) ^ 2 :=
    div_le_div_of_nonneg_right hCN (sq_nonneg (N : ℝ))
  have hcancel :
      (N : ℝ) / (N : ℝ) ^ 2 = 1 / (N : ℝ) := by
    field_simp
  exact herror.trans (hratio.trans (le_of_eq hcancel))

end ThreeTen
end DirichletDivisor


namespace DirichletDivisor
namespace ThreeTen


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
    highBandEtaSpectralDyadicInteriorPairSumError_le_inv_of_column_lower_bound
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
  have hpairBound := hpair N Y A H hNpair' hY hH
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
          abs_add_le error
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
                    (highBandEtaSpectralKernelFloorGridValue N)))
    _ ≤ 1 / (N : ℝ) + 1 / (N : ℝ) :=
      add_le_add herror hpairBound
    _ = 2 / (N : ℝ) := by ring


/-- Joint high-mode certificate: the harmonic-to-spectral replacement has
error at most 2/N, while the deterministic once-per-product factorization
and divisor-fiber work is bounded by the existing balanced-window ledger.
This packages the analytic and arithmetic obligations over the same call
set, so a downstream total-cost theorem cannot silently use different
windows for approximation and factorization. -/
theorem highBand_spectral_harmonic_and_factorization_certificate
    (factorCost : ℕ → ℝ) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y : ℕ, ∀ H F D : ℝ,
        N₀ ≤ (N : ℝ) →
        1 ≤ Y →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        3 / 2 ≤ H →
        (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ) →
        0 ≤ F →
        0 ≤ D →
        (∀ m ∈ highBandFactorizationCalls
            N Y (9 * (Real.log (N : ℝ)) ^ 2) H, factorCost m ≤ F) →
        (∀ m ∈ highBandFactorizationCalls
            N Y (9 * (Real.log (N : ℝ)) ^ 2) H,
          (dYX Y
            (⌊(N : ℝ) + (Y : ℝ) *
              (9 * (Real.log (N : ℝ)) ^ 2) / H⌋₊ + 1) m : ℝ) ≤ D) →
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
          2 / (N : ℝ) ∧
        highBandFactorizationWork N Y (highBandFiniteBandCount N)
            (9 * (Real.log (N : ℝ)) ^ 2) H factorCost ≤
          (N : ℝ) ^ (3 / 10 : ℝ) *
            (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
              (F + ((highBandFiniteBandCount N : ℝ) + 1) * D) := by
  obtain ⟨Nerr, hNerr, herr⟩ :=
    highBand_spectral_harmonic_sum_error_le_two_inv
  let N₀ : ℝ := max Nerr 2
  have hN₀ : 2 ≤ N₀ := le_max_right Nerr 2
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y H F D hN hY1 hY hH hHpoisson hwindow hFnonneg hDnonneg hF hD
  have hNerr' : Nerr ≤ (N : ℝ) :=
    le_trans (le_max_left Nerr 2) hN
  have hNreal : (2 : ℝ) ≤ (N : ℝ) :=
    le_trans hN₀ hN
  have hNnat : 2 ≤ N := by exact_mod_cast hNreal
  have herror := herr N Y H hNerr' hY1 hY hH hHpoisson hwindow
  have hwork :=
    highBand_factorization_work_le_balanced
      N Y (highBandFiniteBandCount N) H F D factorCost
      hNnat hY hH hFnonneg hF hD hDnonneg
  exact ⟨herror, hwork⟩


/-- The high-column harmonic sum is within 2/N of the once-per-product
spectral floor-grid replacement. The two contributions are now cutoff
compatible: the signed arithmetic tail is bounded by 1/N on columns
a ≥ A, and the spectral replacement is bounded by 1/N on the same
filtered pair set. -/
theorem highBand_restricted_spectral_harmonic_sum_error_le_two_inv :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y A : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        1 ≤ Y → Y ^ 30 ≤ N ^ 11 →
        1 ≤ A → A ≤ Y →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        3 / 2 ≤ H →
        (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ) →
      |(∑ a ∈ Finset.Icc A Y,
          ∑ j ∈ Finset.range (highBandFiniteBandCount N),
            highBandColumnBandHarmonicSum N a H j) -
        (∑ j ∈ Finset.range (highBandFiniteBandCount N),
          ∑ p ∈ (highBandBandInteriorPairSet N Y
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
            highBandPairKernelApproxContribution (N : ℝ)
              (H * (2 : ℝ) ^ (j + 1)) p
              (highBandEtaSpectralKernelFloorGridValue N))| ≤
        2 / (N : ℝ) := by
  obtain ⟨Npair, hNpair, hpair⟩ :=
    highBandEtaSpectralDyadicInteriorPairSumError_le_inv_of_column_lower_bound
  obtain ⟨Nharm, hNharm, hharm⟩ :=
    highBand_restricted_columns_harmonic_eq_pair_sum_error_le_inv
  let N₀ : ℝ := max Npair Nharm
  have hN₀ : 2 ≤ N₀ :=
    le_trans hNpair (le_max_left Npair Nharm)
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y A H hN hY1 hY hA hAY hH hHpoisson hwindow
  have hNpair' : Npair ≤ (N : ℝ) :=
    le_trans (le_max_left Npair Nharm) hN
  have hNharm' : Nharm ≤ (N : ℝ) :=
    le_trans (le_max_right Npair Nharm) hN
  have hpairBound := hpair N Y A H hNpair' hY hH
  obtain ⟨error, hdecomp, herror⟩ :=
    hharm N Y A (highBandFiniteBandCount N) H
      hNharm' hY1 hY hA hAY hH hHpoisson hwindow
  calc
    |(∑ a ∈ Finset.Icc A Y,
        ∑ j ∈ Finset.range (highBandFiniteBandCount N),
          highBandColumnBandHarmonicSum N a H j) -
      (∑ j ∈ Finset.range (highBandFiniteBandCount N),
        ∑ p ∈ (highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandEtaSpectralKernelFloorGridValue N))|
        = |error +
          ((∑ j ∈ Finset.range (highBandFiniteBandCount N),
              ∑ p ∈ (highBandBandInteriorPairSet N Y
                  (9 * (Real.log (N : ℝ)) ^ 2) H
                  (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
                highBandPairKernelContribution (N : ℝ)
                  (H * (2 : ℝ) ^ (j + 1)) p) -
            (∑ j ∈ Finset.range (highBandFiniteBandCount N),
              ∑ p ∈ (highBandBandInteriorPairSet N Y
                  (9 * (Real.log (N : ℝ)) ^ 2) H
                  (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
                highBandPairKernelApproxContribution (N : ℝ)
                  (H * (2 : ℝ) ^ (j + 1)) p
                  (highBandEtaSpectralKernelFloorGridValue N)))| := by
          rw [hdecomp]
          congr 1
          ring
    _ ≤ |error| +
        |(∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ (highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p) -
          (∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ (highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
              highBandPairKernelApproxContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p
                (highBandEtaSpectralKernelFloorGridValue N))| :=
          abs_add_le error _
    _ ≤ 1 / (N : ℝ) + 1 / (N : ℝ) :=
      add_le_add herror hpairBound
    _ = 2 / (N : ℝ) := by ring


/-- Exact small/large column reconciliation with the high-column spectral
replacement. The columns below X₀ remain as an explicit small-column term;
the complementary columns are replaced by the once-per-product spectral
floor grid with an error bounded by 2/N. This is the handoff interface to
the separate Bernoulli/small-column evaluator, with no transition term
silently discarded. -/
theorem highBand_all_columns_split_small_plus_spectral_error_le_two_inv :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y X₀ : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        1 ≤ Y → Y ^ 30 ≤ N ^ 11 →
        1 ≤ X₀ → X₀ ≤ Y →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        3 / 2 ≤ H →
        (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ) →
      ∃ error : ℝ,
        (∑ a ∈ Finset.Icc 1 Y,
          ∑ j ∈ Finset.range (highBandFiniteBandCount N),
            highBandColumnBandHarmonicSum N a H j) =
        (∑ a ∈ Finset.Icc 1 (X₀ - 1),
          ∑ j ∈ Finset.range (highBandFiniteBandCount N),
            highBandColumnBandHarmonicSum N a H j) +
        (∑ j ∈ Finset.range (highBandFiniteBandCount N),
          ∑ p ∈ (highBandBandInteriorPairSet N Y
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (H * (2 : ℝ) ^ (j + 1))).filter (fun p => X₀ ≤ p.1),
            highBandPairKernelApproxContribution (N : ℝ)
              (H * (2 : ℝ) ^ (j + 1)) p
              (highBandEtaSpectralKernelFloorGridValue N)) + error ∧
        |error| ≤ 2 / (N : ℝ) := by
  obtain ⟨N₀, hN₀, hrestricted⟩ :=
    highBand_restricted_spectral_harmonic_sum_error_le_two_inv
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y X₀ H hN hY1 hY hX hXY hH hHpoisson hwindow
  have hrestrictedBound :=
    hrestricted N Y X₀ H hN hY1 hY hX hXY hH hHpoisson hwindow
  let small :=
    ∑ a ∈ Finset.Icc 1 (X₀ - 1),
      ∑ j ∈ Finset.range (highBandFiniteBandCount N),
        highBandColumnBandHarmonicSum N a H j
  let large :=
    ∑ a ∈ Finset.Icc X₀ Y,
      ∑ j ∈ Finset.range (highBandFiniteBandCount N),
        highBandColumnBandHarmonicSum N a H j
  let spectral :=
    ∑ j ∈ Finset.range (highBandFiniteBandCount N),
      ∑ p ∈ (highBandBandInteriorPairSet N Y
          (9 * (Real.log (N : ℝ)) ^ 2) H
          (H * (2 : ℝ) ^ (j + 1))).filter (fun p => X₀ ≤ p.1),
        highBandPairKernelApproxContribution (N : ℝ)
          (H * (2 : ℝ) ^ (j + 1)) p
          (highBandEtaSpectralKernelFloorGridValue N)
  let error := large - spectral
  have hlarge : large = spectral + error := by
    dsimp [error]
    ring
  refine ⟨error, ?_, ?_⟩
  · rw [highBand_all_columns_harmonic_sum_split
      N X₀ Y (highBandFiniteBandCount N) H hX hXY]
    change small + large = small + spectral + error
    rw [hlarge]
    simp [small]
  · simpa [error, large, spectral] using hrestrictedBound

end ThreeTen
end DirichletDivisor
