module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralPairBudget
public import DirichletDivisor.FrequencyLocalized.HighBandMachineContract

@[expose] public section

/-!
# Spectral high-band certificate with the minFac machine interface

This joins the analytic once-per-product spectral replacement to the
existing factorization-work theorem for a fixed finite-alphabet TM2 computing
Nat.minFac. The only algorithmic hypothesis is the explicit subexponential
bit-time contract on that machine; the divisor-function envelope and the
repeated-extraction cost envelope are supplied by the existing arithmetic
ledger.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The spectral interior approximation and the minFac-machine
factorization-work bound hold on the same balanced high-band window.

The factorization cost is the existing repeated-minFac/quotient plus
divisor-generation upper bound. The theorem does not hide the machine's
subexponential bit-time premise, nor does it assert the separate low/mid
contribution. -/
theorem highBand_spectral_harmonic_and_minFac_machine_certificate
    (M : HighBandMinFacMachine)
    (hM : HighBandMinFacSubexponential M)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∃ C_iter C_log C_bit C_tau C_F : ℝ,
        0 ≤ C_iter ∧ 0 ≤ C_log ∧ 0 ≤ C_bit ∧
        0 ≤ C_tau ∧ 0 ≤ C_F ∧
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
            2 / (N : ℝ) ∧
          highBandFactorizationWork N Y (highBandFiniteBandCount N)
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (fun m =>
                highBandRepeatedMinFacAndQuotientCostUpperBound m
                  (highBandEncodedMinFacTime M.machine.time) +
                  highBandDivisorGenerationBitCostUpperBound m) ≤
            (N : ℝ) ^ (3 / 10 : ℝ) *
              (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
                ((C_iter * (C_F + C_log) + C_bit) *
                    (2 * (N : ℝ)) ^ ε +
                  (3 / Real.log 2 * Real.log (N : ℝ)) *
                    (C_tau * (2 * (N : ℝ)) ^ ε)) := by
  obtain ⟨Nspec, hNspec, hspec⟩ :=
    highBand_spectral_harmonic_sum_error_le_two_inv
  obtain ⟨Nmach, hNmach, C_iter, C_log, C_bit, C_tau, C_F,
      hCiter, hClog, hCbit, hCtau, hCF, hmachine⟩ :=
    highBand_minFac_machine_factorization_work M hM ε hε
  let N₀ : ℝ := max Nspec Nmach
  have hN₀ : 2 ≤ N₀ :=
    le_trans hNspec (le_max_left Nspec Nmach)
  refine ⟨N₀, hN₀, C_iter, C_log, C_bit, C_tau, C_F,
    hCiter, hClog, hCbit, hCtau, hCF, ?_⟩
  intro N Y H hN hY1 hY hH hHpoisson hwindow
  have hNspec' : Nspec ≤ (N : ℝ) :=
    le_trans (le_max_left Nspec Nmach) hN
  have hNmach' : Nmach ≤ (N : ℝ) :=
    le_trans (le_max_right Nspec Nmach) hN
  have herror :=
    hspec N Y H hNspec' hY1 hY hH hHpoisson hwindow
  have hwork :=
    hmachine N Y H hNmach' hY hH
  exact ⟨herror, hwork⟩

end ThreeTen
end DirichletDivisor
