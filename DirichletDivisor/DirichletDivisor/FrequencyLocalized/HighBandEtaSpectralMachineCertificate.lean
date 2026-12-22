module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralPairBudget
public import DirichletDivisor.FrequencyLocalized.HighBandFactorizationMachineBridge

@[expose] public section

/-!
# Spectral high-band certificate with the repeated-factorization TM2

This joins the analytic once-per-product spectral replacement to the actual
repeated-minimum-factor TM2 bridge. The machine bridge supplies decoded
factorization output, product correctness, a subpower runtime envelope, and
the balanced product-window work bound. The only algorithmic premise is the
external single-call subexponential Nat.minFac bit-time contract.
-/

namespace DirichletDivisor
namespace ThreeTen

open HighBandFactorizationMachineBridge
open HighBandBinaryQuotientTM2TimedCorrectness
open HighBandBinaryQuotientTM2AccumulatorCorrectness
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2InitialInput

/-- The spectral interior approximation and the actual repeated-factorization
TM2 certificate hold on the same balanced high-band window.

In addition to the work estimate, this returns the timed TM2 output witness
and decoded canonical factor sequence for every positive input. It does not
hide the external single-call minFac subexponential premise, nor does it
assert the separate low/mid contribution. -/
theorem highBand_spectral_harmonic_and_minFac_tm2_certificate
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_machine C_bit C_tau N₀ : ℝ,
      0 ≤ C_machine ∧ 0 ≤ C_bit ∧ 0 ≤ C_tau ∧ 2 ≤ N₀ ∧
        (∀ m : ℕ, 0 < m →
          ∃ final : Turing.TM2.Cfg
              (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M)
              (QuotientLiftGlobalState M),
            ∃ totalSteps : ℕ,
              Nonempty (Turing.TM2OutputsInTime
                (highBandMinFacQuotientFinTM2 M)
                (highBandMinFacQuotientInput M m)
                (some (final.stk (factorAccumulator M))) totalSteps)
              ∧ quotientFactorAccumulatorDecode M
                  (final.stk (factorAccumulator M)) =
                    some (quotientMinFacFactorSequence m)
              ∧ (quotientMinFacFactorSequence m).prod = m
              ∧ (totalSteps : ℝ) ≤ C_machine * (m : ℝ) ^ ε) ∧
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
                C_machine * (m : ℝ) ^ ε +
                  highBandDivisorGenerationBitCostUpperBound m) ≤
            (N : ℝ) ^ (3 / 10 : ℝ) *
              (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
                ((C_machine + C_bit +
                    ((highBandFiniteBandCount N : ℝ) + 1) * C_tau) *
                  (2 * (N : ℝ)) ^ ε) := by
  obtain ⟨Nspec, hNspec, hspec⟩ :=
    highBand_spectral_harmonic_sum_error_le_two_inv
  obtain ⟨C_machine, C_bit, C_tau, hC_machine, hC_bit, hC_tau,
      Nmach, hNmach, hTimedFactorization, hWork⟩ :=
    highBand_tm2_factorization_work_eventually_balanced_log_count
      M hTime ε hε
  let N₀ : ℝ := max Nspec Nmach
  have hN₀ : 2 ≤ N₀ :=
    le_trans hNspec (le_max_left Nspec Nmach)
  refine ⟨C_machine, C_bit, C_tau, N₀,
    hC_machine, hC_bit, hC_tau, hN₀, hTimedFactorization, ?_⟩
  intro N Y H hN hY1 hY hH hHpoisson hwindow
  have hNspec' : Nspec ≤ (N : ℝ) :=
    le_trans (le_max_left Nspec Nmach) hN
  have hNmach' : Nmach ≤ (N : ℝ) :=
    le_trans (le_max_right Nspec Nmach) hN
  have herror :=
    hspec N Y H hNspec' hY1 hY hH hHpoisson hwindow
  have hwork := hWork N Y H hNmach' hY hH
  exact ⟨herror, hwork⟩


/-- Asymptotic form of the joint high-mode certificate. For every positive
slack η, the dual-cached spectral replacement has error O(1/N), while the
actual repeated-factor TM2, divisor generation, and once-per-product
bookkeeping cost O(N^(3/10+η)). The machine output witness and the work
ledger retain their separately quantified constants. -/
theorem highBand_spectral_harmonic_and_minFac_tm2_rpow_certificate
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (η : ℝ) (hη : 0 < η) :
    ∃ C_time C_machine C_work N₀ : ℝ,
      0 ≤ C_time ∧ 0 ≤ C_machine ∧ 0 ≤ C_work ∧ 2 ≤ N₀ ∧
        (∀ m : ℕ, 0 < m →
          ∃ final : Turing.TM2.Cfg
              (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M)
              (QuotientLiftGlobalState M),
            ∃ totalSteps : ℕ,
              Nonempty (Turing.TM2OutputsInTime
                (highBandMinFacQuotientFinTM2 M)
                (highBandMinFacQuotientInput M m)
                (some (final.stk (factorAccumulator M))) totalSteps)
              ∧ quotientFactorAccumulatorDecode M
                  (final.stk (factorAccumulator M)) =
                    some (quotientMinFacFactorSequence m)
              ∧ (quotientMinFacFactorSequence m).prod = m
              ∧ (totalSteps : ℝ) ≤ C_time * (m : ℝ) ^ (η / 3)) ∧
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
                C_machine * (m : ℝ) ^ (η / 3) +
                  highBandDivisorGenerationBitCostUpperBound m) ≤
            C_work * (N : ℝ) ^ (3 / 10 + η) := by
  obtain ⟨Nspec, hNspec, hspec⟩ :=
    highBand_spectral_harmonic_sum_error_le_two_inv
  obtain ⟨C_time, hC_time, hTimed⟩ :=
    highBand_minFac_tm2_factorization_time_rpow_envelope
      M hTime (η / 3) (by positivity)
  obtain ⟨C_machine, C_work, Nwork, hC_machine, hC_work,
      hNwork, hWork⟩ :=
    highBand_tm2_factorization_work_rpow_envelope M hTime η hη
  let N₀ : ℝ := max Nspec Nwork
  have hN₀ : 2 ≤ N₀ := le_trans hNspec (le_max_left _ _)
  refine ⟨C_time, C_machine, C_work, N₀,
    hC_time, hC_machine, hC_work, hN₀, hTimed, ?_⟩
  intro N Y H hN hY1 hY hH hHpoisson hwindow
  have hNspec' : Nspec ≤ (N : ℝ) :=
    le_trans (le_max_left Nspec Nwork) hN
  have hNwork' : Nwork ≤ (N : ℝ) :=
    le_trans (le_max_right Nspec Nwork) hN
  have herror := hspec N Y H hNspec' hY1 hY hH hHpoisson hwindow
  have hwork := hWork N Y H hNwork' hY hH
  exact ⟨herror, hwork⟩


/-- Balanced-window interface with the common-radius side condition
discharged internally. The only remaining scale hypotheses are the column
cutoff and lower harmonic scale; the radius estimate is supplied by
highBand_common_window_radius_lt_self at a sufficiently large threshold. -/
theorem highBand_spectral_harmonic_and_minFac_tm2_rpow_certificate_of_balanced_window
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (η : ℝ) (hη : 0 < η) :
    ∃ C_time C_machine C_work N₀ : ℝ,
      0 ≤ C_time ∧ 0 ≤ C_machine ∧ 0 ≤ C_work ∧ 2 ≤ N₀ ∧
        (∀ m : ℕ, 0 < m →
          ∃ final : Turing.TM2.Cfg
              (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M)
              (QuotientLiftGlobalState M),
            ∃ totalSteps : ℕ,
              Nonempty (Turing.TM2OutputsInTime
                (highBandMinFacQuotientFinTM2 M)
                (highBandMinFacQuotientInput M m)
                (some (final.stk (factorAccumulator M))) totalSteps)
              ∧ quotientFactorAccumulatorDecode M
                  (final.stk (factorAccumulator M)) =
                    some (quotientMinFacFactorSequence m)
              ∧ (quotientMinFacFactorSequence m).prod = m
              ∧ (totalSteps : ℝ) ≤ C_time * (m : ℝ) ^ (η / 3)) ∧
        ∀ N Y : ℕ, ∀ H : ℝ,
          N₀ ≤ (N : ℝ) →
          1 ≤ Y →
          Y ^ 30 ≤ N ^ 11 →
          (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
          3 / 2 ≤ H →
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
                C_machine * (m : ℝ) ^ (η / 3) +
                  highBandDivisorGenerationBitCostUpperBound m) ≤
            C_work * (N : ℝ) ^ (3 / 10 + η) := by
  obtain ⟨C_time, C_machine, C_work, Nbase,
      hC_time, hC_machine, hC_work, hNbase, hTimed, hWork⟩ :=
    highBand_spectral_harmonic_and_minFac_tm2_rpow_certificate
      M hTime η hη
  obtain ⟨Nwindow, hNwindow, hWindow⟩ :=
    highBand_common_window_radius_lt_self
  let N₀ : ℝ := max Nbase Nwindow
  have hN₀ : 2 ≤ N₀ :=
    le_trans hNbase (le_max_left Nbase Nwindow)
  refine ⟨C_time, C_machine, C_work, N₀,
    hC_time, hC_machine, hC_work, hN₀, hTimed, ?_⟩
  intro N Y H hN hY1 hY hH hHpoisson
  have hNbase' : Nbase ≤ (N : ℝ) :=
    le_trans (le_max_left Nbase Nwindow) hN
  have hNwindow' : Nwindow ≤ (N : ℝ) :=
    le_trans (le_max_right Nbase Nwindow) hN
  have hwindow := hWindow N Y H hNwindow' hY hH
  exact hWork N Y H hNbase' hY1 hY hH hHpoisson hwindow


/-- Fully balanced high-band interface. The lower harmonic scale
H ≥ N^(1/15) itself implies the Poisson requirement H ≥ 3/2 once N
is above the fixed threshold (3/2)^15, so callers need not supply a
separate scale hypothesis. The common-window radius is also discharged
internally as in the preceding wrapper. -/
theorem highBand_spectral_harmonic_and_minFac_tm2_rpow_certificate_of_balanced_window_and_scale
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (η : ℝ) (hη : 0 < η) :
    ∃ C_time C_machine C_work N₀ : ℝ,
      0 ≤ C_time ∧ 0 ≤ C_machine ∧ 0 ≤ C_work ∧ 2 ≤ N₀ ∧
        (∀ m : ℕ, 0 < m →
          ∃ final : Turing.TM2.Cfg
              (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M)
              (QuotientLiftGlobalState M),
            ∃ totalSteps : ℕ,
              Nonempty (Turing.TM2OutputsInTime
                (highBandMinFacQuotientFinTM2 M)
                (highBandMinFacQuotientInput M m)
                (some (final.stk (factorAccumulator M))) totalSteps)
              ∧ quotientFactorAccumulatorDecode M
                  (final.stk (factorAccumulator M)) =
                    some (quotientMinFacFactorSequence m)
              ∧ (quotientMinFacFactorSequence m).prod = m
              ∧ (totalSteps : ℝ) ≤ C_time * (m : ℝ) ^ (η / 3)) ∧
        ∀ N Y : ℕ, ∀ H : ℝ,
          N₀ ≤ (N : ℝ) →
          1 ≤ Y →
          Y ^ 30 ≤ N ^ 11 →
          (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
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
                C_machine * (m : ℝ) ^ (η / 3) +
                  highBandDivisorGenerationBitCostUpperBound m) ≤
            C_work * (N : ℝ) ^ (3 / 10 + η) := by
  obtain ⟨C_time, C_machine, C_work, Nbase,
      hC_time, hC_machine, hC_work, hNbase, hTimed, hWork⟩ :=
    highBand_spectral_harmonic_and_minFac_tm2_rpow_certificate_of_balanced_window
      M hTime η hη
  let N₀ : ℝ := max Nbase ((3 / 2 : ℝ) ^ 15)
  have hN₀ : 2 ≤ N₀ := by
    dsimp [N₀]
    exact le_trans (by norm_num : (2 : ℝ) ≤ (3 / 2 : ℝ) ^ 15)
      (le_max_right Nbase ((3 / 2 : ℝ) ^ 15))
  refine ⟨C_time, C_machine, C_work, N₀,
    hC_time, hC_machine, hC_work, hN₀, hTimed, ?_⟩
  intro N Y H hN hY1 hY hH
  have hNbase' : Nbase ≤ (N : ℝ) :=
    le_trans (le_max_left Nbase ((3 / 2 : ℝ) ^ 15)) hN
  have hNlarge : (3 / 2 : ℝ) ^ 15 ≤ (N : ℝ) :=
    le_trans (le_max_right Nbase ((3 / 2 : ℝ) ^ 15)) hN
  have hroot0 :
      ((3 / 2 : ℝ) ^ 15) ^ (1 / 15 : ℝ) ≤
        (N : ℝ) ^ (1 / 15 : ℝ) :=
    Real.rpow_le_rpow (by positivity) hNlarge (by norm_num)
  have hrootEq :
      ((3 / 2 : ℝ) ^ 15) ^ (1 / 15 : ℝ) = (3 / 2 : ℝ) := by
    rw [← Real.rpow_natCast (3 / 2 : ℝ) 15,
      ← Real.rpow_mul (by norm_num : 0 ≤ (3 / 2 : ℝ))]
    norm_num
  have hscale : (3 / 2 : ℝ) ≤ (N : ℝ) ^ (1 / 15 : ℝ) := by
    rw [← hrootEq]
    exact hroot0
  have hHpoisson : (3 / 2 : ℝ) ≤ H := le_trans hscale hH
  exact hWork N Y H hNbase' hY1 hY hH hHpoisson


/-- Restricted high-column version of the asymptotic spectral/TM2
certificate. The analytic error is now on columns A ≤ a ≤ Y, while the
factorization work remains charged to the common once-per-product window.
This is the machine-backed large-column half of the exact small/large
column split; it does not evaluate the omitted small columns. -/
theorem highBand_restricted_spectral_harmonic_and_minFac_tm2_rpow_certificate
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (η : ℝ) (hη : 0 < η) :
    ∃ C_time C_machine C_work N₀ : ℝ,
      0 ≤ C_time ∧ 0 ≤ C_machine ∧ 0 ≤ C_work ∧ 2 ≤ N₀ ∧
        (∀ m : ℕ, 0 < m →
          ∃ final : Turing.TM2.Cfg
              (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M)
              (QuotientLiftGlobalState M),
            ∃ totalSteps : ℕ,
              Nonempty (Turing.TM2OutputsInTime
                (highBandMinFacQuotientFinTM2 M)
                (highBandMinFacQuotientInput M m)
                (some (final.stk (factorAccumulator M))) totalSteps)
              ∧ quotientFactorAccumulatorDecode M
                  (final.stk (factorAccumulator M)) =
                    some (quotientMinFacFactorSequence m)
              ∧ (quotientMinFacFactorSequence m).prod = m
              ∧ (totalSteps : ℝ) ≤ C_time * (m : ℝ) ^ (η / 3)) ∧
        ∀ N Y A : ℕ, ∀ H : ℝ,
          N₀ ≤ (N : ℝ) →
          1 ≤ Y →
          Y ^ 30 ≤ N ^ 11 →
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
            2 / (N : ℝ) ∧
          highBandFactorizationWork N Y (highBandFiniteBandCount N)
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (fun m =>
                C_machine * (m : ℝ) ^ (η / 3) +
                  highBandDivisorGenerationBitCostUpperBound m) ≤
            C_work * (N : ℝ) ^ (3 / 10 + η) := by
  obtain ⟨Nspec, hNspec, hspec⟩ :=
    highBand_restricted_spectral_harmonic_sum_error_le_two_inv
  obtain ⟨C_time, hC_time, hTimed⟩ :=
    highBand_minFac_tm2_factorization_time_rpow_envelope
      M hTime (η / 3) (by positivity)
  obtain ⟨C_machine, C_work, Nwork, hC_machine, hC_work,
      hNwork, hWork⟩ :=
    highBand_tm2_factorization_work_rpow_envelope M hTime η hη
  let N₀ : ℝ := max Nspec Nwork
  have hN₀ : 2 ≤ N₀ := le_trans hNspec (le_max_left _ _)
  refine ⟨C_time, C_machine, C_work, N₀,
    hC_time, hC_machine, hC_work, hN₀, hTimed, ?_⟩
  intro N Y A H hN hY1 hY hA hAY hH hHpoisson hwindow
  have hNspec' : Nspec ≤ (N : ℝ) :=
    le_trans (le_max_left Nspec Nwork) hN
  have hNwork' : Nwork ≤ (N : ℝ) :=
    le_trans (le_max_right Nspec Nwork) hN
  have herror :=
    hspec N Y A H hNspec' hY1 hY hA hAY hH hHpoisson hwindow
  have hwork := hWork N Y H hNwork' hY hH
  exact ⟨herror, hwork⟩



/-- Full-column split certificate with the actual TM2 factorization ledger.
The all-column harmonic contribution is decomposed into the exact small
column remainder, the dual-cached spectral approximation on columns
A ≤ a ≤ Y, and an error bounded by 2/N. The same theorem supplies the
subpower-time repeated-factorization witness and the balanced
N^(3/10+η) once-per-product work bound. The small-column term is retained
explicitly; no Bernoulli or transition estimate is silently assumed. -/
theorem highBand_split_spectral_harmonic_and_minFac_tm2_rpow_certificate
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (η : ℝ) (hη : 0 < η) :
    ∃ C_time C_machine C_work N₀ : ℝ,
      0 ≤ C_time ∧ 0 ≤ C_machine ∧ 0 ≤ C_work ∧ 2 ≤ N₀ ∧
        (∀ m : ℕ, 0 < m →
          ∃ final : Turing.TM2.Cfg
              (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M)
              (QuotientLiftGlobalState M),
            ∃ totalSteps : ℕ,
              Nonempty (Turing.TM2OutputsInTime
                (highBandMinFacQuotientFinTM2 M)
                (highBandMinFacQuotientInput M m)
                (some (final.stk (factorAccumulator M))) totalSteps)
              ∧ quotientFactorAccumulatorDecode M
                  (final.stk (factorAccumulator M)) =
                    some (quotientMinFacFactorSequence m)
              ∧ (quotientMinFacFactorSequence m).prod = m
              ∧ (totalSteps : ℝ) ≤ C_time * (m : ℝ) ^ (η / 3)) ∧
        ∀ N Y A : ℕ, ∀ H : ℝ,
          N₀ ≤ (N : ℝ) →
          1 ≤ Y →
          Y ^ 30 ≤ N ^ 11 →
          1 ≤ A → A ≤ Y →
          (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
          3 / 2 ≤ H →
          (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ) →
          ∃ error : ℝ,
            (∑ a ∈ Finset.Icc 1 Y,
                ∑ j ∈ Finset.range (highBandFiniteBandCount N),
                  highBandColumnBandHarmonicSum N a H j) =
              (∑ a ∈ Finset.Icc 1 (A - 1),
                  ∑ j ∈ Finset.range (highBandFiniteBandCount N),
                    highBandColumnBandHarmonicSum N a H j) +
              (∑ j ∈ Finset.range (highBandFiniteBandCount N),
                  ∑ p ∈ (highBandBandInteriorPairSet N Y
                      (9 * (Real.log (N : ℝ)) ^ 2) H
                      (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
                    highBandPairKernelApproxContribution (N : ℝ)
                      (H * (2 : ℝ) ^ (j + 1)) p
                      (highBandEtaSpectralKernelFloorGridValue N)) + error
            ∧ |error| ≤ 2 / (N : ℝ)
            ∧ highBandFactorizationWork N Y (highBandFiniteBandCount N)
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (fun m =>
                  C_machine * (m : ℝ) ^ (η / 3) +
                    highBandDivisorGenerationBitCostUpperBound m) ≤
              C_work * (N : ℝ) ^ (3 / 10 + η) := by
  obtain ⟨C_time, C_machine, C_work, N₀,
      hC_time, hC_machine, hC_work, hN₀, hTimed, hRestricted⟩ :=
    highBand_restricted_spectral_harmonic_and_minFac_tm2_rpow_certificate
      M hTime η hη
  obtain ⟨Nsplit, hNsplit, hSplit⟩ :=
    highBand_all_columns_split_small_plus_spectral_error_le_two_inv
  let N₁ : ℝ := max N₀ Nsplit
  have hN₁ : 2 ≤ N₁ :=
    le_trans hN₀ (le_max_left N₀ Nsplit)
  refine ⟨C_time, C_machine, C_work, N₁,
    hC_time, hC_machine, hC_work, hN₁, hTimed, ?_⟩
  intro N Y A H hN hY1 hY hA hAY hH hHpoisson hwindow
  have hN₀' : N₀ ≤ (N : ℝ) := le_trans (le_max_left N₀ Nsplit) hN
  have hNsplit' : Nsplit ≤ (N : ℝ) := le_trans (le_max_right N₀ Nsplit) hN
  obtain ⟨error, hdecomp, herror⟩ :=
    hSplit N Y A H hNsplit' hY1 hY hA hAY hH hHpoisson hwindow
  have hRestricted' :=
    hRestricted N Y A H hN₀' hY1 hY hA hAY hH hHpoisson hwindow
  exact ⟨error, hdecomp, herror, hRestricted'.2⟩


/-- Balanced-window-and-scale version of the full-column split certificate.
The lower scale H ≥ N^(1/15) implies H ≥ 3/2 above a fixed threshold,
and the common-window radius estimate is also derived internally for all
sufficiently large N. Thus the caller receives the exact small/large column
decomposition, the 2/N spectral error, and the same TM2 factorization/work
witness without separate Poisson-scale or common-window side conditions. -/
theorem highBand_split_spectral_harmonic_and_minFac_tm2_rpow_certificate_of_balanced_window_and_scale
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (η : ℝ) (hη : 0 < η) :
    ∃ C_time C_machine C_work N₀ : ℝ,
      0 ≤ C_time ∧ 0 ≤ C_machine ∧ 0 ≤ C_work ∧ 2 ≤ N₀ ∧
        (∀ m : ℕ, 0 < m →
          ∃ final : Turing.TM2.Cfg
              (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M)
              (QuotientLiftGlobalState M),
            ∃ totalSteps : ℕ,
              Nonempty (Turing.TM2OutputsInTime
                (highBandMinFacQuotientFinTM2 M)
                (highBandMinFacQuotientInput M m)
                (some (final.stk (factorAccumulator M))) totalSteps)
              ∧ quotientFactorAccumulatorDecode M
                  (final.stk (factorAccumulator M)) =
                    some (quotientMinFacFactorSequence m)
              ∧ (quotientMinFacFactorSequence m).prod = m
              ∧ (totalSteps : ℝ) ≤ C_time * (m : ℝ) ^ (η / 3)) ∧
        ∀ N Y A : ℕ, ∀ H : ℝ,
          N₀ ≤ (N : ℝ) →
          1 ≤ Y →
          Y ^ 30 ≤ N ^ 11 →
          1 ≤ A → A ≤ Y →
          (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
          ∃ error : ℝ,
            (∑ a ∈ Finset.Icc 1 Y,
                ∑ j ∈ Finset.range (highBandFiniteBandCount N),
                  highBandColumnBandHarmonicSum N a H j) =
              (∑ a ∈ Finset.Icc 1 (A - 1),
                  ∑ j ∈ Finset.range (highBandFiniteBandCount N),
                    highBandColumnBandHarmonicSum N a H j) +
              (∑ j ∈ Finset.range (highBandFiniteBandCount N),
                  ∑ p ∈ (highBandBandInteriorPairSet N Y
                      (9 * (Real.log (N : ℝ)) ^ 2) H
                      (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
                    highBandPairKernelApproxContribution (N : ℝ)
                      (H * (2 : ℝ) ^ (j + 1)) p
                      (highBandEtaSpectralKernelFloorGridValue N)) + error
            ∧ |error| ≤ 2 / (N : ℝ)
            ∧ highBandFactorizationWork N Y (highBandFiniteBandCount N)
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (fun m =>
                  C_machine * (m : ℝ) ^ (η / 3) +
                    highBandDivisorGenerationBitCostUpperBound m) ≤
              C_work * (N : ℝ) ^ (3 / 10 + η) := by
  obtain ⟨C_time, C_machine, C_work, Nbase,
      hC_time, hC_machine, hC_work, hNbase, hTimed, hSplit⟩ :=
    highBand_split_spectral_harmonic_and_minFac_tm2_rpow_certificate
      M hTime η hη
  obtain ⟨Nwindow, hNwindow, hwindow⟩ :=
    highBand_common_window_radius_lt_self
  let N₀ : ℝ := max Nbase (max Nwindow ((3 / 2 : ℝ) ^ 15))
  have hN₀ : 2 ≤ N₀ := by
    dsimp [N₀]
    exact le_trans hNbase (le_max_left Nbase _)
  refine ⟨C_time, C_machine, C_work, N₀,
    hC_time, hC_machine, hC_work, hN₀, hTimed, ?_⟩
  intro N Y A H hN hY1 hY hA hAY hH
  have hNbase' : Nbase ≤ (N : ℝ) :=
    le_trans (le_max_left Nbase _) hN
  have hNwindow' : Nwindow ≤ (N : ℝ) :=
    le_trans (le_max_left Nwindow ((3 / 2 : ℝ) ^ 15))
      (le_trans (le_max_right Nbase _) hN)
  have hNlarge : (3 / 2 : ℝ) ^ 15 ≤ (N : ℝ) :=
    le_trans (le_max_right Nwindow ((3 / 2 : ℝ) ^ 15))
      (le_trans (le_max_right Nbase _) hN)
  have hwindowN := hwindow N Y H hNwindow' hY hH
  have hroot0 :
      ((3 / 2 : ℝ) ^ 15) ^ (1 / 15 : ℝ) ≤
        (N : ℝ) ^ (1 / 15 : ℝ) :=
    Real.rpow_le_rpow (by positivity) hNlarge (by norm_num)
  have hrootEq :
      ((3 / 2 : ℝ) ^ 15) ^ (1 / 15 : ℝ) = (3 / 2 : ℝ) := by
    rw [← Real.rpow_natCast (3 / 2 : ℝ) 15,
      ← Real.rpow_mul (by norm_num : 0 ≤ (3 / 2 : ℝ))]
    norm_num
  have hscale : (3 / 2 : ℝ) ≤ (N : ℝ) ^ (1 / 15 : ℝ) := by
    rw [← hrootEq]
    exact hroot0
  have hHpoisson : (3 / 2 : ℝ) ≤ H := le_trans hscale hH
  exact hSplit N Y A H hNbase' hY1 hY hA hAY hH hHpoisson hwindowN


end ThreeTen
end DirichletDivisor
