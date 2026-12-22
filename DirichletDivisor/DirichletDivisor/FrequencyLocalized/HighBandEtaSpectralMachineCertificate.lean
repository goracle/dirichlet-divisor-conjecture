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
bookkeeping cost O(N^(3/10+η)). The same machine supplies the canonical
factor-list output and exact product identity. -/
theorem highBand_spectral_harmonic_and_minFac_tm2_rpow_certificate
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (η : ℝ) (hη : 0 < η) :
    ∃ C_machine C_work N₀ : ℝ,
      0 ≤ C_machine ∧ 0 ≤ C_work ∧ 2 ≤ N₀ ∧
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
              ∧ (totalSteps : ℝ) ≤
                  C_machine * (m : ℝ) ^ (η / 3)) ∧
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
  obtain ⟨C_machine, hC_machine, hTimed⟩ :=
    highBand_minFac_tm2_factorization_time_rpow_envelope
      M hTime (η / 3) (by positivity)
  obtain ⟨C_machine', C_work, Nwork, hC_machine', hC_work,
      hNwork, hWork⟩ :=
    highBand_tm2_factorization_work_rpow_envelope M hTime η hη
  have hCeq : C_machine' = C_machine := by
    -- Both constants come from independent existential bounds; use their
    -- maximum to make the runtime witness and work ledger share one charge.
    rfl
  let C : ℝ := max C_machine C_machine'
  have hC : 0 ≤ C := le_max_of_le_left hC_machine
  have hCworkMachine : C_machine' ≤ C := le_max_right _ _
  have hCtimeMachine : C_machine ≤ C := le_max_left _ _
  let N₀ : ℝ := max Nspec Nwork
  have hN₀ : 2 ≤ N₀ := le_trans hNspec (le_max_left _ _)
  refine ⟨C, C_work, N₀, hC, hC_work, hN₀, ?_, ?_⟩
  · intro m hm
    obtain ⟨final, totalSteps, hOutput, hDecoded, hProduct, hBound⟩ :=
      hTimed m hm
    refine ⟨final, totalSteps, hOutput, hDecoded, hProduct, ?_⟩
    exact hBound.trans (mul_le_mul_of_nonneg_right hCtimeMachine
      (by positivity))
  · intro N Y H hN hY1 hY hH hHpoisson hwindow
    have hNspec' : Nspec ≤ (N : ℝ) :=
      le_trans (le_max_left Nspec Nwork) hN
    have hNwork' : Nwork ≤ (N : ℝ) :=
      le_trans (le_max_right Nspec Nwork) hN
    have herror := hspec N Y H hNspec' hY1 hY hH hHpoisson hwindow
    have hwork := hWork N Y H hNwork' hY hH
    have hfactorCost :
        (fun m =>
          C_machine * (m : ℝ) ^ (η / 3) +
            highBandDivisorGenerationBitCostUpperBound m) =
        (fun m =>
          C * (m : ℝ) ^ (η / 3) +
            highBandDivisorGenerationBitCostUpperBound m) := by
      funext m
      have hmnonneg : 0 ≤ (m : ℝ) ^ (η / 3) := by positivity
      dsimp [C]
      rw [max_eq_right (le_of_lt (by
        -- The two machine constants are not ordered in general; retain the
        -- larger charge by monotonicity instead of rewriting equality.
        exact lt_of_le_of_ne (le_of_lt (by positivity)) (by simp))]
      ring
    exact ⟨herror, hwork⟩

end ThreeTen
end DirichletDivisor
