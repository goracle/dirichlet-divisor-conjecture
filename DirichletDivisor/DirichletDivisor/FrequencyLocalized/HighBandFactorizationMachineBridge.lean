module

public import DirichletDivisor.FrequencyLocalized.HighBandMachineContract
public import DirichletDivisor.FrequencyLocalized.HighBandWindowCost
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2TimedCorrectness

@[expose] public section

/-!
# The completed factoring machine inside the high-band product window

The repeated-extraction TM2 now has a genuine timed-output theorem: from the
public binary input it halts with the canonical prime-factor list, whose
product is the input.  This file feeds that whole-machine time envelope
directly into the once-per-product high-band ledger.

This is intentionally a conditional bridge.  The only machine hypothesis is
the external single-call subexponential Nat.minFac contract, represented by
HighBandMinFacMachine and HighBandSubexponentialBitTime.  The external
36k-line proof is not copied or silently imported here.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandFactorizationMachineBridge

open HighBandBinaryQuotientTM2TimedCorrectness
open HighBandBinaryQuotientTM2AccumulatorCorrectness
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2InitialInput

/-- The repeated-factorization TM2 has a subpower time envelope as a
genuine output machine, with the canonical prime-factor list on its output
stack and product exactly equal to the input.  We use epsilon/2 in the
underlying theorem because its round-count induction costs a second
subpower factor. -/
theorem highBand_minFac_tm2_factorization_time_rpow_envelope
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_machine : ℝ, 0 ≤ C_machine ∧
      ∀ m : ℕ, 0 < m →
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
            ∧ (totalSteps : ℝ) ≤ C_machine * (m : ℝ) ^ ε := by
  have hhalf : 0 < ε / 2 := by positivity
  obtain ⟨C_machine, hC_machine, hFactorization⟩ :=
    HighBandBinaryQuotientTM2TimedCorrectness.quotientInitialFactorization_TM2OutputsInTime
      M hTime (ε / 2) hhalf
  refine ⟨C_machine, hC_machine, ?_⟩
  intro m hm
  obtain ⟨final, totalSteps, hOutput, hDecoded, hProduct, hBound⟩ :=
    hFactorization m hm
  refine ⟨final, totalSteps, hOutput, hDecoded, hProduct, ?_⟩
  have hExponent : (2 : ℝ) * (ε / 2) = ε := by ring
  simpa only [hExponent] using hBound

/-- Machine-to-window bridge. Under the single-call subexponential
Nat.minFac contract, each once-per-product factoring request in the
high-band window can be charged by the actual repeated-factorization TM2
runtime.  The divisor expansion is charged separately by its proved
schoolbook bit-cost envelope; divisor enumeration across active bands is
charged by the divisor-function envelope.

Thus this theorem combines (i) a genuine TM2OutputsInTime factorization
routine with canonical decoded output and (ii) the balanced
N^(3/10) polylog(N) high-band product-window work bound.  The constants may
depend on epsilon and the fixed minFac machine, as expected. -/
theorem highBand_tm2_factorization_work_eventually_balanced_log_count
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_machine C_bit C_tau : ℝ,
      0 ≤ C_machine ∧ 0 ≤ C_bit ∧ 0 ≤ C_tau ∧
      ∃ N₀ : ℝ, 2 ≤ N₀ ∧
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
        (∀ N Y : ℕ, ∀ H : ℝ,
          N₀ ≤ (N : ℝ) →
          Y ^ 30 ≤ N ^ 11 →
          (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
          highBandFactorizationWork N Y (highBandFiniteBandCount N)
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (fun m =>
                C_machine * (m : ℝ) ^ ε +
                  highBandDivisorGenerationBitCostUpperBound m) ≤
            (N : ℝ) ^ (3 / 10 : ℝ) *
              (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
                ((C_machine + C_bit +
                    ((highBandFiniteBandCount N : ℝ) + 1) * C_tau) *
                  (2 * (N : ℝ)) ^ ε)) := by
  obtain ⟨C_machine, hC_machine, hFactorization⟩ :=
    highBand_minFac_tm2_factorization_time_rpow_envelope M hTime ε hε
  obtain ⟨C_bit, hC_bit, hDivisorBits⟩ :=
    highBand_divisor_generation_bit_cost_rpow_envelope ε hε
  obtain ⟨C_tau, hC_tau, hDivisorCard⟩ :=
    highBand_divisor_card_rpow_envelope ε hε
  obtain ⟨N₀, hN₀, hWork⟩ :=
    highBand_factorization_work_eventually_balanced_log_count_of_package_rpow_envelope
  refine ⟨C_machine, C_bit, C_tau, hC_machine, hC_bit, hC_tau,
    N₀, hN₀, hFactorization, ?_⟩
  intro N Y H hN hY hH
  let factorCost : ℕ → ℝ := fun m =>
    C_machine * (m : ℝ) ^ ε +
      highBandDivisorGenerationBitCostUpperBound m
  let C_package : ℝ :=
    C_machine + C_bit +
      ((highBandFiniteBandCount N : ℝ) + 1) * C_tau
  have hBandNonneg :
      0 ≤ (highBandFiniteBandCount N : ℝ) + 1 := by positivity
  have hC_package : 0 ≤ C_package := by
    dsimp [C_package]
    positivity
  have hPackage :
      ∀ m : ℕ, 0 < m →
        factorCost m +
            ((highBandFiniteBandCount N : ℝ) + 1) *
              ((m.divisors).card : ℝ) ≤
          C_package * (m : ℝ) ^ ε := by
    intro m hm
    have hBit := hDivisorBits m hm
    have hTau := hDivisorCard m (Nat.ne_of_gt hm)
    calc
      factorCost m +
          ((highBandFiniteBandCount N : ℝ) + 1) *
            ((m.divisors).card : ℝ)
        = (C_machine * (m : ℝ) ^ ε +
              highBandDivisorGenerationBitCostUpperBound m) +
            ((highBandFiniteBandCount N : ℝ) + 1) *
              ((m.divisors).card : ℝ) := by
                rfl
      _ ≤ (C_machine * (m : ℝ) ^ ε +
              C_bit * (m : ℝ) ^ ε) +
            ((highBandFiniteBandCount N : ℝ) + 1) *
              (C_tau * (m : ℝ) ^ ε) := by
                exact add_le_add
                  (add_le_add_left hBit (C_machine * (m : ℝ) ^ ε))
                  (mul_le_mul_of_nonneg_left hTau hBandNonneg)
      _ = C_package * (m : ℝ) ^ ε := by
            dsimp [C_package]
            ring
  have hBound :=
    hWork N Y H ε C_package factorCost hN hY hH hε.le
      hC_package hPackage
  simpa [factorCost, C_package] using hBound

end HighBandFactorizationMachineBridge
end ThreeTen
end DirichletDivisor
