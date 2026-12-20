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
                  (by linarith [hBit])
                  (mul_le_mul_of_nonneg_left hTau hBandNonneg)
      _ = C_package * (m : ℝ) ^ ε := by
            dsimp [C_package]
            ring
  have hBound :=
    hWork N Y H ε C_package factorCost hN hY hH hε.le
      hC_package hPackage
  simpa [factorCost, C_package] using hBound



/-- Clean asymptotic high-band runtime.  The explicit finite-band count and
the two outer logarithmic factors in the balanced window estimate are
absorbed into an arbitrary additional power.  In particular, under the
external single-call minFac hypothesis, the actual repeated-factorization
TM2 and all once-per-product divisor/band bookkeeping take
O(N^(3/10+eta)) work for every eta > 0. -/
theorem highBand_tm2_factorization_work_rpow_envelope
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (η : ℝ) (hη : 0 < η) :
    ∃ C_machine C_work N₀ : ℝ,
      0 ≤ C_machine ∧ 0 ≤ C_work ∧ 2 ≤ N₀ ∧
        ∀ N Y : ℕ, ∀ H : ℝ,
          N₀ ≤ (N : ℝ) →
          Y ^ 30 ≤ N ^ 11 →
          (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
          highBandFactorizationWork N Y (highBandFiniteBandCount N)
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (fun m =>
                C_machine * (m : ℝ) ^ (η / 3) +
                  highBandDivisorGenerationBitCostUpperBound m) ≤
            C_work * (N : ℝ) ^ (3 / 10 + η) := by
  let ε : ℝ := η / 3
  have hε : 0 < ε := by dsimp [ε]; positivity
  obtain ⟨C_machine, C_bit, C_tau, hC_machine, hC_bit, hC_tau,
      N₀, hN₀, _hTimedFactorization, hWork⟩ :=
    highBand_tm2_factorization_work_eventually_balanced_log_count
      M hTime ε hε
  obtain ⟨C_log, hC_log, hLog⟩ :=
    highBand_log_add_one_sq_rpow_envelope ε hε
  let c : ℝ := 3 / Real.log 2
  let C_base : ℝ := C_machine + C_bit + c * C_tau
  let C_work : ℝ := 19 * C_base * 2 ^ ε * C_log ^ 2
  have hc : 0 < c := by
    dsimp [c]
    positivity
  have hC_base : 0 ≤ C_base := by
    dsimp [C_base, c]
    positivity
  have hC_work : 0 ≤ C_work := by
    dsimp [C_work]
    positivity
  refine ⟨C_machine, C_work, N₀, hC_machine, hC_work, hN₀, ?_⟩
  intro N Y H hN hY hH
  have hN2 : 2 ≤ N := by
    exact_mod_cast (show (2 : ℝ) ≤ (N : ℝ) from le_trans hN₀ hN)
  have hN1 : 1 ≤ N := by omega
  have hNpos : 0 < (N : ℝ) := by
    exact_mod_cast (show 0 < N by omega)
  have hlog0 : 0 ≤ Real.log (N : ℝ) :=
    Real.log_nonneg (by exact_mod_cast hN1)
  let L : ℝ := Real.log (N : ℝ) + 1
  have hL1 : 1 ≤ L := by
    dsimp [L]
    linarith
  have hJ0 := highBand_finite_band_count_add_one_le_log N hN2
  have hJ : (highBandFiniteBandCount N : ℝ) + 1 ≤ c * L := by
    dsimp [c, L]
    calc
      (highBandFiniteBandCount N : ℝ) + 1 ≤
          (3 / Real.log 2) * Real.log (N : ℝ) := hJ0
      _ ≤ (3 / Real.log 2) * (Real.log (N : ℝ) + 1) := by
        exact mul_le_mul_of_nonneg_left (by linarith) (le_of_lt hc)
  have hMachineBits : 0 ≤ C_machine + C_bit := by positivity
  have hMachineBands :
      C_machine + C_bit ≤ (C_machine + C_bit) * L := by
    have hprod :=
      mul_nonneg hMachineBits (sub_nonneg.mpr hL1)
    nlinarith
  have hTauBands :
      ((highBandFiniteBandCount N : ℝ) + 1) * C_tau ≤
        (c * C_tau) * L := by
    calc
      ((highBandFiniteBandCount N : ℝ) + 1) * C_tau ≤
          (c * L) * C_tau :=
        mul_le_mul_of_nonneg_right hJ hC_tau
      _ = (c * C_tau) * L := by ring
  have hPackage :
      C_machine + C_bit +
          ((highBandFiniteBandCount N : ℝ) + 1) * C_tau ≤
        C_base * L := by
    calc
      C_machine + C_bit +
          ((highBandFiniteBandCount N : ℝ) + 1) * C_tau
        ≤ (C_machine + C_bit) * L + (c * C_tau) * L :=
          add_le_add hMachineBands hTauBands
      _ = C_base * L := by
        dsimp [C_base]
        ring
  have hOuter :
      18 * (Real.log (N : ℝ)) ^ 2 + 1 ≤ 19 * L ^ 2 := by
    dsimp [L]
    nlinarith [sq_nonneg (Real.log (N : ℝ))]
  have hLogSquare :
      L ^ 2 ≤ C_log * (N : ℝ) ^ ε := by
    exact hLog N hN1
  have hLogFourth :
      L ^ 4 ≤ C_log ^ 2 * (N : ℝ) ^ (2 * ε) := by
    calc
      L ^ 4 = L ^ 2 * L ^ 2 := by ring
      _ ≤ (C_log * (N : ℝ) ^ ε) *
            (C_log * (N : ℝ) ^ ε) :=
        mul_le_mul hLogSquare hLogSquare (by positivity) (by positivity)
      _ = C_log ^ 2 * (N : ℝ) ^ (2 * ε) := by
        have h2 : (N : ℝ) ^ (2 * ε) = (N : ℝ) ^ ε * (N : ℝ) ^ ε := by
          rw [← Real.rpow_add hNpos]
          congr 1
          ring
        rw [h2]
        ring
  have hLogCube :
      L ^ 3 ≤ C_log ^ 2 * (N : ℝ) ^ (2 * ε) := by
    calc
      L ^ 3 = L ^ 3 * 1 := by ring
      _ ≤ L ^ 3 * L :=
        mul_le_mul_of_nonneg_left hL1 (by positivity)
      _ = L ^ 4 := by ring
      _ ≤ C_log ^ 2 * (N : ℝ) ^ (2 * ε) := hLogFourth
  have hwork := hWork N Y H hN hY hH
  have htwo_rpow :
      (2 * (N : ℝ)) ^ ε =
        (2 : ℝ) ^ ε * (N : ℝ) ^ ε :=
    Real.mul_rpow (by norm_num) (by positivity)
  have hbalanced :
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
    exact hwork
  calc
    highBandFactorizationWork N Y (highBandFiniteBandCount N)
        (9 * (Real.log (N : ℝ)) ^ 2) H
        (fun m =>
          C_machine * (m : ℝ) ^ ε +
            highBandDivisorGenerationBitCostUpperBound m)
      ≤ (N : ℝ) ^ (3 / 10 : ℝ) *
          (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
            ((C_machine + C_bit +
                ((highBandFiniteBandCount N : ℝ) + 1) * C_tau) *
              (2 * (N : ℝ)) ^ ε) := hbalanced
    _ ≤ (N : ℝ) ^ (3 / 10 : ℝ) *
          (19 * L ^ 2) *
            (C_base * L * (2 * (N : ℝ)) ^ ε) := by
      have hleft :
          (N : ℝ) ^ (3 / 10 : ℝ) *
              (18 * (Real.log (N : ℝ)) ^ 2 + 1) ≤
            (N : ℝ) ^ (3 / 10 : ℝ) * (19 * L ^ 2) :=
        mul_le_mul_of_nonneg_left hOuter (by positivity)
      have hright :
          (C_machine + C_bit +
              ((highBandFiniteBandCount N : ℝ) + 1) * C_tau) *
              (2 * (N : ℝ)) ^ ε ≤
            (C_base * L) * (2 * (N : ℝ)) ^ ε :=
        mul_le_mul_of_nonneg_right hPackage (by positivity)
      exact mul_le_mul hleft hright (by positivity) (by positivity)
    _ = (19 * C_base * (2 : ℝ) ^ ε) *
          ((N : ℝ) ^ (3 / 10 : ℝ) *
            (N : ℝ) ^ ε * L ^ 3) := by
        rw [htwo_rpow]
        ring
    _ ≤ (19 * C_base * (2 : ℝ) ^ ε) *
          ((N : ℝ) ^ (3 / 10 : ℝ) *
            (N : ℝ) ^ ε *
              (C_log ^ 2 * (N : ℝ) ^ (2 * ε))) := by
        exact mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_left hLogCube (by positivity))
          (by positivity)
    _ = C_work * (N : ℝ) ^ (3 / 10 + η) := by
        have hpow_eps :
            (N : ℝ) ^ ε * (N : ℝ) ^ (2 * ε) = (N : ℝ) ^ η := by
          rw [← Real.rpow_add hNpos]
          congr 1
          dsimp [ε]
          ring
        have hN32 : (N : ℝ) ^ (3 / 10 + η) =
            (N : ℝ) ^ (3 / 10 : ℝ) * ((N : ℝ) ^ ε * (N : ℝ) ^ (2 * ε)) := by
          rw [hpow_eps, Real.rpow_add hNpos]
        rw [hN32]
        dsimp [C_work]
        ring


end HighBandFactorizationMachineBridge
end ThreeTen
end DirichletDivisor
