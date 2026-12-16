module

public import DirichletDivisor.FrequencyLocalized.HighBandWindowCost
public import Mathlib.Computability.TuringMachine.Computable

@[expose] public section

/-!
# The high-band minimum-factor TM contract

The high-band arithmetic ledger consumes the time function of one Nat.minFac
call. This module packages the machine that supplies that function, matching
the external FactoringMachine interface: binary encodeNat input/output,
correct Nat.minFac output in the TM2 time bound, and finite alphabets on every
stack.

This does not compose repeated calls. In particular, the TM2ComputableInTime
field describes one invocation; the repeated-extraction loop and its TM2
transition/runtime proof remain a separate obligation.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- A finite-alphabet TM2 machine computing Nat.minFac on Mathlib's binary
natural-number encoding. outputsFun includes the exact halted output
configuration, not merely a function-level correctness proposition. -/
structure HighBandMinFacMachine where
  machine :
    Turing.TM2ComputableInTime
      Computability.encodeNat Computability.encodeNat Nat.minFac
  finiteAlphabets : ∀ k, Finite (machine.tm.Γ k)

/-- The encoded input length used by the external machine is exactly the
natural binary size used by the high-band arithmetic ledger. -/
theorem highBand_minFac_machine_encode_length
    (M : HighBandMinFacMachine) (m : ℕ) :
    (Computability.encodeNat m).length = Nat.size m :=
  highBand_encodeNat_length_eq_size m

/-- The machine's time on an encoded integer is the ledger's Nat.size time. -/
theorem highBand_minFac_machine_encoded_time_eq
    (M : HighBandMinFacMachine) (m : ℕ) :
    M.machine.time (Computability.encodeNat m).length =
      M.machine.time (Nat.size m) := by
  rw [highBand_minFac_machine_encode_length M m]

/-- The external subexponential bit-time guarantee, now attached to an actual
finite-alphabet TM2 implementation of Nat.minFac. -/
def HighBandMinFacSubexponential (M : HighBandMinFacMachine) : Prop :=
  HighBandSubexponentialBitTime M.machine.time

/-- A single-call subexponential TM2 contract yields the pointwise
m^ε encoded minimum-factor cost used by the high-band ledger. -/
theorem highBand_minFac_machine_rpow_envelope
    (M : HighBandMinFacMachine)
    (hM : HighBandMinFacSubexponential M)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_time : ℝ, 0 ≤ C_time ∧
      ∀ m : ℕ, 0 < m →
        (M.machine.time (Computability.encodeNat m).length : ℝ) ≤
          C_time * (m : ℝ) ^ ε := by
  obtain ⟨C_time, hC, hbound⟩ :=
    highBand_subexponential_bit_time_rpow_envelope M.machine.time hM ε hε
  refine ⟨C_time, hC, ?_⟩
  intro m hm
  rw [highBand_minFac_machine_encode_length M m]
  exact hbound m hm

/-- The arithmetic high-band work theorem instantiated by an actual
single-call Nat.minFac TM2 object. The conclusion is still an arithmetic
ledger bound: no repeated-call TM2 composition is asserted here. -/
theorem highBand_minFac_machine_factorization_work
    (M : HighBandMinFacMachine)
    (hM : HighBandMinFacSubexponential M)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∃ C_iter C_log C_bit C_tau C_F : ℝ,
        0 ≤ C_iter ∧ 0 ≤ C_log ∧ 0 ≤ C_bit ∧ 0 ≤ C_tau ∧ 0 ≤ C_F ∧
          ∀ N Y : ℕ, ∀ H : ℝ,
            N₀ ≤ (N : ℝ) →
            Y ^ 30 ≤ N ^ 11 →
            (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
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
  change HighBandSubexponentialBitTime M.machine.time at hM
  exact highBand_factorization_work_eventually_balanced_log_count_of_subexponential_minFac_bit_time
    M.machine.time hM ε hε

end ThreeTen
end DirichletDivisor
