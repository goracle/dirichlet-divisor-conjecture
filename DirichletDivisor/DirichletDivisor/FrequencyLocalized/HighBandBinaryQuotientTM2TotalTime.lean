module

public import DirichletDivisor.FrequencyLocalized.HighBandMachineContract
public import DirichletDivisor.FrequencyLocalized.HighBandWindowCost
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2RestartFactorizationTime

@[expose] public section

/-!
# Arithmetic envelopes for the complete repeated-factorization time

The timed TM2 proof already supplies one public-input-to-halt execution.
This module records two arithmetic facts needed to turn that existential
trace into a uniform time bound:

* every nonterminal minFac round removes exactly one entry from the canonical
  repeated-factorization output, so the round count is bounded by the
  divisor-count envelope already used in the analytic ledger;
* the square of the binary input length is bounded by n^epsilon for every
  positive epsilon, allowing the quadratic controller/division overhead to
  be absorbed into the same subpower envelope as the single-call minFac time.

No global TM2 time bound is claimed here; these are the two reusable
arithmetic components of that proof.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2TotalTime

/-- One smallest-prime-factor extraction removes precisely the head of the
canonical prime-factor list. -/
theorem highBandRepeatedMinFacCount_div_minFac
    (q : ℕ) (hq : 1 < q) :
    highBandRepeatedMinFacCount q =
      highBandRepeatedMinFacCount (q / Nat.minFac q) + 1 := by
  have hq2 : 2 ≤ q := by omega
  have hrec :
      highBandRepeatedMinFacOutput q =
        Nat.minFac q ::
          highBandRepeatedMinFacOutput (q / Nat.minFac q) := by
    simpa [Nat.sub_add_cancel hq2] using
      highBandRepeatedMinFacOutput_add_two (q - 2)
  have hlen := congrArg List.length hrec
  have hcount :
      highBandRepeatedMinFacCount q =
        1 + highBandRepeatedMinFacCount (q / Nat.minFac q) := by
    simpa only [List.length_cons, highBandRepeatedMinFacOutput_length] using hlen
  omega

/-- Every positive binary input has a subpower bound for the square of its
bit length, with a constant depending only on epsilon. -/
theorem highBand_nat_size_add_one_sq_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_size : ℝ, 0 ≤ C_size ∧
      ∀ q : ℕ, 1 ≤ q →
        ((Nat.size q : ℝ) + 1) ^ 2 ≤
          C_size * (q : ℝ) ^ ε := by
  obtain ⟨C_log, hC_log, hLog⟩ :=
    highBand_log_add_one_sq_rpow_envelope ε hε
  let A : ℝ := 1 / Real.log 2 + 2
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hA : 0 ≤ A := by
    dsimp [A]
    positivity
  refine ⟨A ^ 2 * C_log, mul_nonneg (sq_nonneg A) hC_log, ?_⟩
  intro q hq
  have hqpos : 0 < q := by omega
  have hqreal : (1 : ℝ) ≤ (q : ℝ) := by exact_mod_cast hq
  have hlogNonneg : 0 ≤ Real.log (q : ℝ) := Real.log_nonneg hqreal
  have hnatLog :
      (Nat.log 2 q : ℝ) ≤ Real.log (q : ℝ) / Real.log 2 := by
    have h := Real.natLog_le_logb q 2
    rw [← Real.log_div_log] at h
    exact h
  have hsize :
      (Nat.size q : ℝ) + 1 ≤ A * (Real.log (q : ℝ) + 1) := by
    rw [highBand_nat_size_eq_log_two_add_one q hqpos]
    dsimp [A]
    have hrecip : 0 < (Real.log 2)⁻¹ := inv_pos.mpr hlog2
    have hdenom : 0 < Real.log 2 := hlog2
    nlinarith
  have hleftNonneg : 0 ≤ (Nat.size q : ℝ) + 1 := by positivity
  have hrightNonneg : 0 ≤ A * (Real.log (q : ℝ) + 1) := by
    exact mul_nonneg hA (by positivity)
  have hsq :
      ((Nat.size q : ℝ) + 1) ^ 2 ≤
        (A * (Real.log (q : ℝ) + 1)) ^ 2 := by
    nlinarith
  calc
    ((Nat.size q : ℝ) + 1) ^ 2
        ≤ (A * (Real.log (q : ℝ) + 1)) ^ 2 := hsq
    _ = A ^ 2 * (Real.log (q : ℝ) + 1) ^ 2 := by ring
    _ ≤ A ^ 2 * (C_log * (q : ℝ) ^ ε) := by
      exact mul_le_mul_of_nonneg_left (hLog q hq) (sq_nonneg A)
    _ = (A ^ 2 * C_log) * (q : ℝ) ^ ε := by ring

end HighBandBinaryQuotientTM2TotalTime
end ThreeTen
end DirichletDivisor
