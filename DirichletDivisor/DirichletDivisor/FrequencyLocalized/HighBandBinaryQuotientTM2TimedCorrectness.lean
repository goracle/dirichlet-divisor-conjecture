module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2TotalTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2AccumulatorCorrectness

@[expose] public section

/-!
# Timed, decoded factorization correctness for the combined TM2

The quantitative public-input theorem and the accumulator/product theorem
were previously separate. Since the combined TM2 transition table is
deterministic, two halted executions from the same public input have the
same final configuration. This module identifies their endpoints and
packages the time bound together with the decoded factor list and its
product.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2TimedCorrectness

open StateTransition
open HighBandBinaryQuotientTM2TotalTime
open HighBandBinaryQuotientTM2AccumulatorCorrectness
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout

/-- Convert a finite EvalsTo witness into the reflexive-transitive
reachability relation for the same deterministic transition function. -/
private theorem evalsTo_reaches
    {σ : Type*} {f : σ → Option σ} {a b : σ}
    (h : StateTransition.EvalsTo f a (some b)) :
    StateTransition.Reaches f a b := by
  rcases h with ⟨steps, hevals⟩
  induction steps generalizing a with
  | zero =>
      have hab : a = b := by
        simpa using hevals
      subst b
      exact ReflTransGen.refl
  | succ steps ih =>
      rw [Function.iterate_succ_apply] at hevals
      cases hfa : f a with
      | none =>
          simp [hfa] at hevals
      | some next =>
          have htail :
              (flip bind f)^[steps] next = some b := by
            simpa [hfa] using hevals
          have hstep : next ∈ f a := by
            simp [hfa]
          exact ReflTransGen.head hstep (ih htail)

/-- A state at which the transition function is already none cannot
reach any distinct state. -/
private theorem reaches_eq_of_halt_start
    {σ : Type*} {f : σ → Option σ} {a b : σ}
    (h : StateTransition.Reaches f a b)
    (ha : f a = none) :
    a = b := by
  rcases ReflTransGen.cases_head h with hab | ⟨next, hstep, _hrest⟩
  · exact hab
  · simp [ha] at hstep

/-- The timed halted execution and the independently proved decoded
factorization theorem have the same final configuration. -/
private theorem timed_endpoint_eq_correct_endpoint
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n)
    (timedFinal correctFinal :
      Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M))
    (hTimed :
      StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n))
        (some timedFinal))
    (hTimedHalt : timedFinal.l = none)
    (hCorrect :
      StateTransition.Reaches
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n))
        correctFinal)
    (hCorrectHalt : correctFinal.l = none) :
    timedFinal = correctFinal := by
  have hTimedReach := evalsTo_reaches hTimed
  have hTimedStop :
      Turing.TM2.step (highBandMinFacQuotientProgram M) timedFinal = none := by
    cases timedFinal with
    | mk label state stacks =>
        simp [Turing.TM2.step, hTimedHalt]
  have hCorrectStop :
      Turing.TM2.step (highBandMinFacQuotientProgram M) correctFinal = none := by
    cases correctFinal with
    | mk label state stacks =>
        simp [Turing.TM2.step, hCorrectHalt]
  rcases StateTransition.reaches_total hTimedReach hCorrect with
    hTimedCorrect | hCorrectTimed
  · exact reaches_eq_of_halt_start hTimedCorrect hTimedStop
  · exact (reaches_eq_of_halt_start hCorrectTimed hCorrectStop).symm

/-- Under the subexponential bit-time hypothesis for one minFac invocation,
the fixed combined TM2 halts from its public input in C*n^(2*epsilon) steps;
at that exact timed endpoint, the persistent accumulator decodes to the
canonical minFac factor sequence and those factors multiply to n. -/
theorem quotientInitialFactorization_halts_evalsInTime_with_decoded_factors
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_total : ℝ, 0 ≤ C_total ∧
      ∀ n : ℕ, 0 < n →
        ∃ final : Turing.TM2.Cfg
            (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M)
            (QuotientLiftGlobalState M),
          ∃ totalSteps : ℕ,
            Nonempty (StateTransition.EvalsToInTime
              (Turing.TM2.step (highBandMinFacQuotientProgram M))
              (Turing.initList (highBandMinFacQuotientFinTM2 M)
                (highBandMinFacQuotientInput M n))
              (some final) totalSteps)
            ∧ final.l = none
            ∧ quotientFactorAccumulatorDecode M
                (final.stk (factorAccumulator M)) =
                  some (quotientMinFacFactorSequence n)
            ∧ (quotientMinFacFactorSequence n).prod = n
            ∧ (totalSteps : ℝ) ≤ C_total * (n : ℝ) ^ (2 * ε) := by
  obtain ⟨C_total, hC_total, hTimeBound⟩ :=
    quotientInitialFactorization_halts_evalsInTime_rpow_envelope
      M hTime ε hε
  refine ⟨C_total, hC_total, ?_⟩
  intro n hn
  obtain ⟨timedFinal, totalSteps, hTimedNonempty, hTimedHalt, hStepsBound⟩ :=
    hTimeBound n hn
  obtain ⟨correctFinal, hCorrectReach, hCorrectHalt,
      hDecoded, hProduct⟩ :=
    highBandMinFacQuotient_halts_with_decoded_factors M n hn
  rcases hTimedNonempty with ⟨hTimed⟩
  have hEndpoint :=
    timed_endpoint_eq_correct_endpoint M n hn
      timedFinal correctFinal hTimed.toEvalsTo hTimedHalt
      hCorrectReach hCorrectHalt
  refine ⟨timedFinal, totalSteps, ⟨hTimed⟩, hTimedHalt, ?_, hProduct,
    hStepsBound⟩
  rw [hEndpoint]
  exact hDecoded

end HighBandBinaryQuotientTM2TimedCorrectness
end ThreeTen
end DirichletDivisor
