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
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientProgram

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
      subst hab
      exact Relation.ReflTransGen.refl
  | succ steps ih =>
      rw [Function.iterate_succ_apply] at hevals
      change (flip bind f)^[steps] (f a) = some b at hevals
      cases hfa : f a with
      | none =>
          rw [hfa] at hevals
          rw [Function.iterate_fixed
            (show (flip bind f) none = none from rfl)] at hevals
          cases hevals
      | some next =>
          rw [hfa] at hevals
          have hstep : next ∈ f a := Option.mem_def.mpr hfa
          exact Relation.ReflTransGen.head hstep (ih hevals)

/-- Two halting states reachable from the same start of a deterministic
transition function coincide. -/
private theorem reaches_unique_halt
    {σ : Type*} {f : σ → Option σ} {a b c : σ}
    (hb : StateTransition.Reaches f a b)
    (hc : StateTransition.Reaches f a c)
    (hbn : f b = none) (hcn : f c = none) :
    b = c := by
  have hb' : Relation.ReflTransGen (fun x y => y ∈ f x) a b := hb
  have hc' : Relation.ReflTransGen (fun x y => y ∈ f x) a c := hc
  clear hb hc
  revert c
  induction hb' using Relation.ReflTransGen.head_induction_on with
  | refl =>
      intro c hcn hc
      rcases Relation.ReflTransGen.cases_head hc with h | ⟨n, hn, _⟩
      · exact h
      · simp [hbn] at hn
  | head hab hbc ih =>
      intro c hcn hc
      rcases Relation.ReflTransGen.cases_head hc with h | ⟨n, hn, hrest⟩
      · subst h
        simp [hcn] at hab
      · have hnn := Option.mem_unique hn hab
        subst hnn
        exact ih hcn hrest

private theorem quotientStep_none_of_label
    (M : HighBandMinFacMachine)
    (c : Turing.TM2.Cfg
      (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M)
      (QuotientLiftGlobalState M))
    (h : c.l = none) :
    Turing.TM2.step (highBandMinFacQuotientProgram M) c = none := by
  rcases c with ⟨l, v, S⟩
  change l = none at h
  subst h
  rfl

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
    timedFinal = correctFinal :=
  reaches_unique_halt (evalsTo_reaches hTimed) hCorrect
    (quotientStep_none_of_label M timedFinal hTimedHalt)
    (quotientStep_none_of_label M correctFinal hCorrectHalt)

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
            ∧ final.var = (highBandMinFacQuotientFinTM2 M).initialState
            ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
            ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
            ∧ final.stk (nextInputBuffer M) = []
            ∧ final.stk (persistentCofactor M) = []
            ∧ final.stk (persistentCopyScratch M) = []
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
  obtain ⟨timedFinal, totalSteps, hTimedNonempty, hTimedHalt,
      hTimedState, hFinalCopyScratch, hFinalQuotientEmpty,
      hFinalMinFacEmpty, hFinalNextEmpty, hFinalCofactorEmpty,
      hStepsBound⟩ :=
    hTimeBound n hn
  obtain ⟨correctFinal, hCorrectReach, hCorrectHalt,
      hDecoded, hProduct⟩ :=
    highBandMinFacQuotient_halts_with_decoded_factors M n hn
  rcases hTimedNonempty with ⟨hTimed⟩
  have hEndpoint :=
    timed_endpoint_eq_correct_endpoint M n hn
      timedFinal correctFinal hTimed.toEvalsTo hTimedHalt
      hCorrectReach hCorrectHalt
  refine ⟨timedFinal, totalSteps, ⟨hTimed⟩, hTimedHalt,
    hTimedState, hFinalQuotientEmpty, hFinalMinFacEmpty,
    hFinalNextEmpty, hFinalCofactorEmpty, hFinalCopyScratch,
    ?_, hProduct, hStepsBound⟩
  rw [hEndpoint]
  exact hDecoded

/-- Away from the designated output stack, Mathlib's `haltList`
configuration has an empty stack. Stated for an arbitrary `FinTM2` so that
no definition of the concrete machine is unfolded (unfolding it is what
breaks the `kDecidableEq` instance in the `dite`). -/
private theorem haltList_stk_of_ne (tm : Turing.FinTM2)
    (s : List (tm.Γ tm.k₁)) (k : tm.K) (hk : k ≠ tm.k₁) :
    (Turing.haltList tm s).stk k = [] := by
  first
  | simp [Turing.haltList, hk]
  | (unfold Turing.haltList; dsimp only; rw [dif_neg hk])
  | exact dif_neg hk

/-- Mathlib's `haltList` places its argument on the designated output stack. -/
private theorem haltList_stk_k₁ (tm : Turing.FinTM2)
    (s : List (tm.Γ tm.k₁)) :
    (Turing.haltList tm s).stk tm.k₁ = s := by
  first
  | simp [Turing.haltList]
  | (unfold Turing.haltList; dsimp only; rw [dif_pos rfl] <;> rfl)
  | exact dif_pos rfl

/-- The full non-output-stack invariant is exactly Mathlib's canonical
halt-list configuration for the designated factor accumulator. -/
private theorem quotientHaltedCfg_eq_haltList
    (M : HighBandMinFacMachine)
    (final : Turing.TM2.Cfg
      (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M)
      (QuotientLiftGlobalState M))
    (hLabel : final.l = none)
    (hState : final.var = (highBandMinFacQuotientFinTM2 M).initialState)
    (hQuotient : ∀ i : Fin nStacks,
      final.stk (quotientStack M i) = [])
    (hMinFac : ∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
    (hNext : final.stk (nextInputBuffer M) = [])
    (hCofactor : final.stk (persistentCofactor M) = [])
    (hCopy : final.stk (persistentCopyScratch M) = []) :
    final = Turing.haltList (highBandMinFacQuotientFinTM2 M)
      (final.stk (factorAccumulator M)) := by
  cases final with
  | mk label state stk0 =>
      change label = none at hLabel
      change state = (highBandMinFacQuotientFinTM2 M).initialState at hState
      subst label
      subst state
      have hStacks :
          stk0 =
            (Turing.haltList (highBandMinFacQuotientFinTM2 M)
              (stk0 (factorAccumulator M))).stk := by
        funext k
        by_cases hk : k = factorAccumulator M
        · subst hk
          exact (haltList_stk_k₁ (highBandMinFacQuotientFinTM2 M)
            (stk0 (factorAccumulator M))).symm
        · have hne : k ≠ (highBandMinFacQuotientFinTM2 M).k₁ :=
            fun h => hk h
          rw [haltList_stk_of_ne (highBandMinFacQuotientFinTM2 M)
            (stk0 (factorAccumulator M)) k hne]
          rcases k with k | aux
          · exact hMinFac k
          · rcases aux with wrapper | i
            · rcases wrapper with ⟨a, b⟩
              cases a <;> cases b
              · exact hNext
              · exact absurd rfl hk
              · exact hCofactor
              · exact hCopy
            · exact hQuotient i
      have hl : (Turing.haltList (highBandMinFacQuotientFinTM2 M)
          (stk0 (factorAccumulator M))).l = none := rfl
      have hv : (Turing.haltList (highBandMinFacQuotientFinTM2 M)
          (stk0 (factorAccumulator M))).var =
          (highBandMinFacQuotientFinTM2 M).initialState := rfl
      generalize Turing.haltList (highBandMinFacQuotientFinTM2 M)
          (stk0 (factorAccumulator M)) = halted at hl hv hStacks ⊢
      rcases halted with ⟨l', v', s'⟩
      dsimp only at hl hv hStacks
      subst hl
      subst hv
      subst hStacks
      rfl

/-- The quantitative public-input theorem is a genuine TM2OutputsInTime
witness for the combined finite machine, with the raw factor-accumulator
encoding as its output. The accompanying propositions certify that the
encoded factors decode canonically and multiply to the input. -/
theorem quotientInitialFactorization_TM2OutputsInTime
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
            Nonempty (Turing.TM2OutputsInTime
              (highBandMinFacQuotientFinTM2 M)
              (highBandMinFacQuotientInput M n)
              (some (final.stk (factorAccumulator M))) totalSteps)
            ∧ quotientFactorAccumulatorDecode M
                (final.stk (factorAccumulator M)) =
                  some (quotientMinFacFactorSequence n)
            ∧ (quotientMinFacFactorSequence n).prod = n
            ∧ (totalSteps : ℝ) ≤ C_total * (n : ℝ) ^ (2 * ε) := by
  obtain ⟨C_total, hC_total, hTimed⟩ :=
    quotientInitialFactorization_halts_evalsInTime_with_decoded_factors
      M hTime ε hε
  refine ⟨C_total, hC_total, ?_⟩
  intro n hn
  obtain ⟨final, totalSteps, hRun, hLabel, hState,
      hQuotient, hMinFac, hNext, hCofactor, hCopy,
      hDecoded, hProduct, hBound⟩ := hTimed n hn
  rcases hRun with ⟨hRun⟩
  have hEndpoint := quotientHaltedCfg_eq_haltList M final
    hLabel hState hQuotient hMinFac hNext hCofactor hCopy
  have hOutput :
      Turing.TM2OutputsInTime
        (highBandMinFacQuotientFinTM2 M)
        (highBandMinFacQuotientInput M n)
        (some (final.stk (factorAccumulator M))) totalSteps := by
    change StateTransition.EvalsToInTime
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      (Turing.initList (highBandMinFacQuotientFinTM2 M)
        (highBandMinFacQuotientInput M n))
      (some (Turing.haltList (highBandMinFacQuotientFinTM2 M)
        (final.stk (factorAccumulator M)))) totalSteps
    have h2 : (some (Turing.haltList (highBandMinFacQuotientFinTM2 M)
        (final.stk (factorAccumulator M))) :
          Option (Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M))) =
        some final := by
      rw [← hEndpoint]
    rw [h2]
    exact hRun
  exact ⟨final, totalSteps, ⟨hOutput⟩, hDecoded, hProduct, hBound⟩

end HighBandBinaryQuotientTM2TimedCorrectness
end ThreeTen
end DirichletDivisor
