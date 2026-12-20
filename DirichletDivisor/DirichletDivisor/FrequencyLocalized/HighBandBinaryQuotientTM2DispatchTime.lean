module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2NonterminalCleanupTime

@[expose] public section

/-!
# Timed output dispatch for nonterminal quotient branches

The post-division dispatcher reads the least-significant quotient bits and
seeds the next-input/scratch stacks. The even and odd branches each execute
one TM2 transition; the resulting live stack snapshots then enter the shared
timed stream, cofactor-restoration, and cleanup suffix.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2DispatchTime

open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2NonterminalCleanupTime

private def evalsTo_of_step
    {σ : Type*} (step : σ → Option σ) (a b : σ)
    (h : step a = some b) :
    StateTransition.EvalsTo step a (some b) := by
  refine ⟨1, ?_⟩
  first
    | exact h
    | simpa [Function.iterate_one, flip, Option.bind] using h

/-- The even quotient dispatcher is one concrete transition from the
post-division label to the streaming loop, with the low false bit installed
on both the next-input and scratch stacks. -/
theorem quotientEvenDispatch_evalsTo
    (M : HighBandMinFacMachine)
    (state : QuotientLiftGlobalState M)
    (S : QuotientControllerGadgetStacks M)
    (bits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = false :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := state
        stk := S }
      (some
        { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
          var := quotientEmbedState M (some false)
          stk := quotientEvenNonterminalDispatchStacks M S bits }),
      hRun.steps = 1 := by
  let Sdispatch := quotientEvenNonterminalDispatchStacks M S bits
  have hstep := quotientPrepareNextInputStmt_even_step
    M S bits hOut hNext hQ
  have hStepState :
      Turing.TM2.stepAux
        (quotientPrepareNextInputStmt M)
        state S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some false)
        stk := Sdispatch } := by
    rw [quotientPrepareNextInputStmt_stepAux_state_irrelevant
      M state (quotientEmbedState M (some false)) S]
    simpa [Sdispatch, quotientEvenNonterminalDispatchStacks] using hstep
  have hStep :
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientPrepareNextInputLabel)
          var := state
          stk := S } =
      some
        { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
          var := quotientEmbedState M (some false)
          stk := Sdispatch } := by
    change
      some (Turing.TM2.stepAux
        (highBandMinFacQuotientProgram M
          (Sum.inr quotientPrepareNextInputLabel))
        state S) = _
    rw [show highBandMinFacQuotientProgram M
      (Sum.inr quotientPrepareNextInputLabel) =
        quotientPrepareNextInputStmt M from rfl, hStepState]
    rfl
  exact ⟨evalsTo_of_step
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr quotientPrepareNextInputLabel)
      var := state
      stk := S }
    { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
      var := quotientEmbedState M (some false)
      stk := Sdispatch } hStep, rfl⟩

/-- The odd quotient dispatcher is likewise one concrete transition. It
stores the second quotient bit together with the leading true bit in the
scratch seed, while leaving the unconsumed suffix on the output stack. -/
theorem quotientOddDispatch_evalsTo
    (M : HighBandMinFacMachine)
    (state : QuotientLiftGlobalState M)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = true :: bit :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := state
        stk := S }
      (some
        { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
          var := quotientEmbedState M (some bit)
          stk := quotientOddAfterSecondScratchPush M S bit bits }),
      hRun.steps = 1 := by
  let Sdispatch := quotientOddAfterSecondScratchPush M S bit bits
  have hstep := quotientPrepareNextInputStmt_odd_step
    M S bit bits hOut hNext hQ
  have hStepState :
      Turing.TM2.stepAux
        (quotientPrepareNextInputStmt M)
        state S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := Sdispatch } := by
    rw [quotientPrepareNextInputStmt_stepAux_state_irrelevant
      M state (quotientEmbedState M (some true)) S]
    simpa [Sdispatch] using hstep
  have hStep :
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientPrepareNextInputLabel)
          var := state
          stk := S } =
      some
        { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
          var := quotientEmbedState M (some bit)
          stk := Sdispatch } := by
    change
      some (Turing.TM2.stepAux
        (highBandMinFacQuotientProgram M
          (Sum.inr quotientPrepareNextInputLabel))
        state S) = _
    rw [show highBandMinFacQuotientProgram M
      (Sum.inr quotientPrepareNextInputLabel) =
        quotientPrepareNextInputStmt M from rfl, hStepState]
    rfl
  exact ⟨evalsTo_of_step
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr quotientPrepareNextInputLabel)
      var := state
      stk := S }
    { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
      var := quotientEmbedState M (some bit)
      stk := Sdispatch } hStep, rfl⟩

/-- Compose even dispatch with the already-timed common suffix. The returned
pair of witnesses records the additive decomposition of the actual one-run
TM2 time, without replacing any live stack length by an asymptotic proxy. -/
theorem quotientEvenRestartBranch_evalsTo
    (M : HighBandMinFacMachine)
    (state : QuotientLiftGlobalState M)
    (S : QuotientControllerGadgetStacks M)
    (bits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = false :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    ∃ hPrefix : StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr quotientPrepareNextInputLabel)
          var := state
          stk := S }
        (some
          { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
            var := quotientEmbedState M (some false)
            stk := quotientEvenNonterminalDispatchStacks M S bits }),
      ∃ hSuffix : StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
          var := quotientEmbedState M (some false)
          stk := quotientEvenNonterminalDispatchStacks M S bits }
        (some
          { l := some (Sum.inr (.inl (true, true)))
            var := quotientEmbedState M none
            stk := quotientNonterminalRestartResultStacks M
              (quotientEvenNonterminalDispatchStacks M S bits) bits [false] }),
      ∃ hRun : StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr quotientPrepareNextInputLabel)
          var := state
          stk := S }
        (some
          { l := some (Sum.inr (.inl (true, true)))
            var := quotientEmbedState M none
            stk := quotientNonterminalRestartResultStacks M
              (quotientEvenNonterminalDispatchStacks M S bits) bits [false] }),
        hPrefix.steps = 1 ∧ hRun.steps = hSuffix.steps + hPrefix.steps := by
  let Sdispatch := quotientEvenNonterminalDispatchStacks M S bits
  have hOut' :
      Sdispatch (quotientStreamOutStack M) = bits :=
    quotientEvenNonterminalDispatchStacks_out M S bits
  have hScratch' :
      Sdispatch (quotientStreamScratchStack M) = [false] :=
    quotientEvenNonterminalDispatchStacks_scratch M S bits
  obtain ⟨hPrefix, hPrefixSteps⟩ :=
    quotientEvenDispatch_evalsTo M state S bits hOut hNext hQ
  obtain ⟨hSuffix, _hSuffixSteps⟩ :=
    quotientNonterminalRestartSuffix_evalsTo M Sdispatch (some false)
      bits [false] hOut' hScratch'
  let hRun := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr quotientPrepareNextInputLabel)
      var := state
      stk := S }
    { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
      var := quotientEmbedState M (some false)
      stk := Sdispatch }
    (some
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M Sdispatch bits [false] })
    hPrefix hSuffix
  refine ⟨hPrefix, hSuffix, hRun, ?_⟩
  constructor
  · exact hPrefixSteps
  · rfl

/-- Compose odd dispatch with the same timed suffix, retaining its two-bit
scratch seed in the exact output snapshot. -/
theorem quotientOddRestartBranch_evalsTo
    (M : HighBandMinFacMachine)
    (state : QuotientLiftGlobalState M)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = true :: bit :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    ∃ hPrefix : StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr quotientPrepareNextInputLabel)
          var := state
          stk := S }
        (some
          { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
            var := quotientEmbedState M (some bit)
            stk := quotientOddAfterSecondScratchPush M S bit bits }),
      ∃ hSuffix : StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
          var := quotientEmbedState M (some bit)
          stk := quotientOddAfterSecondScratchPush M S bit bits }
        (some
          { l := some (Sum.inr (.inl (true, true)))
            var := quotientEmbedState M none
            stk := quotientNonterminalRestartResultStacks M
              (quotientOddAfterSecondScratchPush M S bit bits) bits [bit, true] }),
      ∃ hRun : StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr quotientPrepareNextInputLabel)
          var := state
          stk := S }
        (some
          { l := some (Sum.inr (.inl (true, true)))
            var := quotientEmbedState M none
            stk := quotientNonterminalRestartResultStacks M
              (quotientOddAfterSecondScratchPush M S bit bits) bits [bit, true] }),
        hPrefix.steps = 1 ∧ hRun.steps = hSuffix.steps + hPrefix.steps := by
  let Sdispatch := quotientOddAfterSecondScratchPush M S bit bits
  have hOut' :
      Sdispatch (quotientStreamOutStack M) = bits :=
    quotientOddAfterSecondScratchPush_output M S bit bits
  have hScratch' :
      Sdispatch (quotientStreamScratchStack M) = [bit, true] :=
    quotientOddAfterSecondScratchPush_scratch M S bit bits hQ
  obtain ⟨hPrefix, hPrefixSteps⟩ :=
    quotientOddDispatch_evalsTo M state S bit bits hOut hNext hQ
  obtain ⟨hSuffix, _hSuffixSteps⟩ :=
    quotientNonterminalRestartSuffix_evalsTo M Sdispatch (some bit)
      bits [bit, true] hOut' hScratch'
  let hRun := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr quotientPrepareNextInputLabel)
      var := state
      stk := S }
    { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
      var := quotientEmbedState M (some bit)
      stk := Sdispatch }
    (some
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M Sdispatch bits [bit, true] })
    hPrefix hSuffix
  refine ⟨hPrefix, hSuffix, hRun, ?_⟩
  constructor
  · exact hPrefixSteps
  · rfl

end HighBandBinaryQuotientTM2DispatchTime
end ThreeTen
end DirichletDivisor
