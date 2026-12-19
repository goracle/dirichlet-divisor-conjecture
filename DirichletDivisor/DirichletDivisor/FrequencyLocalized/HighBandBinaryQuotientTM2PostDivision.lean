module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2LiftTraceOver
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTerminalBranch
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerNonterminalBranch

@[expose] public section

/-!
# Compose the full quotient execution with its post-division controller branch

The complete compiled quotient trace is now lifted over an arbitrary live
wrapper stack family.  Its terminal configuration is exactly the input to
the quotient-one / even / odd dispatch proofs.  This file composes those
traces, retaining the factor accumulator and persistent cofactor throughout.

The hypotheses explicitly expose the source quotient output shape and the
empty next-input / quotient scratch buffers.  The arithmetic theorem that
supplies these conditions from minFac divisibility, and the inductive
factor-product invariant across repeated rounds, remain separate.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2PostDivision

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2LiftTraceOver
open HighBandBinaryQuotientTM2ControllerLift

/-- The live wrapper stacks after the quotient source program has executed.
The quotient region is replaced by the source stack result; all minFac and
persistent-controller stacks are copied from the base family. -/
def quotientResultWrapperStacks
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (S : Stacks) : WrapperStacks M :=
  quotientLiftStacksOver M base
    (quotientStackView (Prog.exec binaryQuotientProgram S))

/-- The end of the lifted source trace is precisely the post-division
dispatcher configuration, with the real wrapper return state and the
preserved base stacks. -/
theorem quotientTrace_endpoint_is_dispatcher
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (S : Stacks) (state : Option Bool) :
    quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
      (quotientConfig binaryQuotientProgram none state
        (Prog.exec binaryQuotientProgram S)) =
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientReturnState M
        stk := quotientResultWrapperStacks M base S } := by
  rfl

private theorem quotientStreamOut_ne_factorAccumulator
    (M : HighBandMinFacMachine) :
    quotientStreamOutStack M ≠ factorAccumulator M := by
  intro h
  cases h

private theorem quotientStreamScratch_ne_factorAccumulator
    (M : HighBandMinFacMachine) :
    quotientStreamScratchStack M ≠ factorAccumulator M := by
  intro h
  cases h

private theorem quotientNextInput_ne_factorAccumulator
    (M : HighBandMinFacMachine) :
    nextInputBuffer M ≠ factorAccumulator M := by
  intro h
  cases h

private theorem quotientRestoreScratch_ne_factorAccumulator
    (M : HighBandMinFacMachine) :
    quotientRestoreScratchStack M ≠ factorAccumulator M := by
  intro h
  cases h

private theorem quotientRestoreCofactor_ne_factorAccumulator
    (M : HighBandMinFacMachine) :
    quotientRestoreCofactorStack M ≠ factorAccumulator M := by
  intro h
  cases h

/-- Streaming the quotient only changes sOUT, next-input, and stream
scratch, so it preserves the persistent factor accumulator. -/
theorem quotientPrepareNextInputLoopRunStacks_preserves_factorAccumulator
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M) (bits : List Bool) :
    quotientPrepareNextInputLoopRunStacks M S bits
      (factorAccumulator M) = S (factorAccumulator M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientStreamOutStack M) []
        (factorAccumulator M) = S (factorAccumulator M)
      exact Function.update_of_ne
        (Ne.symm (quotientStreamOut_ne_factorAccumulator M)) [] S
  | cons bit bits ih =>
      change quotientPrepareNextInputLoopRunStacks M
          (quotientPrepareNextInputLoopPushStacks M S bit bits) bits
          (factorAccumulator M) = S (factorAccumulator M)
      rw [ih]
      dsimp [quotientPrepareNextInputLoopPushStacks]
      exact (Function.update_of_ne
          (Ne.symm (quotientStreamScratch_ne_factorAccumulator M)) _ _).trans
        ((Function.update_of_ne
          (Ne.symm (quotientNextInput_ne_factorAccumulator M)) _ _).trans
          (Function.update_of_ne
            (Ne.symm (quotientStreamOut_ne_factorAccumulator M)) _ _))

/-- Cofactor restoration only changes its scratch and persistent-cofactor
stacks, so it preserves the factor accumulator. -/
theorem quotientRestoreCofactorRunStacks_preserves_factorAccumulator
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M) (bits : List Bool) :
    quotientRestoreCofactorRunStacks M S bits
      (factorAccumulator M) = S (factorAccumulator M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientRestoreScratchStack M) []
        (factorAccumulator M) = S (factorAccumulator M)
      exact Function.update_of_ne
        (Ne.symm (quotientRestoreScratch_ne_factorAccumulator M)) [] S
  | cons bit bits ih =>
      change quotientRestoreCofactorRunStacks M
          (quotientRestoreCofactorPushStacks M S bit bits) bits
          (factorAccumulator M) = S (factorAccumulator M)
      rw [ih]
      dsimp [quotientRestoreCofactorPushStacks]
      exact (Function.update_of_ne
          (Ne.symm (quotientRestoreCofactor_ne_factorAccumulator M)) _ _).trans
        (Function.update_of_ne
          (Ne.symm (quotientRestoreScratch_ne_factorAccumulator M)) _ _)

/-- The five-stack normal cleanup does not touch the persistent accumulator. -/
theorem quotientFiveStackCleanupSnapshot_preserves_factorAccumulator
    (M : HighBandMinFacMachine) (S : QuotientCleanupStacks M) :
    quotientFiveStackCleanupSnapshot M S (factorAccumulator M) =
      S (factorAccumulator M) := by
  classical
  unfold quotientFiveStackCleanupSnapshot
  have hNR :
      quotientStack M ⟨sNR, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hW :
      quotientStack M ⟨sW, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hD :
      quotientStack M ⟨sD, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hR :
      quotientStack M ⟨sR, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hSeen :
      quotientStack M ⟨sSEEN, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  exact (Function.update_of_ne (Ne.symm hSeen) _ _).trans
    ((Function.update_of_ne (Ne.symm hR) _ _).trans
      ((Function.update_of_ne (Ne.symm hD) _ _).trans
        ((Function.update_of_ne (Ne.symm hW) _ _).trans
          (Function.update_of_ne (Ne.symm hNR) _ _))))

/-- The full nonterminal suffix preserves the factor accumulator. -/
theorem quotientNonterminalRestartResultStacks_preserves_factorAccumulator
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits seedScratch : List Bool) :
    quotientNonterminalRestartResultStacks M S bits seedScratch
      (factorAccumulator M) = S (factorAccumulator M) := by
  classical
  let Sstream := quotientPrepareNextInputLoopRunStacks M S bits
  let scratchBits := bits.reverse ++ seedScratch
  let Srestore := quotientRestoreCofactorRunStacks M Sstream scratchBits
  have hStream :
      Sstream (factorAccumulator M) = S (factorAccumulator M) :=
    quotientPrepareNextInputLoopRunStacks_preserves_factorAccumulator M S bits
  have hRestore :
      Srestore (factorAccumulator M) = Sstream (factorAccumulator M) :=
    quotientRestoreCofactorRunStacks_preserves_factorAccumulator
      M Sstream scratchBits
  have hCleanup :
      quotientFiveStackCleanupSnapshot M Srestore (factorAccumulator M) =
        Srestore (factorAccumulator M) :=
    quotientFiveStackCleanupSnapshot_preserves_factorAccumulator M Srestore
  simpa [quotientNonterminalRestartResultStacks, Srestore,
    Sstream, scratchBits] using hCleanup.trans (hRestore.trans hStream)

/-- The even dispatch's three seed writes are disjoint from the factor
accumulator. -/
theorem quotientEvenNonterminalDispatchStacks_preserves_factorAccumulator
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientEvenNonterminalDispatchStacks M S bits (factorAccumulator M) =
      S (factorAccumulator M) := by
  classical
  unfold quotientEvenNonterminalDispatchStacks
  have hQ :
      quotientStack M ⟨sQ, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hNext : nextInputBuffer M ≠ factorAccumulator M := by
    intro h
    cases h
  have hOut :
      quotientStack M ⟨sOUT, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  exact (Function.update_of_ne (Ne.symm hQ) _ _).trans
    ((Function.update_of_ne (Ne.symm hNext) _ _).trans
      (Function.update_of_ne (Ne.symm hOut) _ _))

/-- The odd dispatch's six seed writes are disjoint from the factor
accumulator. -/
theorem quotientOddAfterSecondScratchPush_preserves_factorAccumulator
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientOddAfterSecondScratchPush M S bit bits (factorAccumulator M) =
      S (factorAccumulator M) := by
  classical
  unfold quotientOddAfterSecondScratchPush quotientOddAfterSecondBufferPush
    quotientOddAfterSecondPop quotientOddAfterFirstScratchPush
    quotientOddAfterFirstBufferPush quotientOddAfterFirstPop
  have hQ :
      quotientStack M ⟨sQ, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hNext : nextInputBuffer M ≠ factorAccumulator M := by
    intro h
    cases h
  have hOut :
      quotientStack M ⟨sOUT, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  exact (Function.update_of_ne (Ne.symm hQ) _ _).trans
    ((Function.update_of_ne (Ne.symm hNext) _ _).trans
      ((Function.update_of_ne (Ne.symm hOut) _ _).trans
        ((Function.update_of_ne (Ne.symm hQ) _ _).trans
          ((Function.update_of_ne (Ne.symm hNext) _ _).trans
            (Function.update_of_ne (Ne.symm hOut) _ _)))))

/-- Terminal one-dispatch snapshot changes quotient and next-input stacks,
but leaves the factor accumulator unchanged. -/
theorem quotientOneTerminalDispatchStacks_preserves_factorAccumulator
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) :
    quotientOneTerminalDispatchStacks M S (factorAccumulator M) =
      S (factorAccumulator M) := by
  classical
  unfold quotientOneTerminalDispatchStacks
  have hOut :
      quotientStack M ⟨sOUT, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hQ :
      quotientStack M ⟨sQ, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hNext : nextInputBuffer M ≠ factorAccumulator M := by
    intro h
    cases h
  exact (Function.update_of_ne (Ne.symm hOut) _ _).trans
    ((Function.update_of_ne (Ne.symm hQ) _ _).trans
      ((Function.update_of_ne (Ne.symm hNext) _ _).trans
        (Function.update_of_ne (Ne.symm hOut) _ _)))

/-- The seven terminal-cleanup writes are disjoint from the factor
accumulator. -/
theorem quotientTerminalCleanupSnapshot_preserves_factorAccumulator
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) :
    (Function.update
      (Function.update
        (Function.update
          (Function.update
            (Function.update
              (Function.update
                (Function.update (quotientOneTerminalDispatchStacks M S)
                  (quotientStack M ⟨sNR, by decide⟩) [])
                (quotientStack M ⟨sW, by decide⟩) [])
              (quotientStack M ⟨sD, by decide⟩) [])
            (quotientStack M ⟨sR, by decide⟩) [])
          (quotientStack M ⟨sSEEN, by decide⟩) [])
        (quotientStack M ⟨sQ, by decide⟩) [])
      (nextInputBuffer M) []) (factorAccumulator M) =
      S (factorAccumulator M) := by
  classical
  have hNR :
      quotientStack M ⟨sNR, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hW :
      quotientStack M ⟨sW, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hD :
      quotientStack M ⟨sD, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hR :
      quotientStack M ⟨sR, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hSeen :
      quotientStack M ⟨sSEEN, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hQ :
      quotientStack M ⟨sQ, by decide⟩ ≠ factorAccumulator M := by
    intro h
    cases h
  have hNext : nextInputBuffer M ≠ factorAccumulator M := by
    intro h
    cases h
  exact (Function.update_of_ne (Ne.symm hNext) _ _).trans
    ((Function.update_of_ne (Ne.symm hQ) _ _).trans
    ((Function.update_of_ne (Ne.symm hSeen) _ _).trans
    ((Function.update_of_ne (Ne.symm hR) _ _).trans
    ((Function.update_of_ne (Ne.symm hD) _ _).trans
    ((Function.update_of_ne (Ne.symm hW) _ _).trans
    ((Function.update_of_ne (Ne.symm hNR) _ _).trans
      (quotientOneTerminalDispatchStacks_preserves_factorAccumulator M S))))))))

/-- If the completed source quotient is the singleton word [true], the
combined machine executes the quotient program and then terminal cleanup,
halting with the wrapper's designated initial state. All non-quotient base
stacks, including the factor accumulator and persistent cofactor, are retained
through the quotient subroutine itself. -/
theorem binaryQuotientTM2Program_terminal_branch
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (state : Option Bool) (S : Stacks)
    (hNext : base (nextInputBuffer M) = [])
    (hOut : (Prog.exec binaryQuotientProgram S) sOUT = [true])
    (hQ : (Prog.exec binaryQuotientProgram S) sQ = []) :
    ∃ final : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state S))
        final
      ∧ final.l = none
      ∧ final.stk (factorAccumulator M) = base (factorAccumulator M) := by
  classical
  obtain ⟨state', hquotient⟩ :=
    binaryQuotientTM2Program_reaches_in_wrapper_over M base state S
  let T := quotientResultWrapperStacks M base S
  have hOut' : T (quotientStack M ⟨sOUT, by decide⟩) = [true] := by
    simpa [T, quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack] using hOut
  have hQ' : T (quotientStack M ⟨sQ, by decide⟩) = [] := by
    simpa [T, quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, sQ] using hQ
  have hNext' : T (nextInputBuffer M) = [] := by
    simpa [T, quotientResultWrapperStacks, quotientLiftStacksOver,
      nextInputBuffer] using hNext
  have hNR : T (quotientStack M ⟨sNR, by decide⟩) =
      T (quotientStack M ⟨sNR, by decide⟩) := rfl
  have hW : T (quotientStack M ⟨sW, by decide⟩) =
      T (quotientStack M ⟨sW, by decide⟩) := rfl
  have hD : T (quotientStack M ⟨sD, by decide⟩) =
      T (quotientStack M ⟨sD, by decide⟩) := rfl
  have hR : T (quotientStack M ⟨sR, by decide⟩) =
      T (quotientStack M ⟨sR, by decide⟩) := rfl
  have hSeen : T (quotientStack M ⟨sSEEN, by decide⟩) =
      T (quotientStack M ⟨sSEEN, by decide⟩) := rfl
  have hdispatch :=
    highBandMinFacQuotientTerminalBranch_reaches_of_state
      M (quotientReturnState M) T
      (T (quotientStack M ⟨sNR, by decide⟩))
      (T (quotientStack M ⟨sW, by decide⟩))
      (T (quotientStack M ⟨sD, by decide⟩))
      (T (quotientStack M ⟨sR, by decide⟩))
      (T (quotientStack M ⟨sSEEN, by decide⟩))
      hOut' hNext' hQ' hNR hW hD hR hSeen
  have hendpoint :=
    quotientTrace_endpoint_is_dispatcher M base S state'
  rw [← hendpoint] at hdispatch
  refine ⟨_, hquotient.trans hdispatch, rfl, ?_⟩
  exact
    (quotientTerminalCleanupSnapshot_preserves_factorAccumulator M T).trans
      (by rfl)

/-- An even, nonterminal quotient completes its compiled source execution
and then executes the actual stream/cofactor-restoration/restart branch in
the combined table. The base wrapper stacks survive the quotient call. -/
theorem binaryQuotientTM2Program_even_restart_branch
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (state : Option Bool) (S : Stacks)
    (bits : List Bool)
    (hNext : base (nextInputBuffer M) = [])
    (hOut : (Prog.exec binaryQuotientProgram S) sOUT = false :: bits)
    (hQ : (Prog.exec binaryQuotientProgram S) sQ = []) :
    Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
      (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
        (quotientConfig binaryQuotientProgram
          (some (progNodeEntry binaryQuotientProgram)) state S))
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientEvenNonterminalDispatchStacks M
            (quotientResultWrapperStacks M base S) bits) bits [false] }
      ∧ (quotientNonterminalRestartResultStacks M
          (quotientEvenNonterminalDispatchStacks M
            (quotientResultWrapperStacks M base S) bits) bits [false])
          (factorAccumulator M) = base (factorAccumulator M) := by
  classical
  obtain ⟨state', hquotient⟩ :=
    binaryQuotientTM2Program_reaches_in_wrapper_over M base state S
  let T := quotientResultWrapperStacks M base S
  have hOut' : T (quotientStack M ⟨sOUT, by decide⟩) = false :: bits := by
    simpa [T, quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack] using hOut
  have hQ' : T (quotientStack M ⟨sQ, by decide⟩) = [] := by
    simpa [T, quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, sQ] using hQ
  have hNext' : T (nextInputBuffer M) = [] := by
    simpa [T, quotientResultWrapperStacks, quotientLiftStacksOver,
      nextInputBuffer] using hNext
  have hdispatch :=
    highBandMinFacQuotientEvenRestartBranch_reaches_of_state
      M (quotientReturnState M) T bits hOut' hNext' hQ'
  have hendpoint :=
    quotientTrace_endpoint_is_dispatcher M base S state'
  rw [← hendpoint] at hdispatch
  refine ⟨hquotient.trans hdispatch, ?_⟩
  calc
    _ = quotientEvenNonterminalDispatchStacks M
        (quotientResultWrapperStacks M base S) bits (factorAccumulator M) :=
      quotientNonterminalRestartResultStacks_preserves_factorAccumulator
        M (quotientEvenNonterminalDispatchStacks M
          (quotientResultWrapperStacks M base S) bits) bits [false]
    _ = quotientResultWrapperStacks M base S (factorAccumulator M) :=
      quotientEvenNonterminalDispatchStacks_preserves_factorAccumulator
        M (quotientResultWrapperStacks M base S) bits
    _ = base (factorAccumulator M) := rfl

/-- An odd, nonterminal quotient completes its compiled source execution
and then executes the actual stream/cofactor-restoration/restart branch in
the combined table. The base wrapper stacks survive the quotient call. -/
theorem binaryQuotientTM2Program_odd_restart_branch
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (state : Option Bool) (S : Stacks)
    (bit : Bool) (bits : List Bool)
    (hNext : base (nextInputBuffer M) = [])
    (hOut : (Prog.exec binaryQuotientProgram S) sOUT = true :: bit :: bits)
    (hQ : (Prog.exec binaryQuotientProgram S) sQ = []) :
    Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
      (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
        (quotientConfig binaryQuotientProgram
          (some (progNodeEntry binaryQuotientProgram)) state S))
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientOddAfterSecondScratchPush M
            (quotientResultWrapperStacks M base S) bit bits) bits [bit, true] }
      ∧ (quotientNonterminalRestartResultStacks M
          (quotientOddAfterSecondScratchPush M
            (quotientResultWrapperStacks M base S) bit bits) bits [bit, true])
          (factorAccumulator M) = base (factorAccumulator M) := by
  classical
  obtain ⟨state', hquotient⟩ :=
    binaryQuotientTM2Program_reaches_in_wrapper_over M base state S
  let T := quotientResultWrapperStacks M base S
  have hOut' : T (quotientStack M ⟨sOUT, by decide⟩) = true :: bit :: bits := by
    simpa [T, quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack] using hOut
  have hQ' : T (quotientStack M ⟨sQ, by decide⟩) = [] := by
    simpa [T, quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, sQ] using hQ
  have hNext' : T (nextInputBuffer M) = [] := by
    simpa [T, quotientResultWrapperStacks, quotientLiftStacksOver,
      nextInputBuffer] using hNext
  have hdispatch :=
    highBandMinFacQuotientOddRestartBranch_reaches_of_state
      M (quotientReturnState M) T bit bits hOut' hNext' hQ'
  have hendpoint :=
    quotientTrace_endpoint_is_dispatcher M base S state'
  rw [← hendpoint] at hdispatch
  refine ⟨hquotient.trans hdispatch, ?_⟩
  calc
    _ = quotientOddAfterSecondScratchPush M
        (quotientResultWrapperStacks M base S) bit bits (factorAccumulator M) :=
      quotientNonterminalRestartResultStacks_preserves_factorAccumulator
        M (quotientOddAfterSecondScratchPush M
          (quotientResultWrapperStacks M base S) bit bits) bits [bit, true]
    _ = quotientResultWrapperStacks M base S (factorAccumulator M) :=
      quotientOddAfterSecondScratchPush_preserves_factorAccumulator
        M (quotientResultWrapperStacks M base S) bit bits
    _ = base (factorAccumulator M) := rfl

end HighBandBinaryQuotientTM2PostDivision
end ThreeTen
end DirichletDivisor
