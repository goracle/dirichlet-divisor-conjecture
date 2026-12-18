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
      ∧ final.l = none := by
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
  refine ⟨_, hquotient.trans hdispatch, rfl⟩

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
            (quotientResultWrapperStacks M base S) bits) bits [false] } := by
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
  exact hquotient.trans hdispatch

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
            (quotientResultWrapperStacks M base S) bit bits) bits [bit, true] } := by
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
  exact hquotient.trans hdispatch

end HighBandBinaryQuotientTM2PostDivision
end ThreeTen
end DirichletDivisor
