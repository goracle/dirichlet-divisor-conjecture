module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerOddStep
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerRestartRun
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerRestartCleanup

@[expose] public section

/-!
# Nonterminal quotient dispatch composed with persistent restart

The even dispatcher seeds the transfer stacks with the low bit `false`;
the odd dispatcher seeds them with `true` and the next quotient bit.
The remaining output suffix is streamed, its scratch copy is restored to
the persistent cofactor, and the five quotient work stacks are cleared.
This module turns those pieces into complete configuration-level restart
traces for both nonterminal cases.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

private theorem quotientNonterminal_streamOut_ne_next
    (M : HighBandMinFacMachine) :
    quotientStreamOutStack M ≠ nextInputBuffer M := by
  exact quotientOdd_out_ne_next M

private theorem quotientNonterminal_streamOut_ne_scratch
    (M : HighBandMinFacMachine) :
    quotientStreamOutStack M ≠ quotientStreamScratchStack M := by
  exact quotientOdd_out_ne_scratch M

private theorem quotientNonterminal_scratch_ne_cofactor
    (M : HighBandMinFacMachine) :
    quotientRestoreScratchStack M ≠ quotientRestoreCofactorStack M := by
  exact quotientStack_ne_persistentCofactor M quotientStreamScratchIndex

/-- The input-alphabet encoding of a Boolean word, typed as a next-input
buffer word. -/
noncomputable def quotientNextWord (M : HighBandMinFacMachine)
    (bits : List Bool) : List (QuotientLiftGlobalAlphabet M (nextInputBuffer M)) :=
  bits.map (fun bit =>
    (some (M.machine.inputAlphabet.invFun bit) :
      QuotientLiftGlobalAlphabet M (nextInputBuffer M)))

/-- The same encoding, typed as a persistent-cofactor word. -/
noncomputable def quotientCofactorWord (M : HighBandMinFacMachine)
    (bits : List Bool) : List (QuotientLiftGlobalAlphabet M (persistentCofactor M)) :=
  bits.map (fun bit =>
    (some (M.machine.inputAlphabet.invFun bit) :
      QuotientLiftGlobalAlphabet M (persistentCofactor M)))

theorem quotientNextWord_append (M : HighBandMinFacMachine) (a b : List Bool) :
    quotientNextWord M (a ++ b) = quotientNextWord M a ++ quotientNextWord M b :=
  List.map_append

theorem quotientCofactorWord_append (M : HighBandMinFacMachine) (a b : List Bool) :
    quotientCofactorWord M (a ++ b) =
      quotientCofactorWord M a ++ quotientCofactorWord M b :=
  List.map_append

private theorem quotientNonterminal_cofactor_ne_next'
    (M : HighBandMinFacMachine) :
    persistentCofactor M ≠ nextInputBuffer M := by
  simp [nextInputBuffer, persistentCofactor]

/-- One streaming step leaves the persistent cofactor unchanged. -/
theorem quotientPrepareNextInputLoopPushStacks_cofactor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientPrepareNextInputLoopPushStacks M S bit bits
      (persistentCofactor M) = S (persistentCofactor M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hs : persistentCofactor M ≠ quotientStreamScratchStack M :=
    (quotientStack_ne_persistentCofactor M quotientStreamScratchIndex).symm
  have ho : persistentCofactor M ≠ quotientStreamOutStack M :=
    (quotientStack_ne_persistentCofactor M quotientStreamOutIndex).symm
  dsimp only [quotientPrepareNextInputLoopPushStacks]
  exact (Function.update_of_ne hs _ _).trans
    ((Function.update_of_ne (quotientNonterminal_cofactor_ne_next' M) _ _).trans
      (Function.update_of_ne ho _ _))

/-- The whole streaming loop leaves the persistent cofactor unchanged. -/
theorem quotientPrepareNextInputLoopRunStacks_cofactor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits : List Bool) :
    quotientPrepareNextInputLoopRunStacks M S bits (persistentCofactor M) =
      S (persistentCofactor M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      have ho : persistentCofactor M ≠ quotientStreamOutStack M :=
        (quotientStack_ne_persistentCofactor M quotientStreamOutIndex).symm
      change Function.update S (quotientStreamOutStack M) []
        (persistentCofactor M) = S (persistentCofactor M)
      exact Function.update_of_ne ho [] S
  | cons bit bits ih =>
      have h1 : quotientPrepareNextInputLoopRunStacks M S (bit :: bits) =
          quotientPrepareNextInputLoopRunStacks M
            (quotientPrepareNextInputLoopPushStacks M S bit bits) bits := rfl
      rw [h1, ih, quotientPrepareNextInputLoopPushStacks_cofactor]

/-- After streaming `bits`, the scratch stack consists of the reversed
suffix followed by whatever seed word was already there. -/
theorem quotientPrepareNextInputLoopRunStacks_scratch
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits : List Bool) :
    quotientPrepareNextInputLoopRunStacks M S bits
      (quotientStreamScratchStack M) =
        bits.reverse ++ S (quotientStreamScratchStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientStreamOutStack M) []
        (quotientStreamScratchStack M) = S (quotientStreamScratchStack M)
      exact Function.update_of_ne
        (Ne.symm (quotientNonterminal_streamOut_ne_scratch M)) [] S
  | cons bit bits ih =>
      have h1 : quotientPrepareNextInputLoopRunStacks M S (bit :: bits) =
          quotientPrepareNextInputLoopRunStacks M
            (quotientPrepareNextInputLoopPushStacks M S bit bits) bits := rfl
      rw [h1, ih, quotientPrepareNextInputLoopPushStacks_scratch]
      simp [List.reverse_cons, List.append_assoc]

/-- The persistent input buffer receives the same streamed suffix, encoded
through the input alphabet, in reverse stack order. -/
theorem quotientPrepareNextInputLoopRunStacks_nextInput
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits : List Bool) :
    quotientPrepareNextInputLoopRunStacks M S bits
      (nextInputBuffer M) =
        quotientNextWord M bits.reverse ++ S (nextInputBuffer M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientStreamOutStack M) []
        (nextInputBuffer M) = quotientNextWord M [].reverse ++ S (nextInputBuffer M)
      simp only [List.reverse_nil, quotientNextWord, List.map_nil, List.nil_append]
      exact Function.update_of_ne
        (Ne.symm (quotientNonterminal_streamOut_ne_next M)) [] S
  | cons bit bits ih =>
      have h1 : quotientPrepareNextInputLoopRunStacks M S (bit :: bits) =
          quotientPrepareNextInputLoopRunStacks M
            (quotientPrepareNextInputLoopPushStacks M S bit bits) bits := rfl
      rw [h1, ih, quotientPrepareNextInputLoopPushStacks_next, List.reverse_cons,
        quotientNextWord_append, List.append_assoc]
      try rfl

private theorem quotientNonterminal_restoreScratch_ne_next
    (M : HighBandMinFacMachine) :
    nextInputBuffer M ≠ quotientRestoreScratchStack M := by
  exact Ne.symm (quotientStack_ne_nextInput M quotientStreamScratchIndex)

private theorem quotientNonterminal_next_ne_cofactor
    (M : HighBandMinFacMachine) :
    nextInputBuffer M ≠ quotientRestoreCofactorStack M := by
  simp [quotientRestoreCofactorStack, nextInputBuffer, persistentCofactor]

/-- One restoration iteration leaves the next-input buffer unchanged. -/
@[simp] theorem quotientRestoreCofactorPushStacks_nextInput
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientRestoreCofactorPushStacks M S bit bits
      (nextInputBuffer M) = S (nextInputBuffer M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  change
    Function.update
      (Function.update S (quotientRestoreScratchStack M) bits)
      (quotientRestoreCofactorStack M)
      (some (M.machine.inputAlphabet.invFun bit) ::
        Function.update S (quotientRestoreScratchStack M) bits
          (quotientRestoreCofactorStack M))
      (nextInputBuffer M) =
    S (nextInputBuffer M)
  rw [Function.update_of_ne
    (quotientNonterminal_next_ne_cofactor M)]
  exact Function.update_of_ne
    (quotientNonterminal_restoreScratch_ne_next M) bits S

/-- Exhausting the restoration loop leaves the next-input buffer exactly as
it was at loop entry. -/
theorem quotientRestoreCofactorRunStacks_nextInput
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (bits : List Bool) :
    quotientRestoreCofactorRunStacks M S bits
      (nextInputBuffer M) = S (nextInputBuffer M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientRestoreScratchStack M) []
        (nextInputBuffer M) = S (nextInputBuffer M)
      exact Function.update_of_ne
        (quotientNonterminal_restoreScratch_ne_next M) [] S
  | cons bit bits ih =>
      have h1 : quotientRestoreCofactorRunStacks M S (bit :: bits) =
          quotientRestoreCofactorRunStacks M
            (quotientRestoreCofactorPushStacks M S bit bits) bits := rfl
      rw [h1, ih, quotientRestoreCofactorPushStacks_nextInput]

/-- Restoring a scratch word pushes its reversal onto the persistent
cofactor, translating each bit back through the input alphabet. -/
theorem quotientRestoreCofactorRunStacks_cofactor
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (bits : List Bool) :
    quotientRestoreCofactorRunStacks M S bits
      (quotientRestoreCofactorStack M) =
        quotientCofactorWord M bits.reverse ++ S (quotientRestoreCofactorStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientRestoreScratchStack M) []
        (quotientRestoreCofactorStack M) =
          quotientCofactorWord M [].reverse ++ S (quotientRestoreCofactorStack M)
      simp only [List.reverse_nil, quotientCofactorWord, List.map_nil, List.nil_append]
      exact Function.update_of_ne
        (Ne.symm (quotientNonterminal_scratch_ne_cofactor M)) [] S
  | cons bit bits ih =>
      have h1 : quotientRestoreCofactorRunStacks M S (bit :: bits) =
          quotientRestoreCofactorRunStacks M
            (quotientRestoreCofactorPushStacks M S bit bits) bits := rfl
      rw [h1, ih, quotientRestoreCofactorPushStacks_cofactor, List.reverse_cons,
        quotientCofactorWord_append, List.append_assoc]
      try rfl

/-- Clear the five retained quotient work stacks after the quotient has been
streamed and the persistent cofactor restored. -/
noncomputable def quotientFiveStackCleanupSnapshot
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M) : QuotientCleanupStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  exact
    Function.update
      (Function.update
        (Function.update
          (Function.update
            (Function.update S
              (quotientStack M ⟨sNR, by decide⟩) [])
            (quotientStack M ⟨sW, by decide⟩) [])
          (quotientStack M ⟨sD, by decide⟩) [])
        (quotientStack M ⟨sR, by decide⟩) [])
      (quotientStack M ⟨sSEEN, by decide⟩) []

/-- Final stack snapshot after the stream, cofactor restoration, and normal
five-stack cleanup. The `seedScratch` word is the part already copied by the
initial one- or two-bit dispatcher. -/
noncomputable def quotientNonterminalRestartResultStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits seedScratch : List Bool) : QuotientCleanupStacks M :=
  quotientFiveStackCleanupSnapshot M
    (quotientRestoreCofactorRunStacks M
      (quotientPrepareNextInputLoopRunStacks M S bits)
      (bits.reverse ++ seedScratch))

/-- Run the stream, restoration, and cleanup suffix from any state already
at the streaming label. The five ordinary work stacks may contain arbitrary
finite words; each is drained by the cleanup suffix. -/
theorem quotientNonterminalRestartLoops_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (state : Option Bool)
    (bits seedScratch : List Bool)
    (hOut : S (quotientStreamOutStack M) = bits)
    (hScratch : S (quotientStreamScratchStack M) = seedScratch) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M S bits seedScratch } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let Sstream : QuotientControllerStreamStacks M :=
    quotientPrepareNextInputLoopRunStacks M S bits
  let scratchBits : List Bool := bits.reverse ++ seedScratch
  let Srestore : QuotientRestoreCofactorStacks M :=
    quotientRestoreCofactorRunStacks M Sstream scratchBits

  have hstream :=
    quotientPrepareNextInputLoop_reaches M S state bits hOut
  have hScratchStream :
      Sstream (quotientRestoreScratchStack M) = scratchBits := by
    change
      quotientPrepareNextInputLoopRunStacks M S bits
        (quotientStreamScratchStack M) =
      bits.reverse ++ seedScratch
    rw [quotientPrepareNextInputLoopRunStacks_scratch, hScratch]

  have hrestore :=
    quotientRestoreCofactor_reaches M Sstream none scratchBits hScratchStream

  have hcleanup :=
    highBandMinFacQuotientRestartCleanup_reaches
      M Srestore none
      (Srestore (quotientStack M ⟨sNR, by decide⟩))
      (Srestore (quotientStack M ⟨sW, by decide⟩))
      (Srestore (quotientStack M ⟨sD, by decide⟩))
      (Srestore (quotientStack M ⟨sR, by decide⟩))
      (Srestore (quotientStack M ⟨sSEEN, by decide⟩))
      rfl rfl rfl rfl rfl

  have hcleanup' :
      Turing.TM2.Reaches
        (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientClearDividendLabel)
          var := quotientEmbedState M none
          stk := Srestore }
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientFiveStackCleanupSnapshot M Srestore } := by
    simpa [quotientFiveStackCleanupSnapshot] using hcleanup

  have hrestore' :
      Turing.TM2.Reaches
        (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientRestoreCofactorLabel)
          var := quotientEmbedState M none
          stk := Sstream }
        { l := some (Sum.inr quotientClearDividendLabel)
          var := quotientEmbedState M none
          stk := Srestore } := by
    simpa [Srestore, Sstream, scratchBits] using hrestore

  have hstream' :
      Turing.TM2.Reaches
        (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
          var := quotientEmbedState M state
          stk := S }
        { l := some (Sum.inr quotientRestoreCofactorLabel)
          var := quotientEmbedState M none
          stk := Sstream } := by
    simpa [Sstream] using hstream

  exact hstream'.trans (hrestore'.trans hcleanup')

/-- The normal cleanup suffix preserves both persistent buffers. This gives
the exact next-input and cofactor contents at the restart label. -/
theorem quotientNonterminalRestartResultStacks_buffers
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits seedScratch : List Bool) :
    quotientNonterminalRestartResultStacks M S bits seedScratch
        (nextInputBuffer M) =
      quotientNextWord M bits.reverse ++ S (nextInputBuffer M) ∧
    quotientNonterminalRestartResultStacks M S bits seedScratch
        (persistentCofactor M) =
      quotientCofactorWord M (bits.reverse ++ seedScratch).reverse ++
        S (persistentCofactor M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let Sstream := quotientPrepareNextInputLoopRunStacks M S bits
  let scratchBits := bits.reverse ++ seedScratch
  let Srestore := quotientRestoreCofactorRunStacks M Sstream scratchBits
  have hpreserve :=
    highBandMinFacQuotientRestartCleanup_preserves_buffers M Srestore
  constructor
  · calc
      quotientNonterminalRestartResultStacks M S bits seedScratch
          (nextInputBuffer M) = Srestore (nextInputBuffer M) := by
            simpa [quotientNonterminalRestartResultStacks,
              quotientFiveStackCleanupSnapshot, Srestore,
              Sstream, scratchBits] using hpreserve.1
      _ = Sstream (nextInputBuffer M) := by
            simpa [Srestore, Sstream, scratchBits] using
              quotientRestoreCofactorRunStacks_nextInput
                M Sstream scratchBits
      _ = quotientNextWord M bits.reverse ++ S (nextInputBuffer M) := by
            simpa [Sstream] using
              quotientPrepareNextInputLoopRunStacks_nextInput M S bits
  · calc
      quotientNonterminalRestartResultStacks M S bits seedScratch
          (persistentCofactor M) = Srestore (persistentCofactor M) := by
            simpa [quotientNonterminalRestartResultStacks,
              quotientFiveStackCleanupSnapshot, Srestore,
              Sstream, scratchBits] using hpreserve.2
      _ = quotientCofactorWord M (bits.reverse ++ seedScratch).reverse ++
          S (persistentCofactor M) := by
            exact (quotientRestoreCofactorRunStacks_cofactor
                M Sstream scratchBits).trans
              (congrArg (fun l => quotientCofactorWord M scratchBits.reverse ++ l)
                (quotientPrepareNextInputLoopRunStacks_cofactor M S bits))

/-- The even nonterminal dispatcher snapshot: the low false bit has already
been copied to nextInputBuffer and the quotient scratch stack. -/
noncomputable def quotientEvenNonterminalDispatchStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bits : List Bool) : QuotientControllerStreamStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  exact
    Function.update
      (Function.update
        (Function.update S
          (quotientStack M ⟨sOUT, by decide⟩) bits)
        (nextInputBuffer M)
        [some (M.machine.inputAlphabet.invFun false)])
      (quotientStack M ⟨sQ, by decide⟩) [false]

/-- The even dispatcher has left precisely the unconsumed suffix on sOUT. -/
theorem quotientEvenNonterminalDispatchStacks_out
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bits : List Bool) :
    quotientEvenNonterminalDispatchStacks M S bits
      (quotientStreamOutStack M) = bits := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  change
    Function.update
      (Function.update
        (Function.update S
          (quotientStreamOutStack M) bits)
        (nextInputBuffer M)
        [some (M.machine.inputAlphabet.invFun false)])
      (quotientStreamScratchStack M) [false]
      (quotientStreamOutStack M) = bits
  exact (Function.update_of_ne (quotientNonterminal_streamOut_ne_scratch M) _ _).trans
    ((Function.update_of_ne (quotientNonterminal_streamOut_ne_next M) _ _).trans
      (Function.update_self (quotientStreamOutStack M) bits S))

/-- The even dispatcher seeds the scratch word with its low bit. -/
theorem quotientEvenNonterminalDispatchStacks_scratch
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bits : List Bool) :
    quotientEvenNonterminalDispatchStacks M S bits
      (quotientStreamScratchStack M) = [false] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientEvenNonterminalDispatchStacks
  exact Function.update_self _ _ _

/-- Compose the even nonterminal dispatcher step with the full streaming,
cofactor-restoration, and five-stack cleanup suffix. -/
theorem highBandMinFacQuotientEvenRestartBranch_reaches_of_state
    (M : HighBandMinFacMachine)
    (state : QuotientLiftGlobalState M)
    (S : QuotientControllerGadgetStacks M)
    (bits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = false :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := state
        stk := S }
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientEvenNonterminalDispatchStacks M S bits) bits [false] } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let Sdispatch := quotientEvenNonterminalDispatchStacks M S bits
  have hOut' :
      Sdispatch (quotientStreamOutStack M) = bits := by
    exact quotientEvenNonterminalDispatchStacks_out M S bits
  have hScratch' :
      Sdispatch (quotientStreamScratchStack M) = [false] := by
    exact quotientEvenNonterminalDispatchStacks_scratch M S bits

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

  have hedge :
      ({ l := some (Sum.inr quotientPrepareNextInputLoopLabel)
         var := quotientEmbedState M (some false)
         stk := Sdispatch } :
        Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientPrepareNextInputLabel)
          var := quotientEmbedState M (some false)
          stk := S } := by
    change
      ({ l := some (Sum.inr quotientPrepareNextInputLoopLabel)
         var := quotientEmbedState M (some false)
         stk := Sdispatch } :
        Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
      some (Turing.TM2.stepAux
        (highBandMinFacQuotientProgram M
          (Sum.inr quotientPrepareNextInputLabel))
        state S)
    rw [show highBandMinFacQuotientProgram M
      (Sum.inr quotientPrepareNextInputLabel) =
        quotientPrepareNextInputStmt M from rfl, hStepState]
    rfl

  exact Relation.ReflTransGen.head hedge
    (quotientNonterminalRestartLoops_reaches
      M Sdispatch (some false) bits [false] hOut' hScratch')

/-- Compose the odd nonterminal dispatcher step with the full streaming,
cofactor-restoration, and five-stack cleanup suffix. -/

/-- The standard false-bit entry state is a special case of the
state-independent even dispatcher theorem. -/
theorem highBandMinFacQuotientEvenRestartBranch_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = false :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientEmbedState M (some false)
        stk := S }
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientEvenNonterminalDispatchStacks M S bits) bits [false] } := by
  exact highBandMinFacQuotientEvenRestartBranch_reaches_of_state
    M (quotientEmbedState M (some false)) S bits hOut hNext hQ
theorem highBandMinFacQuotientOddRestartBranch_reaches_of_state
    (M : HighBandMinFacMachine)
    (state : QuotientLiftGlobalState M)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = true :: bit :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := state
        stk := S }
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientOddAfterSecondScratchPush M S bit bits)
          bits [bit, true] } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let Sdispatch := quotientOddAfterSecondScratchPush M S bit bits
  have hOut' :
      Sdispatch (quotientStreamOutStack M) = bits := by
    exact quotientOddAfterSecondScratchPush_output M S bit bits
  have hScratch' :
      Sdispatch (quotientStreamScratchStack M) = [bit, true] := by
    exact quotientOddAfterSecondScratchPush_scratch M S bit bits hQ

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

  have hedge :
      ({ l := some (Sum.inr quotientPrepareNextInputLoopLabel)
         var := quotientEmbedState M (some bit)
         stk := Sdispatch } :
        Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientPrepareNextInputLabel)
          var := quotientEmbedState M (some true)
          stk := S } := by
    change
      ({ l := some (Sum.inr quotientPrepareNextInputLoopLabel)
         var := quotientEmbedState M (some bit)
         stk := Sdispatch } :
        Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
      some (Turing.TM2.stepAux
        (highBandMinFacQuotientProgram M
          (Sum.inr quotientPrepareNextInputLabel))
        state S)
    rw [show highBandMinFacQuotientProgram M
      (Sum.inr quotientPrepareNextInputLabel) =
        quotientPrepareNextInputStmt M from rfl, hStepState]
    rfl

  exact Relation.ReflTransGen.head hedge
    (quotientNonterminalRestartLoops_reaches
      M Sdispatch (some bit) bits [bit, true] hOut' hScratch')

/-- The standard true-bit entry state is a special case of the
state-independent odd dispatcher theorem. -/
theorem highBandMinFacQuotientOddRestartBranch_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = true :: bit :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientEmbedState M (some true)
        stk := S }
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientOddAfterSecondScratchPush M S bit bits)
          bits [bit, true] } := by
  exact highBandMinFacQuotientOddRestartBranch_reaches_of_state
    M (quotientEmbedState M (some true)) S bit bits hOut hNext hQ

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
