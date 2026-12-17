module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerRestoreGadgets
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerStackClearRun

@[expose] public section

/-!
# Multi-step quotient transfer and persistent-cofactor restoration

The dispatcher and the local loop gadgets already have one-step semantics.
This module iterates those equations over arbitrary quotient words:
first stream the remaining output bits into the next-input and scratch
buffers, then rebuild the persistent LSB-first cofactor from the scratch
copy. These are the two loop-level execution lemmas needed by the normal
(nonterminal) restart branch.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- Stack state after streaming every bit of the remaining quotient output.
The quotient output stack is empty at the end; next-input and scratch have
each received the streamed bits in reverse (MSB-first) stack order. -/
noncomputable def quotientPrepareNextInputLoopRunStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M) :
    List Bool → QuotientControllerStreamStacks M
  | [] => by
      letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
      classical
      exact Function.update S (quotientStreamOutStack M) []
  | bit :: bits =>
      quotientPrepareNextInputLoopRunStacks M
        (quotientPrepareNextInputLoopPushStacks M S bit bits) bits

/-- The combined table dispatches the quotient output-stream label to its
one-bit pop/push loop. -/
private theorem highBandMinFacQuotientProgram_prepareNextInputLoop
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientPrepareNextInputLoopLabel) =
        quotientPrepareNextInputLoopStmt M := rfl

/-- Run the quotient output-stream loop to exhaustion. Each output bit is
copied to both the next-input buffer and sQ; the output stack is emptied and
control advances to cofactor restoration. -/
theorem quotientPrepareNextInputLoop_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (state : Option Bool)
    (bits : List Bool)
    (hOut : S (quotientStreamOutStack M) = bits) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := some (Sum.inr quotientRestoreCofactorLabel)
        var := quotientEmbedState M none
        stk := quotientPrepareNextInputLoopRunStacks M S bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S state with
  | nil =>
      have hStep := quotientPrepareNextInputLoopStmt_empty_step M S hOut
      have hStepState :
          Turing.TM2.stepAux
            (quotientPrepareNextInputLoopStmt M)
            (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientRestoreCofactorLabel)
            var := quotientEmbedState M none
            stk := Function.update S (quotientStreamOutStack M) [] } := by
        cases state <;> simpa [quotientPrepareNextInputLoopStmt] using hStep
      apply Relation.ReflTransGen.single
      change
        ({ l := some (Sum.inr quotientRestoreCofactorLabel)
           var := quotientEmbedState M none
           stk := quotientPrepareNextInputLoopRunStacks M S [] } :
          Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
        some (Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientPrepareNextInputLoopLabel))
          (quotientEmbedState M state) S)
      rw [highBandMinFacQuotientProgram_prepareNextInputLoop, hStepState]
      rfl
  | cons bit bits ih =>
      let S' := quotientPrepareNextInputLoopPushStacks M S bit bits
      have hOut' :
          S' (quotientStreamOutStack M) = bits := by
        simpa [S'] using
          quotientPrepareNextInputLoopPushStacks_out M S bit bits
      have hStep := quotientPrepareNextInputLoopStmt_present_step
        M S bit bits hOut
      have hStepState :
          Turing.TM2.stepAux
            (quotientPrepareNextInputLoopStmt M)
            (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
            var := quotientEmbedState M (some bit)
            stk := S' } := by
        cases state <;> simpa [quotientPrepareNextInputLoopStmt, S'] using hStep
      have hedge :
          ({ l := some (Sum.inr quotientPrepareNextInputLoopLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
              var := quotientEmbedState M state
              stk := S } := by
        change
          ({ l := some (Sum.inr quotientPrepareNextInputLoopLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientPrepareNextInputLoopLabel))
            (quotientEmbedState M state) S)
        rw [highBandMinFacQuotientProgram_prepareNextInputLoop, hStepState]
        rfl
      have hrest := ih S' (some bit) hOut'
      exact Relation.ReflTransGen.head hedge hrest

/-- Stack state after the cofactor-restoration loop has consumed the entire
MSB-first quotient scratch word. The scratch stack is empty and the
persistent cofactor contains the corresponding LSB-first binary word. -/
noncomputable def quotientRestoreCofactorRunStacks
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M) :
    List Bool → QuotientRestoreCofactorStacks M
  | [] => by
      letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
      classical
      exact Function.update S (quotientRestoreScratchStack M) []
  | bit :: bits =>
      quotientRestoreCofactorRunStacks M
        (quotientRestoreCofactorPushStacks M S bit bits) bits

/-- The combined table dispatches the cofactor-restoration label to its
one-bit scratch-to-cofactor transfer loop. -/
private theorem highBandMinFacQuotientProgram_restoreCofactor
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientRestoreCofactorLabel) =
        quotientRestoreCofactorStmt M := rfl

/-- Run the cofactor-restoration loop to exhaustion. Every scratch bit is
pushed, through the input-alphabet equivalence, onto the persistent cofactor;
the scratch stack is emptied and control advances to ordinary cleanup. -/
theorem quotientRestoreCofactor_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (state : Option Bool)
    (bits : List Bool)
    (hScratch : S (quotientRestoreScratchStack M) = bits) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientRestoreCofactorLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := some (Sum.inr quotientClearDividendLabel)
        var := quotientEmbedState M none
        stk := quotientRestoreCofactorRunStacks M S bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S state with
  | nil =>
      have hStep := quotientRestoreCofactorStmt_empty_step M S hScratch
      have hStepState :
          Turing.TM2.stepAux
            (quotientRestoreCofactorStmt M)
            (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientClearDividendLabel)
            var := quotientEmbedState M none
            stk := Function.update S (quotientRestoreScratchStack M) [] } := by
        cases state <;> simpa [quotientRestoreCofactorStmt] using hStep
      apply Relation.ReflTransGen.single
      change
        ({ l := some (Sum.inr quotientClearDividendLabel)
           var := quotientEmbedState M none
           stk := quotientRestoreCofactorRunStacks M S [] } :
          Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
        some (Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientRestoreCofactorLabel))
          (quotientEmbedState M state) S)
      rw [highBandMinFacQuotientProgram_restoreCofactor, hStepState]
      rfl
  | cons bit bits ih =>
      let S' := quotientRestoreCofactorPushStacks M S bit bits
      have hScratch' :
          S' (quotientRestoreScratchStack M) = bits := by
        simpa [S'] using
          quotientRestoreCofactorPushStacks_scratch M S bit bits
      have hStep := quotientRestoreCofactorStmt_present_step
        M S bit bits hScratch
      have hStepState :
          Turing.TM2.stepAux
            (quotientRestoreCofactorStmt M)
            (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientRestoreCofactorLabel)
            var := quotientEmbedState M (some bit)
            stk := S' } := by
        cases state <;> simpa [quotientRestoreCofactorStmt, S'] using hStep
      have hedge :
          ({ l := some (Sum.inr quotientRestoreCofactorLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientRestoreCofactorLabel)
              var := quotientEmbedState M state
              stk := S } := by
        change
          ({ l := some (Sum.inr quotientRestoreCofactorLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientRestoreCofactorLabel))
            (quotientEmbedState M state) S)
        rw [highBandMinFacQuotientProgram_restoreCofactor, hStepState]
        rfl
      have hrest := ih S' (some bit) hScratch'
      exact Relation.ReflTransGen.head hedge hrest

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
