module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerGadgets

@[expose] public section

/-!
# Odd nonterminal quotient-dispatch transition

The gadget module already supplies the six dependent stack snapshots and
their local stack facts. This module turns those snapshots into the actual
single TM2 dispatcher transition, keeping the large controller definition
frozen while making its odd nonterminal branch executable in the proof layer.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- When the canonical quotient has odd low bit and at least two bits,
the dispatcher copies its first two bits to both transfer buffers. The
remaining output suffix is left on sOUT, and the second bit is the local
state used by the streaming loop. -/
theorem quotientPrepareNextInputStmt_odd_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hOut :
      S (quotientStack M ⟨sOUT, by decide⟩) = true :: bit :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputStmt M)
      (quotientEmbedState M (some true)) S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientOddAfterSecondScratchPush M S bit bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  have hS : Function.update S out (true :: bit :: bits) = S :=
    Function.update_eq_self_iff.2 hOut.symm
  have key :
      Turing.TM2.stepAux
        (quotientPrepareNextInputStmt M)
        (quotientEmbedState M (some true))
        (Function.update S out (true :: bit :: bits)) =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientOddAfterSecondScratchPush M
          (Function.update S out (true :: bit :: bits)) bit bits } := by
    first
      | rfl
      | (simp [quotientPrepareNextInputStmt,
          quotientOddAfterFirstPop_output,
          quotientOddAfterFirstPop_buffer,
          quotientOddAfterFirstPop_scratch,
          quotientOddAfterFirstBufferPush_output,
          quotientOddAfterFirstBufferPush_buffer,
          quotientOddAfterFirstBufferPush_scratch,
          quotientOddAfterFirstScratchPush_output,
          quotientOddAfterFirstScratchPush_buffer,
          quotientOddAfterFirstScratchPush_scratch,
          quotientOddAfterSecondPop_output,
          quotientOddAfterSecondPop_buffer,
          quotientOddAfterSecondPop_scratch,
          quotientOddAfterSecondBufferPush_output,
          quotientOddAfterSecondBufferPush_buffer,
          quotientOddAfterSecondBufferPush_scratch,
          quotientOddAfterSecondScratchPush_output,
          quotientOddAfterSecondScratchPush_buffer,
          quotientOddAfterSecondScratchPush_scratch,
          quotientOdd_out_ne_next,
          quotientOdd_next_ne_scratch,
          quotientOdd_out_ne_scratch,
          quotientEmbedState, Turing.TM2.stepAux,
          Function.update, hNext, hQ])
  rw [hS] at key
  exact key

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
