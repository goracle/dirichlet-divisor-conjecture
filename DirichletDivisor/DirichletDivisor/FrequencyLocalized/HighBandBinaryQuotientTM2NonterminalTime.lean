module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerNonterminalBranch

@[expose] public section

/-!
# Exact timing for quotient streaming and cofactor restoration

After a nonterminal quotient has been dispatched, the remaining output bits
are copied to the next-input and scratch stacks. The scratch copy is then
consumed to rebuild the persistent cofactor. This module composes the two
already-proved loop timers into one exact EvalsTo witness at the actual
combined-table labels. The five-stack restart cleanup is a separate suffix.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2NonterminalTime

open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2ControllerTime

/-- Time the nonterminal output-stream and persistent-cofactor restoration
loops from the actual streaming-label configuration. If bits is the
remaining quotient suffix and seedScratch is the one- or two-bit prefix
already installed by the dispatcher, the exact cost is

(|bits| + 1) + (|bits| + |seedScratch| + 1).

The endpoint is the real restart-cleanup entry, with the same live stack
snapshot used by the configuration-level restart proof. -/
theorem quotientNonterminalStreamRestore_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (state : Option Bool)
    (bits seedScratch : List Bool)
    (hOut : S (quotientStreamOutStack M) = bits)
    (hScratch : S (quotientStreamScratchStack M) = seedScratch) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := some (Sum.inr quotientClearDividendLabel)
          var := quotientEmbedState M none
          stk :=
            quotientRestoreCofactorRunStacks M
              (quotientPrepareNextInputLoopRunStacks M S bits)
              (bits.reverse ++ seedScratch) }),
      hRun.steps =
        (bits.length + 1) + ((bits.reverse ++ seedScratch).length + 1) := by
  let Sstream : QuotientControllerStreamStacks M :=
    quotientPrepareNextInputLoopRunStacks M S bits
  let scratchBits : List Bool := bits.reverse ++ seedScratch

  have hScratchStream :
      Sstream (quotientRestoreScratchStack M) = scratchBits := by
    change
      quotientPrepareNextInputLoopRunStacks M S bits
        (quotientStreamScratchStack M) =
      bits.reverse ++ seedScratch
    rw [quotientPrepareNextInputLoopRunStacks_scratch, hScratch]

  obtain ⟨hStream, hStreamSteps⟩ :=
    quotientPrepareNextInputLoop_evalsTo M S state bits hOut

  obtain ⟨hRestore, hRestoreSteps⟩ :=
    quotientRestoreCofactor_evalsTo M Sstream none scratchBits hScratchStream

  let hAll := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
      var := quotientEmbedState M state
      stk := S }
    { l := some (Sum.inr quotientRestoreCofactorLabel)
      var := quotientEmbedState M none
      stk := Sstream }
    (some
      { l := some (Sum.inr quotientClearDividendLabel)
        var := quotientEmbedState M none
        stk := quotientRestoreCofactorRunStacks M Sstream scratchBits })
    hStream hRestore

  refine ⟨hAll, ?_⟩
  calc
    hAll.steps = hRestore.steps + hStream.steps := rfl
    _ = (bits.length + 1) + (scratchBits.length + 1) := by
      rw [hStreamSteps, hRestoreSteps]
      omega

/-- The same exact count written without the explicit reversed-word length. -/
theorem quotientNonterminalStreamRestore_steps
    (bits seedScratch : List Bool) :
    (bits.length + 1) + ((bits.reverse ++ seedScratch).length + 1) =
      2 * bits.length + seedScratch.length + 2 := by
  simp only [List.length_append, List.length_reverse]
  omega

end HighBandBinaryQuotientTM2NonterminalTime
end ThreeTen
end DirichletDivisor
