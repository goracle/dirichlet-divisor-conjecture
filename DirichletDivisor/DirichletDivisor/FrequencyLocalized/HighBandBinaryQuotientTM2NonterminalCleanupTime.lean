module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2NonterminalTime

@[expose] public section

/-!
# Exact timing for the nonterminal restart cleanup

The restart suffix clears the five retained quotient stacks in their actual
controller order: dividend, width, divisor, remainder, and seen. The generic
stack-clear timer gives one transition per symbol plus one final empty-stack
transition. This module composes those five timers and then appends them to the
already-timed stream/cofactor-restoration suffix.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2NonterminalCleanupTime

open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2ControllerTime
open HighBandBinaryQuotientTM2NonterminalTime

private theorem quotientRestartTime_update_stack_ne
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M)
    (i j : Fin nStacks) (bits : List Bool)
    (h : i ≠ j) :
    Function.update S (quotientStack M i) bits (quotientStack M j) =
      S (quotientStack M j) := by
  have hstack : quotientStack M i ≠ quotientStack M j := by
    intro hij
    exact h (quotientStack_injective M hij)
  exact Function.update_of_ne (Ne.symm hstack) bits S

/-- Time all five nonterminal restart-clearing loops. The cost is exactly
the sum of the five stack lengths plus five final empty-stack transitions. -/
theorem quotientRestartCleanup_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M)
    (state : Option Bool)
    (nrBits wBits dBits rBits seenBits : List Bool)
    (hNR : S (quotientStack M ⟨sNR, by decide⟩) = nrBits)
    (hW : S (quotientStack M ⟨sW, by decide⟩) = wBits)
    (hD : S (quotientStack M ⟨sD, by decide⟩) = dBits)
    (hR : S (quotientStack M ⟨sR, by decide⟩) = rBits)
    (hSeen : S (quotientStack M ⟨sSEEN, by decide⟩) = seenBits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientClearDividendLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk :=
            Function.update
              (Function.update
                (Function.update
                  (Function.update
                    (Function.update S
                      (quotientStack M ⟨sNR, by decide⟩) [])
                    (quotientStack M ⟨sW, by decide⟩) [])
                  (quotientStack M ⟨sD, by decide⟩) [])
                (quotientStack M ⟨sR, by decide⟩) [])
              (quotientStack M ⟨sSEEN, by decide⟩) [] }),
      hRun.steps =
        (nrBits.length + 1) +
          ((wBits.length + 1) +
            ((dBits.length + 1) +
              ((rBits.length + 1) + (seenBits.length + 1)))) := by
  let iNR : Fin nStacks := ⟨sNR, by decide⟩
  let iW : Fin nStacks := ⟨sW, by decide⟩
  let iD : Fin nStacks := ⟨sD, by decide⟩
  let iR : Fin nStacks := ⟨sR, by decide⟩
  let iSeen : Fin nStacks := ⟨sSEEN, by decide⟩

  have hNRW : iNR ≠ iW := by decide
  have hNRD : iNR ≠ iD := by decide
  have hNRR : iNR ≠ iR := by decide
  have hNRSeen : iNR ≠ iSeen := by decide
  have hWD : iW ≠ iD := by decide
  have hWR : iW ≠ iR := by decide
  have hWSeen : iW ≠ iSeen := by decide
  have hDR : iD ≠ iR := by decide
  have hDSeen : iD ≠ iSeen := by decide
  have hRSeen : iR ≠ iSeen := by decide

  let S₁ : QuotientCleanupStacks M :=
    Function.update S (quotientStack M iNR) []
  let S₂ : QuotientCleanupStacks M :=
    Function.update S₁ (quotientStack M iW) []
  let S₃ : QuotientCleanupStacks M :=
    Function.update S₂ (quotientStack M iD) []
  let S₄ : QuotientCleanupStacks M :=
    Function.update S₃ (quotientStack M iR) []
  let S₅ : QuotientCleanupStacks M :=
    Function.update S₄ (quotientStack M iSeen) []

  have hW₁ : S₁ (quotientStack M iW) = wBits :=
    (quotientRestartTime_update_stack_ne M S iNR iW [] hNRW).trans hW
  have hD₁ : S₁ (quotientStack M iD) = dBits :=
    (quotientRestartTime_update_stack_ne M S iNR iD [] hNRD).trans hD
  have hR₁ : S₁ (quotientStack M iR) = rBits :=
    (quotientRestartTime_update_stack_ne M S iNR iR [] hNRR).trans hR
  have hSeen₁ : S₁ (quotientStack M iSeen) = seenBits :=
    (quotientRestartTime_update_stack_ne M S iNR iSeen [] hNRSeen).trans hSeen

  have hD₂ : S₂ (quotientStack M iD) = dBits :=
    (quotientRestartTime_update_stack_ne M S₁ iW iD [] hWD).trans hD₁
  have hR₂ : S₂ (quotientStack M iR) = rBits :=
    (quotientRestartTime_update_stack_ne M S₁ iW iR [] hWR).trans hR₁
  have hSeen₂ : S₂ (quotientStack M iSeen) = seenBits :=
    (quotientRestartTime_update_stack_ne M S₁ iW iSeen [] hWSeen).trans hSeen₁

  have hR₃ : S₃ (quotientStack M iR) = rBits :=
    (quotientRestartTime_update_stack_ne M S₂ iD iR [] hDR).trans hR₂
  have hSeen₃ : S₃ (quotientStack M iSeen) = seenBits :=
    (quotientRestartTime_update_stack_ne M S₂ iD iSeen [] hDSeen).trans hSeen₂

  have hSeen₄ : S₄ (quotientStack M iSeen) = seenBits :=
    (quotientRestartTime_update_stack_ne M S₃ iR iSeen [] hRSeen).trans hSeen₃

  obtain ⟨hNRRun, hNRSteps⟩ :=
    quotientClearStack_evalsTo M
      (highBandMinFacQuotientProgram M) iNR
      quotientClearDividendLabel (Sum.inr quotientClearWidthLabel)
      S state nrBits hNR (by rfl)
  obtain ⟨hWRun, hWSteps⟩ :=
    quotientClearStack_evalsTo M
      (highBandMinFacQuotientProgram M) iW
      quotientClearWidthLabel (Sum.inr quotientClearDivisorLabel)
      S₁ none wBits hW₁ (by rfl)
  obtain ⟨hDRun, hDSteps⟩ :=
    quotientClearStack_evalsTo M
      (highBandMinFacQuotientProgram M) iD
      quotientClearDivisorLabel (Sum.inr quotientClearRemainderLabel)
      S₂ none dBits hD₂ (by rfl)
  obtain ⟨hRRun, hRSteps⟩ :=
    quotientClearStack_evalsTo M
      (highBandMinFacQuotientProgram M) iR
      quotientClearRemainderLabel (Sum.inr quotientClearSeenLabel)
      S₃ none rBits hR₃ (by rfl)
  obtain ⟨hSeenRun, hSeenSteps⟩ :=
    quotientClearStack_evalsTo M
      (highBandMinFacQuotientProgram M) iSeen
      quotientClearSeenLabel (Sum.inr (.inl (true, true)))
      S₄ none seenBits hSeen₄ (by rfl)

  let hAll := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr quotientClearDividendLabel)
      var := quotientEmbedState M state
      stk := S }
    { l := some (Sum.inr quotientClearWidthLabel)
      var := quotientEmbedState M none
      stk := S₁ }
    (some
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := S₅ })
    hNRRun
    (StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientClearWidthLabel)
        var := quotientEmbedState M none
        stk := S₁ }
      { l := some (Sum.inr quotientClearDivisorLabel)
        var := quotientEmbedState M none
        stk := S₂ }
      (some
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := S₅ })
      hWRun
      (StateTransition.EvalsTo.trans
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr quotientClearDivisorLabel)
          var := quotientEmbedState M none
          stk := S₂ }
        { l := some (Sum.inr quotientClearRemainderLabel)
          var := quotientEmbedState M none
          stk := S₃ }
        (some
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := S₅ })
        hDRun
        (StateTransition.EvalsTo.trans
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          { l := some (Sum.inr quotientClearRemainderLabel)
            var := quotientEmbedState M none
            stk := S₃ }
          { l := some (Sum.inr quotientClearSeenLabel)
            var := quotientEmbedState M none
            stk := S₄ }
          (some
            { l := some (Sum.inr (.inl (true, true)))
              var := quotientEmbedState M none
              stk := S₅ })
          hRRun hSeenRun)))

  refine ⟨hAll, ?_⟩
  calc
    hAll.steps =
        hSeenRun.steps + hRRun.steps + hDRun.steps + hWRun.steps + hNRRun.steps := rfl
    _ =
        (nrBits.length + 1) +
          ((wBits.length + 1) +
            ((dBits.length + 1) +
              ((rBits.length + 1) + (seenBits.length + 1)))) := by
      rw [hNRSteps, hWSteps, hDSteps, hRSteps, hSeenSteps]
      omega

/-- Time the complete normal nonterminal suffix from its streaming label
through output transfer, cofactor restoration, all five cleanup loops, and
the persistent restart port. The expression is additive in the actual stack
lengths encountered at cleanup entry. -/
theorem quotientNonterminalRestartSuffix_evalsTo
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
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M S bits seedScratch }),
      hRun.steps =
        (bits.length + 1) +
          (((bits.reverse ++ seedScratch).length + 1) +
            ((quotientRestoreCofactorRunStacks M
                (quotientPrepareNextInputLoopRunStacks M S bits)
                (bits.reverse ++ seedScratch)
                (quotientStack M ⟨sNR, by decide⟩)).length + 1) +
            ((quotientRestoreCofactorRunStacks M
                (quotientPrepareNextInputLoopRunStacks M S bits)
                (bits.reverse ++ seedScratch)
                (quotientStack M ⟨sW, by decide⟩)).length + 1) +
            ((quotientRestoreCofactorRunStacks M
                (quotientPrepareNextInputLoopRunStacks M S bits)
                (bits.reverse ++ seedScratch)
                (quotientStack M ⟨sD, by decide⟩)).length + 1) +
            ((quotientRestoreCofactorRunStacks M
                (quotientPrepareNextInputLoopRunStacks M S bits)
                (bits.reverse ++ seedScratch)
                (quotientStack M ⟨sR, by decide⟩)).length + 1) +
            ((quotientRestoreCofactorRunStacks M
                (quotientPrepareNextInputLoopRunStacks M S bits)
                (bits.reverse ++ seedScratch)
                (quotientStack M ⟨sSEEN, by decide⟩)).length + 1)) := by
  let Sstream : QuotientControllerStreamStacks M :=
    quotientPrepareNextInputLoopRunStacks M S bits
  let scratchBits : List Bool := bits.reverse ++ seedScratch
  let Srestore : QuotientCleanupStacks M :=
    quotientRestoreCofactorRunStacks M Sstream scratchBits

  obtain ⟨hPrefix, hPrefixSteps⟩ :=
    quotientNonterminalStreamRestore_evalsTo M S state bits seedScratch
      hOut hScratch

  let iNR : Fin nStacks := ⟨sNR, by decide⟩
  let iW : Fin nStacks := ⟨sW, by decide⟩
  let iD : Fin nStacks := ⟨sD, by decide⟩
  let iR : Fin nStacks := ⟨sR, by decide⟩
  let iSeen : Fin nStacks := ⟨sSEEN, by decide⟩
  let nrBits := Srestore (quotientStack M iNR)
  let wBits := Srestore (quotientStack M iW)
  let dBits := Srestore (quotientStack M iD)
  let rBits := Srestore (quotientStack M iR)
  let seenBits := Srestore (quotientStack M iSeen)

  obtain ⟨hCleanup, hCleanupSteps⟩ :=
    quotientRestartCleanup_evalsTo M Srestore none
      nrBits wBits dBits rBits seenBits rfl rfl rfl rfl rfl

  have hCleanupSteps' : hCleanup.steps =
      ((quotientRestoreCofactorRunStacks M
        (quotientPrepareNextInputLoopRunStacks M S bits)
        (bits.reverse ++ seedScratch) (quotientStack M ⟨sNR, by decide⟩)).length + 1) + (((quotientRestoreCofactorRunStacks M
        (quotientPrepareNextInputLoopRunStacks M S bits)
        (bits.reverse ++ seedScratch) (quotientStack M ⟨sW, by decide⟩)).length + 1) + (((quotientRestoreCofactorRunStacks M
        (quotientPrepareNextInputLoopRunStacks M S bits)
        (bits.reverse ++ seedScratch) (quotientStack M ⟨sD, by decide⟩)).length + 1) + (((quotientRestoreCofactorRunStacks M
        (quotientPrepareNextInputLoopRunStacks M S bits)
        (bits.reverse ++ seedScratch) (quotientStack M ⟨sR, by decide⟩)).length + 1) + ((quotientRestoreCofactorRunStacks M
        (quotientPrepareNextInputLoopRunStacks M S bits)
        (bits.reverse ++ seedScratch) (quotientStack M ⟨sSEEN, by decide⟩)).length + 1)))) := hCleanupSteps

  let hAll := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
      var := quotientEmbedState M state
      stk := S }
    { l := some (Sum.inr quotientClearDividendLabel)
      var := quotientEmbedState M none
      stk := Srestore }
    (some
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientFiveStackCleanupSnapshot M Srestore })
    hPrefix hCleanup

  have hFinalStacks :
      quotientFiveStackCleanupSnapshot M Srestore =
        quotientNonterminalRestartResultStacks M S bits seedScratch := by
    rfl

  have hAllSteps :
      hAll.steps = hCleanup.steps + hPrefix.steps := rfl
  refine ⟨hAll, ?_⟩
  have e1 : nrBits.length =
      (quotientRestoreCofactorRunStacks M
        (quotientPrepareNextInputLoopRunStacks M S bits)
        (bits.reverse ++ seedScratch) (quotientStack M ⟨sNR, by decide⟩)).length := rfl
  have e2 : wBits.length =
      (quotientRestoreCofactorRunStacks M
        (quotientPrepareNextInputLoopRunStacks M S bits)
        (bits.reverse ++ seedScratch) (quotientStack M ⟨sW, by decide⟩)).length := rfl
  have e3 : dBits.length =
      (quotientRestoreCofactorRunStacks M
        (quotientPrepareNextInputLoopRunStacks M S bits)
        (bits.reverse ++ seedScratch) (quotientStack M ⟨sD, by decide⟩)).length := rfl
  have e4 : rBits.length =
      (quotientRestoreCofactorRunStacks M
        (quotientPrepareNextInputLoopRunStacks M S bits)
        (bits.reverse ++ seedScratch) (quotientStack M ⟨sR, by decide⟩)).length := rfl
  have e5 : seenBits.length =
      (quotientRestoreCofactorRunStacks M
        (quotientPrepareNextInputLoopRunStacks M S bits)
        (bits.reverse ++ seedScratch) (quotientStack M ⟨sSEEN, by decide⟩)).length := rfl
  rw [hAllSteps, hPrefixSteps, hCleanupSteps']
  omega

end HighBandBinaryQuotientTM2NonterminalCleanupTime
end ThreeTen
end DirichletDivisor
