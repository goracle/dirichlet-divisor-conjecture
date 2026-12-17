module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerStackClearRun

@[expose] public section

/-!
# Five-stack cleanup before the persistent minFac restart

The nonterminal quotient path restores the new cofactor, then clears the
retained quotient work stacks sNR, sW, sD, sR, and sSEEN. The final cleanup
phase jumps to the persistent controller's input-load label. This module
composes those five arbitrary-length clear loops in the actual finite table.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

private theorem quotientRestart_update_stack_ne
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

private theorem quotientRestart_update_next_ne
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M)
    (i : Fin nStacks) (bits : List Bool) :
    Function.update S (quotientStack M i) bits (nextInputBuffer M) =
      S (nextInputBuffer M) :=
  Function.update_of_ne
    (Ne.symm (quotientStack_ne_nextInput M i)) bits S

private theorem quotientRestart_update_cofactor_ne
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M)
    (i : Fin nStacks) (bits : List Bool) :
    Function.update S (quotientStack M i) bits (persistentCofactor M) =
      S (persistentCofactor M) :=
  Function.update_of_ne
    (Ne.symm (quotientStack_ne_persistentCofactor M i)) bits S

private theorem highBandMinFacQuotientProgram_restartClearDividend
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientClearDividendLabel) =
        quotientClearStackStmt M ⟨sNR, by decide⟩
          quotientClearDividendLabel (Sum.inr quotientClearWidthLabel) := rfl

private theorem highBandMinFacQuotientProgram_restartClearWidth
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientClearWidthLabel) =
        quotientClearStackStmt M ⟨sW, by decide⟩
          quotientClearWidthLabel (Sum.inr quotientClearDivisorLabel) := rfl

private theorem highBandMinFacQuotientProgram_restartClearDivisor
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientClearDivisorLabel) =
        quotientClearStackStmt M ⟨sD, by decide⟩
          quotientClearDivisorLabel (Sum.inr quotientClearRemainderLabel) := rfl

private theorem highBandMinFacQuotientProgram_restartClearRemainder
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientClearRemainderLabel) =
        quotientClearStackStmt M ⟨sR, by decide⟩
          quotientClearRemainderLabel (Sum.inr quotientClearSeenLabel) := rfl

private theorem highBandMinFacQuotientProgram_restartClearSeen
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientClearSeenLabel) =
        quotientClearStackStmt M ⟨sSEEN, by decide⟩
          quotientClearSeenLabel (Sum.inr (.inl (true, true))) := rfl

/-- Clear the five retained quotient stacks after the next cofactor has been
restored, then enter the persistent controller's input-load phase. The
next-input buffer and persistent cofactor are preserved. -/
theorem highBandMinFacQuotientRestartCleanup_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M)
    (state : Option Bool)
    (nrBits wBits dBits rBits seenBits : List Bool)
    (hNR : S (quotientStack M ⟨sNR, by decide⟩) = nrBits)
    (hW : S (quotientStack M ⟨sW, by decide⟩) = wBits)
    (hD : S (quotientStack M ⟨sD, by decide⟩) = dBits)
    (hR : S (quotientStack M ⟨sR, by decide⟩) = rBits)
    (hSeen : S (quotientStack M ⟨sSEEN, by decide⟩) = seenBits) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientClearDividendLabel)
        var := quotientEmbedState M state
        stk := S }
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
            (quotientStack M ⟨sSEEN, by decide⟩) [] } := by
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

  have hW₁ : S₁ (quotientStack M iW) = wBits := by
    change Function.update S (quotientStack M iNR) []
      (quotientStack M iW) = wBits
    exact (quotientRestart_update_stack_ne M S iNR iW [] hNRW).trans hW
  have hD₁ : S₁ (quotientStack M iD) = dBits := by
    change Function.update S (quotientStack M iNR) []
      (quotientStack M iD) = dBits
    exact (quotientRestart_update_stack_ne M S iNR iD [] hNRD).trans hD
  have hR₁ : S₁ (quotientStack M iR) = rBits := by
    change Function.update S (quotientStack M iNR) []
      (quotientStack M iR) = rBits
    exact (quotientRestart_update_stack_ne M S iNR iR [] hNRR).trans hR
  have hSeen₁ : S₁ (quotientStack M iSeen) = seenBits := by
    change Function.update S (quotientStack M iNR) []
      (quotientStack M iSeen) = seenBits
    exact (quotientRestart_update_stack_ne M S iNR iSeen [] hNRSeen).trans hSeen

  have hD₂ : S₂ (quotientStack M iD) = dBits := by
    change Function.update S₁ (quotientStack M iW) []
      (quotientStack M iD) = dBits
    exact (quotientRestart_update_stack_ne M S₁ iW iD [] hWD).trans hD₁
  have hR₂ : S₂ (quotientStack M iR) = rBits := by
    change Function.update S₁ (quotientStack M iW) []
      (quotientStack M iR) = rBits
    exact (quotientRestart_update_stack_ne M S₁ iW iR [] hWR).trans hR₁
  have hSeen₂ : S₂ (quotientStack M iSeen) = seenBits := by
    change Function.update S₁ (quotientStack M iW) []
      (quotientStack M iSeen) = seenBits
    exact (quotientRestart_update_stack_ne M S₁ iW iSeen [] hWSeen).trans hSeen₁

  have hR₃ : S₃ (quotientStack M iR) = rBits := by
    change Function.update S₂ (quotientStack M iD) []
      (quotientStack M iR) = rBits
    exact (quotientRestart_update_stack_ne M S₂ iD iR [] hDR).trans hR₂
  have hSeen₃ : S₃ (quotientStack M iSeen) = seenBits := by
    change Function.update S₂ (quotientStack M iD) []
      (quotientStack M iSeen) = seenBits
    exact (quotientRestart_update_stack_ne M S₂ iD iSeen [] hDSeen).trans hSeen₂

  have hSeen₄ : S₄ (quotientStack M iSeen) = seenBits := by
    change Function.update S₃ (quotientStack M iR) []
      (quotientStack M iSeen) = seenBits
    exact (quotientRestart_update_stack_ne M S₃ iR iSeen [] hRSeen).trans hSeen₃

  have hNRRun :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientClearDividendLabel)
          var := quotientEmbedState M state
          stk := S }
        { l := some (Sum.inr quotientClearWidthLabel)
          var := quotientEmbedState M none
          stk := S₁ } :=
    quotientClearStackStmt_reaches M
      (highBandMinFacQuotientProgram M) iNR
      quotientClearDividendLabel (Sum.inr quotientClearWidthLabel)
      S state nrBits hNR
      (highBandMinFacQuotientProgram_restartClearDividend M)

  have hWRun :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientClearWidthLabel)
          var := quotientEmbedState M none
          stk := S₁ }
        { l := some (Sum.inr quotientClearDivisorLabel)
          var := quotientEmbedState M none
          stk := S₂ } :=
    quotientClearStackStmt_reaches M
      (highBandMinFacQuotientProgram M) iW
      quotientClearWidthLabel (Sum.inr quotientClearDivisorLabel)
      S₁ none wBits hW₁
      (highBandMinFacQuotientProgram_restartClearWidth M)

  have hDRun :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientClearDivisorLabel)
          var := quotientEmbedState M none
          stk := S₂ }
        { l := some (Sum.inr quotientClearRemainderLabel)
          var := quotientEmbedState M none
          stk := S₃ } :=
    quotientClearStackStmt_reaches M
      (highBandMinFacQuotientProgram M) iD
      quotientClearDivisorLabel (Sum.inr quotientClearRemainderLabel)
      S₂ none dBits hD₂
      (highBandMinFacQuotientProgram_restartClearDivisor M)

  have hRRun :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientClearRemainderLabel)
          var := quotientEmbedState M none
          stk := S₃ }
        { l := some (Sum.inr quotientClearSeenLabel)
          var := quotientEmbedState M none
          stk := S₄ } :=
    quotientClearStackStmt_reaches M
      (highBandMinFacQuotientProgram M) iR
      quotientClearRemainderLabel (Sum.inr quotientClearSeenLabel)
      S₃ none rBits hR₃
      (highBandMinFacQuotientProgram_restartClearRemainder M)

  have hSeenRun :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientClearSeenLabel)
          var := quotientEmbedState M none
          stk := S₄ }
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := S₅ } :=
    quotientClearStackStmt_reaches M
      (highBandMinFacQuotientProgram M) iSeen
      quotientClearSeenLabel (Sum.inr (.inl (true, true)))
      S₄ none seenBits hSeen₄
      (highBandMinFacQuotientProgram_restartClearSeen M)

  exact hNRRun.trans
    (hWRun.trans
      (hDRun.trans
        (hRRun.trans hSeenRun)))

/-- The five-stack cleanup suffix preserves the next-input buffer and the
newly restored persistent cofactor. -/
theorem highBandMinFacQuotientRestartCleanup_preserves_buffers
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M)
    (nrBits wBits dBits rBits seenBits : List Bool)
    (hNR : S (quotientStack M ⟨sNR, by decide⟩) = nrBits)
    (hW : S (quotientStack M ⟨sW, by decide⟩) = wBits)
    (hD : S (quotientStack M ⟨sD, by decide⟩) = dBits)
    (hR : S (quotientStack M ⟨sR, by decide⟩) = rBits)
    (hSeen : S (quotientStack M ⟨sSEEN, by decide⟩) = seenBits) :
    (Function.update
      (Function.update
        (Function.update
          (Function.update
            (Function.update S
              (quotientStack M ⟨sNR, by decide⟩) [])
            (quotientStack M ⟨sW, by decide⟩) [])
          (quotientStack M ⟨sD, by decide⟩) [])
        (quotientStack M ⟨sR, by decide⟩) [])
      (quotientStack M ⟨sSEEN, by decide⟩) [])
      (nextInputBuffer M) = S (nextInputBuffer M) ∧
    (Function.update
      (Function.update
        (Function.update
          (Function.update
            (Function.update S
              (quotientStack M ⟨sNR, by decide⟩) [])
            (quotientStack M ⟨sW, by decide⟩) [])
          (quotientStack M ⟨sD, by decide⟩) [])
        (quotientStack M ⟨sR, by decide⟩) [])
      (quotientStack M ⟨sSEEN, by decide⟩) [])
      (persistentCofactor M) = S (persistentCofactor M) := by
  let iNR : Fin nStacks := ⟨sNR, by decide⟩
  let iW : Fin nStacks := ⟨sW, by decide⟩
  let iD : Fin nStacks := ⟨sD, by decide⟩
  let iR : Fin nStacks := ⟨sR, by decide⟩
  let iSeen : Fin nStacks := ⟨sSEEN, by decide⟩
  have h1 : Function.update S (quotientStack M iNR) []
      (nextInputBuffer M) = S (nextInputBuffer M) :=
    quotientRestart_update_next_ne M S iNR []
  have h2 : Function.update
      (Function.update S (quotientStack M iNR) [])
      (quotientStack M iW) [] (nextInputBuffer M) =
        Function.update S (quotientStack M iNR) [] (nextInputBuffer M) :=
    quotientRestart_update_next_ne M _ iW []
  have h3 : Function.update
      (Function.update (Function.update S (quotientStack M iNR) [])
        (quotientStack M iW) [])
      (quotientStack M iD) [] (nextInputBuffer M) =
        Function.update (Function.update S (quotientStack M iNR) [])
          (quotientStack M iW) [] (nextInputBuffer M) :=
    quotientRestart_update_next_ne M _ iD []
  have h4 : Function.update
      (Function.update (Function.update (Function.update S (quotientStack M iNR) [])
        (quotientStack M iW) []) (quotientStack M iD) [])
      (quotientStack M iR) [] (nextInputBuffer M) =
        Function.update (Function.update (Function.update S (quotientStack M iNR) [])
          (quotientStack M iW) []) (quotientStack M iD) [] (nextInputBuffer M) :=
    quotientRestart_update_next_ne M _ iR []
  have h5 : Function.update
      (Function.update (Function.update (Function.update (Function.update S
        (quotientStack M iNR) []) (quotientStack M iW) []) (quotientStack M iD) [])
        (quotientStack M iR) []) (quotientStack M iSeen) [] (nextInputBuffer M) =
        Function.update (Function.update (Function.update (Function.update S
          (quotientStack M iNR) []) (quotientStack M iW) []) (quotientStack M iD) [])
          (quotientStack M iR) [] (nextInputBuffer M) :=
    quotientRestart_update_next_ne M _ iSeen []
  have hc1 : Function.update S (quotientStack M iNR) []
      (persistentCofactor M) = S (persistentCofactor M) :=
    quotientRestart_update_cofactor_ne M S iNR []
  have hc2 : Function.update
      (Function.update S (quotientStack M iNR) [])
      (quotientStack M iW) [] (persistentCofactor M) =
        Function.update S (quotientStack M iNR) [] (persistentCofactor M) :=
    quotientRestart_update_cofactor_ne M _ iW []
  have hc3 : Function.update
      (Function.update (Function.update S (quotientStack M iNR) [])
        (quotientStack M iW) [])
      (quotientStack M iD) [] (persistentCofactor M) =
        Function.update (Function.update S (quotientStack M iNR) [])
          (quotientStack M iW) [] (persistentCofactor M) :=
    quotientRestart_update_cofactor_ne M _ iD []
  have hc4 : Function.update
      (Function.update (Function.update (Function.update S (quotientStack M iNR) [])
        (quotientStack M iW) []) (quotientStack M iD) [])
      (quotientStack M iR) [] (persistentCofactor M) =
        Function.update (Function.update (Function.update S (quotientStack M iNR) [])
          (quotientStack M iW) []) (quotientStack M iD) [] (persistentCofactor M) :=
    quotientRestart_update_cofactor_ne M _ iR []
  have hc5 : Function.update
      (Function.update (Function.update (Function.update (Function.update S
        (quotientStack M iNR) []) (quotientStack M iW) []) (quotientStack M iD) [])
        (quotientStack M iR) []) (quotientStack M iSeen) [] (persistentCofactor M) =
        Function.update (Function.update (Function.update (Function.update S
          (quotientStack M iNR) []) (quotientStack M iW) []) (quotientStack M iD) [])
          (quotientStack M iR) [] (persistentCofactor M) :=
    quotientRestart_update_cofactor_ne M _ iSeen []
  constructor
  · exact h5.trans (h4.trans (h3.trans (h2.trans h1)))
  · exact hc5.trans (hc4.trans (hc3.trans (hc2.trans hc1)))

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
