module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerStackClearRun

@[expose] public section

/-!
# Complete quotient-one terminal cleanup trace

Compose the six finite-table quotient-stack clearing phases in their actual
controller order, then use the terminal-buffer drain theorem to reach halt.
The result is a configuration-level execution theorem for the whole terminal
cleanup suffix of the combined minFac/quotient table.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- A cleanup update to quotient stack i does not affect a distinct quotient
stack j. -/
private theorem quotientTerminal_update_quotient_ne
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (i j : Fin nStacks) (bits : List Bool)
    (h : i ≠ j) :
    Function.update S (quotientStack M i) bits (quotientStack M j) =
      S (quotientStack M j) := by
  have hstack : quotientStack M i ≠ quotientStack M j := by
    intro hij
    exact h (quotientStack_injective M hij)
  exact Function.update_of_ne (Ne.symm hstack) bits S

/-- Every quotient-workspace update leaves the persistent next-input buffer
unchanged. -/
private theorem quotientTerminal_update_nextInput_ne
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (i : Fin nStacks) (bits : List Bool) :
    Function.update S (quotientStack M i) bits (nextInputBuffer M) =
      S (nextInputBuffer M) :=
  Function.update_of_ne
    (Ne.symm (quotientStack_ne_nextInput M i)) bits S

/-- Dispatch of the terminal `Dividend` clearing label. -/
private theorem highBandMinFacQuotientProgram_terminalClearDividend
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientTerminalClearDividendLabel) =
        quotientClearStackStmt M ⟨sNR, by decide⟩
          quotientTerminalClearDividendLabel
          (Sum.inr quotientTerminalClearWidthLabel) := rfl

/-- Dispatch of the terminal `Width` clearing label. -/
private theorem highBandMinFacQuotientProgram_terminalClearWidth
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientTerminalClearWidthLabel) =
        quotientClearStackStmt M ⟨sW, by decide⟩
          quotientTerminalClearWidthLabel
          (Sum.inr quotientTerminalClearDivisorLabel) := rfl

/-- Dispatch of the terminal `Divisor` clearing label. -/
private theorem highBandMinFacQuotientProgram_terminalClearDivisor
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientTerminalClearDivisorLabel) =
        quotientClearStackStmt M ⟨sD, by decide⟩
          quotientTerminalClearDivisorLabel
          (Sum.inr quotientTerminalClearRemainderLabel) := rfl

/-- Dispatch of the terminal `Remainder` clearing label. -/
private theorem highBandMinFacQuotientProgram_terminalClearRemainder
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientTerminalClearRemainderLabel) =
        quotientClearStackStmt M ⟨sR, by decide⟩
          quotientTerminalClearRemainderLabel
          (Sum.inr quotientTerminalClearSeenLabel) := rfl

/-- Dispatch of the terminal `Seen` clearing label. -/
private theorem highBandMinFacQuotientProgram_terminalClearSeen
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientTerminalClearSeenLabel) =
        quotientClearStackStmt M ⟨sSEEN, by decide⟩
          quotientTerminalClearSeenLabel
          (Sum.inr quotientTerminalClearBufferLabel) := rfl

/-- Dispatch of the terminal `Buffer` clearing label. -/
private theorem highBandMinFacQuotientProgram_terminalClearBuffer
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientTerminalClearBufferLabel) =
        quotientClearStackStmt M ⟨sQ, by decide⟩
          quotientTerminalClearBufferLabel
          (Sum.inr quotientTerminalClearNextInputLabel) := rfl

/-- The quotient-one terminal path clears sNR, sW, sD, sR, sSEEN, and sQ,
then drains the persistent next-input buffer. The factor accumulator and all
embedded minFac stacks are preserved throughout. -/
theorem highBandMinFacQuotientTerminalCleanup_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (state : Option Bool)
    (nrBits wBits dBits rBits seenBits qBits : List Bool)
    (bufferBits :
      List (QuotientLiftGlobalAlphabet M (nextInputBuffer M)))
    (hNR : S (quotientStack M ⟨sNR, by decide⟩) = nrBits)
    (hW : S (quotientStack M ⟨sW, by decide⟩) = wBits)
    (hD : S (quotientStack M ⟨sD, by decide⟩) = dBits)
    (hR : S (quotientStack M ⟨sR, by decide⟩) = rBits)
    (hSeen : S (quotientStack M ⟨sSEEN, by decide⟩) = seenBits)
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = qBits)
    (hBuffer : S (nextInputBuffer M) = bufferBits) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientTerminalClearDividendLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := none
        var := Sum.inr (.inl (.inr none))
        stk :=
          Function.update
            (Function.update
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
              (quotientStack M ⟨sQ, by decide⟩) [])
            (nextInputBuffer M) [] } := by
  let iNR : Fin nStacks := ⟨sNR, by decide⟩
  let iW : Fin nStacks := ⟨sW, by decide⟩
  let iD : Fin nStacks := ⟨sD, by decide⟩
  let iR : Fin nStacks := ⟨sR, by decide⟩
  let iSeen : Fin nStacks := ⟨sSEEN, by decide⟩
  let iQ : Fin nStacks := ⟨sQ, by decide⟩
  have hNRW : iNR ≠ iW := by decide
  have hNRD : iNR ≠ iD := by decide
  have hNRR : iNR ≠ iR := by decide
  have hNRSeen : iNR ≠ iSeen := by decide
  have hNRQ : iNR ≠ iQ := by decide
  have hWD : iW ≠ iD := by decide
  have hWR : iW ≠ iR := by decide
  have hWSeen : iW ≠ iSeen := by decide
  have hWQ : iW ≠ iQ := by decide
  have hDR : iD ≠ iR := by decide
  have hDSeen : iD ≠ iSeen := by decide
  have hDQ : iD ≠ iQ := by decide
  have hRSeen : iR ≠ iSeen := by decide
  have hRQ : iR ≠ iQ := by decide
  have hSeenQ : iSeen ≠ iQ := by decide
  let S₁ : QuotientTerminalCleanupStacks M :=
    Function.update S (quotientStack M iNR) []
  let S₂ : QuotientTerminalCleanupStacks M :=
    Function.update S₁ (quotientStack M iW) []
  let S₃ : QuotientTerminalCleanupStacks M :=
    Function.update S₂ (quotientStack M iD) []
  let S₄ : QuotientTerminalCleanupStacks M :=
    Function.update S₃ (quotientStack M iR) []
  let S₅ : QuotientTerminalCleanupStacks M :=
    Function.update S₄ (quotientStack M iSeen) []
  let S₆ : QuotientTerminalCleanupStacks M :=
    Function.update S₅ (quotientStack M iQ) []

  have hW₁ : S₁ (quotientStack M iW) = wBits := by
    change Function.update S (quotientStack M iNR) []
      (quotientStack M iW) = wBits
    exact (quotientTerminal_update_quotient_ne M S iNR iW [] hNRW).trans hW
  have hD₁ : S₁ (quotientStack M iD) = dBits := by
    change Function.update S (quotientStack M iNR) []
      (quotientStack M iD) = dBits
    exact (quotientTerminal_update_quotient_ne M S iNR iD [] hNRD).trans hD
  have hR₁ : S₁ (quotientStack M iR) = rBits := by
    change Function.update S (quotientStack M iNR) []
      (quotientStack M iR) = rBits
    exact (quotientTerminal_update_quotient_ne M S iNR iR [] hNRR).trans hR
  have hSeen₁ : S₁ (quotientStack M iSeen) = seenBits := by
    change Function.update S (quotientStack M iNR) []
      (quotientStack M iSeen) = seenBits
    exact (quotientTerminal_update_quotient_ne M S iNR iSeen [] hNRSeen).trans hSeen
  have hQ₁ : S₁ (quotientStack M iQ) = qBits := by
    change Function.update S (quotientStack M iNR) []
      (quotientStack M iQ) = qBits
    exact (quotientTerminal_update_quotient_ne M S iNR iQ [] hNRQ).trans hQ
  have hBuffer₁ : S₁ (nextInputBuffer M) = bufferBits := by
    change Function.update S (quotientStack M iNR) []
      (nextInputBuffer M) = bufferBits
    exact (quotientTerminal_update_nextInput_ne M S iNR []).trans hBuffer

  have hD₂ : S₂ (quotientStack M iD) = dBits := by
    change Function.update S₁ (quotientStack M iW) []
      (quotientStack M iD) = dBits
    exact (quotientTerminal_update_quotient_ne M S₁ iW iD [] hWD).trans hD₁
  have hR₂ : S₂ (quotientStack M iR) = rBits := by
    change Function.update S₁ (quotientStack M iW) []
      (quotientStack M iR) = rBits
    exact (quotientTerminal_update_quotient_ne M S₁ iW iR [] hWR).trans hR₁
  have hSeen₂ : S₂ (quotientStack M iSeen) = seenBits := by
    change Function.update S₁ (quotientStack M iW) []
      (quotientStack M iSeen) = seenBits
    exact (quotientTerminal_update_quotient_ne M S₁ iW iSeen [] hWSeen).trans hSeen₁
  have hQ₂ : S₂ (quotientStack M iQ) = qBits := by
    change Function.update S₁ (quotientStack M iW) []
      (quotientStack M iQ) = qBits
    exact (quotientTerminal_update_quotient_ne M S₁ iW iQ [] hWQ).trans hQ₁
  have hBuffer₂ : S₂ (nextInputBuffer M) = bufferBits := by
    change Function.update S₁ (quotientStack M iW) []
      (nextInputBuffer M) = bufferBits
    exact (quotientTerminal_update_nextInput_ne M S₁ iW []).trans hBuffer₁

  have hR₃ : S₃ (quotientStack M iR) = rBits := by
    change Function.update S₂ (quotientStack M iD) []
      (quotientStack M iR) = rBits
    exact (quotientTerminal_update_quotient_ne M S₂ iD iR [] hDR).trans hR₂
  have hSeen₃ : S₃ (quotientStack M iSeen) = seenBits := by
    change Function.update S₂ (quotientStack M iD) []
      (quotientStack M iSeen) = seenBits
    exact (quotientTerminal_update_quotient_ne M S₂ iD iSeen [] hDSeen).trans hSeen₂
  have hQ₃ : S₃ (quotientStack M iQ) = qBits := by
    change Function.update S₂ (quotientStack M iD) []
      (quotientStack M iQ) = qBits
    exact (quotientTerminal_update_quotient_ne M S₂ iD iQ [] hDQ).trans hQ₂
  have hBuffer₃ : S₃ (nextInputBuffer M) = bufferBits := by
    change Function.update S₂ (quotientStack M iD) []
      (nextInputBuffer M) = bufferBits
    exact (quotientTerminal_update_nextInput_ne M S₂ iD []).trans hBuffer₂

  have hSeen₄ : S₄ (quotientStack M iSeen) = seenBits := by
    change Function.update S₃ (quotientStack M iR) []
      (quotientStack M iSeen) = seenBits
    exact (quotientTerminal_update_quotient_ne M S₃ iR iSeen [] hRSeen).trans hSeen₃
  have hQ₄ : S₄ (quotientStack M iQ) = qBits := by
    change Function.update S₃ (quotientStack M iR) []
      (quotientStack M iQ) = qBits
    exact (quotientTerminal_update_quotient_ne M S₃ iR iQ [] hRQ).trans hQ₃
  have hBuffer₄ : S₄ (nextInputBuffer M) = bufferBits := by
    change Function.update S₃ (quotientStack M iR) []
      (nextInputBuffer M) = bufferBits
    exact (quotientTerminal_update_nextInput_ne M S₃ iR []).trans hBuffer₃

  have hQ₅ : S₅ (quotientStack M iQ) = qBits := by
    change Function.update S₄ (quotientStack M iSeen) []
      (quotientStack M iQ) = qBits
    exact (quotientTerminal_update_quotient_ne M S₄ iSeen iQ [] hSeenQ).trans hQ₄
  have hBuffer₅ : S₅ (nextInputBuffer M) = bufferBits := by
    change Function.update S₄ (quotientStack M iSeen) []
      (nextInputBuffer M) = bufferBits
    exact (quotientTerminal_update_nextInput_ne M S₄ iSeen []).trans hBuffer₄

  have hBuffer₆ : S₆ (nextInputBuffer M) = bufferBits := by
    change Function.update S₅ (quotientStack M iQ) []
      (nextInputBuffer M) = bufferBits
    exact (quotientTerminal_update_nextInput_ne M S₅ iQ []).trans hBuffer₅

  have hNRRun :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientTerminalClearDividendLabel)
          var := quotientEmbedState M state
          stk := S }
        { l := some (Sum.inr quotientTerminalClearWidthLabel)
          var := quotientEmbedState M none
          stk := S₁ } :=
    quotientClearStackStmt_reaches M
      (highBandMinFacQuotientProgram M) iNR
      quotientTerminalClearDividendLabel
      (Sum.inr quotientTerminalClearWidthLabel)
      S state nrBits hNR (highBandMinFacQuotientProgram_terminalClearDividend M)

  have hWRun :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientTerminalClearWidthLabel)
          var := quotientEmbedState M none
          stk := S₁ }
        { l := some (Sum.inr quotientTerminalClearDivisorLabel)
          var := quotientEmbedState M none
          stk := S₂ } :=
    quotientClearStackStmt_reaches M
      (highBandMinFacQuotientProgram M) iW
      quotientTerminalClearWidthLabel
      (Sum.inr quotientTerminalClearDivisorLabel)
      S₁ none wBits hW₁ (highBandMinFacQuotientProgram_terminalClearWidth M)

  have hDRun :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientTerminalClearDivisorLabel)
          var := quotientEmbedState M none
          stk := S₂ }
        { l := some (Sum.inr quotientTerminalClearRemainderLabel)
          var := quotientEmbedState M none
          stk := S₃ } :=
    quotientClearStackStmt_reaches M
      (highBandMinFacQuotientProgram M) iD
      quotientTerminalClearDivisorLabel
      (Sum.inr quotientTerminalClearRemainderLabel)
      S₂ none dBits hD₂ (highBandMinFacQuotientProgram_terminalClearDivisor M)

  have hRRun :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientTerminalClearRemainderLabel)
          var := quotientEmbedState M none
          stk := S₃ }
        { l := some (Sum.inr quotientTerminalClearSeenLabel)
          var := quotientEmbedState M none
          stk := S₄ } :=
    quotientClearStackStmt_reaches M
      (highBandMinFacQuotientProgram M) iR
      quotientTerminalClearRemainderLabel
      (Sum.inr quotientTerminalClearSeenLabel)
      S₃ none rBits hR₃ (highBandMinFacQuotientProgram_terminalClearRemainder M)

  have hSeenRun :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientTerminalClearSeenLabel)
          var := quotientEmbedState M none
          stk := S₄ }
        { l := some (Sum.inr quotientTerminalClearBufferLabel)
          var := quotientEmbedState M none
          stk := S₅ } :=
    quotientClearStackStmt_reaches M
      (highBandMinFacQuotientProgram M) iSeen
      quotientTerminalClearSeenLabel
      (Sum.inr quotientTerminalClearBufferLabel)
      S₄ none seenBits hSeen₄ (highBandMinFacQuotientProgram_terminalClearSeen M)

  have hQRun :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientTerminalClearBufferLabel)
          var := quotientEmbedState M none
          stk := S₅ }
        { l := some (Sum.inr quotientTerminalClearNextInputLabel)
          var := quotientEmbedState M none
          stk := S₆ } :=
    quotientClearStackStmt_reaches M
      (highBandMinFacQuotientProgram M) iQ
      quotientTerminalClearBufferLabel
      (Sum.inr quotientTerminalClearNextInputLabel)
      S₅ none qBits hQ₅ (highBandMinFacQuotientProgram_terminalClearBuffer M)

  have hBufferRun :=
    highBandMinFacQuotientTerminalBuffer_reaches
      M S₆ none bufferBits hBuffer₆

  exact hNRRun.trans
    (hWRun.trans
      (hDRun.trans
        (hRRun.trans
          (hSeenRun.trans
            (hQRun.trans hBufferRun)))))

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
