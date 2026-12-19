module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2Halting

@[expose] public section

/-!
# Persistent factor-accumulator semantics

The combined machine saves each minimum-factor output as a delimiter followed
by its MSB-first binary encoding. New factors are pushed in front of older
ones. This module makes that exact stack representation explicit and proves
that the quotient setup and nonterminal restart suffix preserve it.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2Accumulator

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2PostDivision
open HighBandBinaryQuotientTM2RestartIteration
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2SetupSourceInput

/-- The factor-accumulator chunk written by one completed minFac call:
a delimiter followed by the factor's MSB-first binary word. -/
def quotientFactorAccumulatorChunk
    (M : HighBandMinFacMachine) (factor : ℕ) :
    List (QuotientLiftGlobalAlphabet M (factorAccumulator M)) :=
  none :: quotientFactorAccumulatorWord M
    (Computability.encodeNat factor).reverse

/-- Stack representation of a list of extracted factors, in stack order
(newest factor first). -/
def quotientFactorAccumulatorEncoding
    (M : HighBandMinFacMachine) :
    List ℕ → List (QuotientLiftGlobalAlphabet M (factorAccumulator M))
  | [] => []
  | factor :: factors =>
      quotientFactorAccumulatorChunk M factor ++
        quotientFactorAccumulatorEncoding M factors

@[simp] theorem quotientFactorAccumulatorEncoding_nil
    (M : HighBandMinFacMachine) :
    quotientFactorAccumulatorEncoding M [] = [] := rfl

@[simp] theorem quotientFactorAccumulatorEncoding_cons
    (M : HighBandMinFacMachine) (factor : ℕ) (factors : List ℕ) :
    quotientFactorAccumulatorEncoding M (factor :: factors) =
      quotientFactorAccumulatorChunk M factor ++
        quotientFactorAccumulatorEncoding M factors := rfl

/-- Saving the canonical minFac encoding prepends exactly one factor chunk
to a previously well-formed accumulator. -/
theorem quotientSaveFactorRunStacks_accumulator_encoding
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factor : ℕ) (factors : List ℕ)
    (hAccumulator :
      S (factorAccumulator M) =
        quotientFactorAccumulatorEncoding M factors) :
    quotientSaveFactorRunStacks M S (Computability.encodeNat factor)
        (factorAccumulator M) =
      quotientFactorAccumulatorEncoding M (factor :: factors) := by
  rw [quotientSaveFactorRunStacks_accumulator, hAccumulator]
  first
  | rfl
  | simp [quotientFactorAccumulatorChunk, quotientFactorAccumulatorEncoding]

/-- The setup phases after factor-save (alignment, width restoration, and
divisor transfer) leave the persistent accumulator untouched. -/
theorem quotientSetupAtDivision_preserves_factorAccumulator
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (width : ℕ) :
    quotientSetupAtDivision M S factorBits width (factorAccumulator M) =
      quotientSaveFactorRunStacks M S factorBits (factorAccumulator M) := by
  classical
  unfold quotientSetupAtDivision
  have hAlign :=
    quotientAlignRunStacks_preserves M
      (quotientSaveFactorRunStacks M S factorBits) width factorBits.length
      (factorAccumulator M)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
  have hRestore :=
    quotientRestoreWidthRunStacks_preserves M
      (quotientAlignRunStacks M
        (quotientSaveFactorRunStacks M S factorBits) width factorBits.length)
      width (factorAccumulator M)
      (by intro h; cases h)
      (by intro h; cases h)
  have hTransfer :=
    HighBandBinaryQuotientTM2SetupSourceInput.quotientTransferDivisorRunStacks_preserves M
      (quotientRestoreWidthRunStacks M width
        (quotientAlignRunStacks M
          (quotientSaveFactorRunStacks M S factorBits) width factorBits.length))
      factorBits.reverse (factorAccumulator M)
      (by intro h; cases h)
      (by intro h; cases h)
  exact hTransfer.trans (hRestore.trans hAlign)

/-- Replacing the sixteen quotient stacks by the source program's final
stacks does not change the persistent factor accumulator. -/
theorem quotientResultWrapperStacks_factorAccumulator
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (source : Stacks) :
    quotientResultWrapperStacks M base source (factorAccumulator M) =
      base (factorAccumulator M) := by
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

/-- Streaming quotient bits does not alter the factor accumulator. -/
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

/-- Restoring the cofactor from scratch does not alter the factor
accumulator. -/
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

/-- The five-work-stack cleanup leaves the factor accumulator unchanged. -/
theorem quotientFiveStackCleanupSnapshot_preserves_factorAccumulator
    (M : HighBandMinFacMachine) (S : QuotientCleanupStacks M) :
    quotientFiveStackCleanupSnapshot M S (factorAccumulator M) =
      S (factorAccumulator M) := by
  classical
  unfold quotientFiveStackCleanupSnapshot
  have hNR :
      quotientStack M quotientDividendIndex ≠ factorAccumulator M := by
    intro h
    cases h
  have hW :
      quotientStack M quotientWidthIndex ≠ factorAccumulator M := by
    intro h
    cases h
  have hD :
      quotientStack M quotientDivisorIndex ≠ factorAccumulator M := by
    intro h
    cases h
  have hR :
      quotientStack M quotientRemainderIndex ≠ factorAccumulator M := by
    intro h
    cases h
  have hSeen :
      quotientStack M quotientSeenIndex ≠ factorAccumulator M := by
    intro h
    cases h
  exact (Function.update_of_ne (Ne.symm hSeen) _ _).trans
    ((Function.update_of_ne (Ne.symm hR) _ _).trans
      ((Function.update_of_ne (Ne.symm hD) _ _).trans
        ((Function.update_of_ne (Ne.symm hW) _ _).trans
          (Function.update_of_ne (Ne.symm hNR) _ _))))

/-- The complete stream/restore/cleanup suffix preserves the persistent
factor accumulator. -/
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

/-- Even dispatch seeds only sOUT, next-input, and sQ, so it preserves the
factor accumulator. -/
theorem quotientEvenNonterminalDispatchStacks_preserves_factorAccumulator
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientEvenNonterminalDispatchStacks M S bits (factorAccumulator M) =
      S (factorAccumulator M) := by
  classical
  unfold quotientEvenNonterminalDispatchStacks
  have hOut :
      quotientStack M quotientOutputIndex ≠ factorAccumulator M := by
    intro h
    cases h
  have hQ :
      quotientStack M quotientQIndex ≠ factorAccumulator M := by
    intro h
    cases h
  have hNext : nextInputBuffer M ≠ factorAccumulator M := by
    intro h
    cases h
  exact (Function.update_of_ne (Ne.symm hQ) _ _).trans
    ((Function.update_of_ne (Ne.symm hNext) _ _).trans
      (Function.update_of_ne (Ne.symm hOut) _ _))

/-- The odd dispatch's six snapshot updates likewise leave the factor
accumulator intact. -/
theorem quotientOddAfterSecondScratchPush_preserves_factorAccumulator
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientOddAfterSecondScratchPush M S bit bits
      (factorAccumulator M) = S (factorAccumulator M) := by
  classical
  unfold quotientOddAfterSecondScratchPush quotientOddAfterSecondBufferPush
    quotientOddAfterSecondPop quotientOddAfterFirstScratchPush
    quotientOddAfterFirstBufferPush quotientOddAfterFirstPop
  have hOut :
      quotientStack M quotientOutputIndex ≠ factorAccumulator M := by
    intro h
    cases h
  have hQ :
      quotientStack M quotientQIndex ≠ factorAccumulator M := by
    intro h
    cases h
  have hNext : nextInputBuffer M ≠ factorAccumulator M := by
    intro h
    cases h
  exact (Function.update_of_ne (Ne.symm hQ) _ _).trans
    ((Function.update_of_ne (Ne.symm hNext) _ _).trans
      ((Function.update_of_ne (Ne.symm hOut) _ _).trans
        ((Function.update_of_ne (Ne.symm hQ) _ _).trans
          ((Function.update_of_ne (Ne.symm hNext) _ _).trans
            (Function.update_of_ne (Ne.symm hOut) _ _)))))

end HighBandBinaryQuotientTM2Accumulator
end ThreeTen
end DirichletDivisor
