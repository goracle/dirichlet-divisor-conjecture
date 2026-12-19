module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2InitialInput
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2PostDivisionArithmetic
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2SetupSourceInput

@[expose] public section

/-!
# Reset invariant for a repeated quotient/minFac round

A nonterminal quotient result is streamed into the next-input buffer and a
scratch stack, restored into the persistent cofactor, and followed by the
five-stack cleanup. This module proves that these phases reset all sixteen
reserved quotient stacks, provided the quotient source began with its usual
complete input contract.

The result is the missing stack-state part of a round-to-round induction.
The input/cofactor words and the persistent factor accumulator are intentionally
left untouched by the quotient-workspace reset theorem.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2RestartIteration

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientExec
open HighBandBinaryQuotientComposition
open HighBandBinaryQuotientTM2PostDivision
open HighBandBinaryQuotientTM2PostDivisionArithmetic
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2SetupSourceInput
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2MinFacCall
open HighBandBinaryQuotientTM2FactorRound

/-- Pushing one factor chunk (delimiter, then the MSB-first word) onto an accumulator word. -/
abbrev quotientFactorAccumulatorPush (M : HighBandMinFacMachine) (bits : List Bool)
    (acc : List (QuotientLiftGlobalAlphabet M (factorAccumulator M))) :
    List (QuotientLiftGlobalAlphabet M (factorAccumulator M)) :=
  none :: (quotientFactorAccumulatorWord M bits ++ acc)

abbrev quotientWidthIndex : Fin nStacks := ⟨sW, by decide⟩
abbrev quotientCountIndex : Fin nStacks := ⟨sCNT, by decide⟩
abbrev quotientDividendIndex : Fin nStacks := ⟨sNR, by decide⟩
abbrev quotientDivisorIndex : Fin nStacks := ⟨sD, by decide⟩
abbrev quotientRemainderIndex : Fin nStacks := ⟨sR, by decide⟩
abbrev quotientDividendCopyIndex : Fin nStacks := ⟨sNT, by decide⟩
abbrev quotientPreviousIndex : Fin nStacks := ⟨sPREV, by decide⟩
abbrev quotientBorrowIndex : Fin nStacks := ⟨sBOR, by decide⟩
abbrev quotientShiftedIndex : Fin nStacks := ⟨sS, by decide⟩
abbrev quotientCandidateIndex : Fin nStacks := ⟨sX, by decide⟩
abbrev quotientDifferenceIndex : Fin nStacks := ⟨sDT, by decide⟩
abbrev quotientTemporaryIndex : Fin nStacks := ⟨sTMP, by decide⟩
abbrev quotientQIndex : Fin nStacks := ⟨sQ, by decide⟩
abbrev quotientQMSBIndex : Fin nStacks := ⟨sQMSB, by decide⟩
abbrev quotientOutputIndex : Fin nStacks := ⟨sOUT, by decide⟩
abbrev quotientSeenIndex : Fin nStacks := ⟨sSEEN, by decide⟩

/-- The source quotient's post-division work ledger. Every stack other than
the divisor, width, dividend, remainder, and quotient stream is empty after
long division; trimming then empties both quotient stacks and leaves only the
canonical result on sOUT and the seen-flag scratch. -/
theorem highBandBinaryQuotient_exec_restart_work_empty
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (hInput : HighBandBinaryQuotientInput w d marks bits S) :
    (binaryQuotientProgram.exec S) sCNT = []
      ∧ (binaryQuotientProgram.exec S) sTMP = []
      ∧ (binaryQuotientProgram.exec S) sNT = []
      ∧ (binaryQuotientProgram.exec S) sPREV = []
      ∧ (binaryQuotientProgram.exec S) sBOR = []
      ∧ (binaryQuotientProgram.exec S) sDT = []
      ∧ (binaryQuotientProgram.exec S) sS = []
      ∧ (binaryQuotientProgram.exec S) sX = []
      ∧ (binaryQuotientProgram.exec S) sQ = []
      ∧ (binaryQuotientProgram.exec S) sQMSB = [] := by
  classical
  let S₁ : Stacks := binaryLongDivision.exec S
  have hlong :=
    highBandBinaryQuotient_binaryLongDivision_exec
      w d marks bits S
      hInput.widthPos hInput.divisorPos hInput.divisorBound
      hInput.marksWidth hInput.widthStack hInput.dividendStack
      hInput.divisorStack hInput.remainderEmpty hInput.countEmpty
      hInput.temporaryEmpty hInput.dividendCopyEmpty
      hInput.previousBitEmpty hInput.borrowEmpty hInput.differenceEmpty
      hInput.shiftedEmpty hInput.candidateEmpty hInput.quotientEmpty
  dsimp only at hlong
  rcases hlong with
    ⟨_hNR, _hR, _hD, hQ, _hW, hCNT, hTMP, hNT, hPREV,
      hBOR, hDT, hShift, hX⟩

  have hQMSBLong : S₁ sQMSB = [] := by
    calc
      S₁ sQMSB = S sQMSB :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          binaryLongDivision S sQMSB (by decide)
      _ = [] := hInput.quotientMSBEmpty
  have hOUTLong : S₁ sOUT = [] := by
    calc
      S₁ sOUT = S sOUT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          binaryLongDivision S sOUT (by decide)
      _ = [] := hInput.outputEmpty
  have hSEENLong : S₁ sSEEN = [] := by
    calc
      S₁ sSEEN = S sSEEN :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          binaryLongDivision S sSEEN (by decide)
      _ = [] := hInput.seenEmpty

  have hstrip :=
    highBandBinaryQuotient_strip_exec S₁
      (highBandBinaryDivStream d 0 bits).1.reverse
      hQ hQMSBLong hSEENLong hOUTLong
  dsimp only at hstrip

  have hCNT' :
      (stripQuotient.exec S₁) sCNT = [] := by
    calc
      (stripQuotient.exec S₁) sCNT = S₁ sCNT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sCNT (by decide)
      _ = [] := hCNT
  have hTMP' :
      (stripQuotient.exec S₁) sTMP = [] := by
    calc
      (stripQuotient.exec S₁) sTMP = S₁ sTMP :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sTMP (by decide)
      _ = [] := hTMP
  have hNT' :
      (stripQuotient.exec S₁) sNT = [] := by
    calc
      (stripQuotient.exec S₁) sNT = S₁ sNT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sNT (by decide)
      _ = [] := hNT
  have hPREV' :
      (stripQuotient.exec S₁) sPREV = [] := by
    calc
      (stripQuotient.exec S₁) sPREV = S₁ sPREV :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sPREV (by decide)
      _ = [] := hPREV
  have hBOR' :
      (stripQuotient.exec S₁) sBOR = [] := by
    calc
      (stripQuotient.exec S₁) sBOR = S₁ sBOR :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sBOR (by decide)
      _ = [] := hBOR
  have hDT' :
      (stripQuotient.exec S₁) sDT = [] := by
    calc
      (stripQuotient.exec S₁) sDT = S₁ sDT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sDT (by decide)
      _ = [] := hDT
  have hShift' :
      (stripQuotient.exec S₁) sS = [] := by
    calc
      (stripQuotient.exec S₁) sS = S₁ sS :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sS (by decide)
      _ = [] := hShift
  have hX' :
      (stripQuotient.exec S₁) sX = [] := by
    calc
      (stripQuotient.exec S₁) sX = S₁ sX :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sX (by decide)
      _ = [] := hX

  change
    (stripQuotient.exec S₁) sCNT = []
      ∧ (stripQuotient.exec S₁) sTMP = []
      ∧ (stripQuotient.exec S₁) sNT = []
      ∧ (stripQuotient.exec S₁) sPREV = []
      ∧ (stripQuotient.exec S₁) sBOR = []
      ∧ (stripQuotient.exec S₁) sDT = []
      ∧ (stripQuotient.exec S₁) sS = []
      ∧ (stripQuotient.exec S₁) sX = []
      ∧ (stripQuotient.exec S₁) sQ = []
      ∧ (stripQuotient.exec S₁) sQMSB = []
  exact ⟨hCNT', hTMP', hNT', hPREV', hBOR', hDT', hShift', hX',
    hstrip.1, hstrip.2.1⟩

/-- Exhausting the output stream leaves sOUT empty. -/
theorem quotientPrepareNextInputLoopRunStacks_out
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits : List Bool) :
    quotientPrepareNextInputLoopRunStacks M S bits
      (quotientStreamOutStack M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientStreamOutStack M) []
        (quotientStreamOutStack M) = []
      exact Function.update_self _ _ _
  | cons bit bits ih =>
      change quotientPrepareNextInputLoopRunStacks M
        (quotientPrepareNextInputLoopPushStacks M S bit bits) bits
        (quotientStreamOutStack M) = []
      exact ih (quotientPrepareNextInputLoopPushStacks M S bit bits)

/-- Streaming leaves every reserved quotient stack other than sOUT, sQ, and
the persistent buffers unchanged. -/
theorem quotientPrepareNextInputLoopRunStacks_preserves_quotient
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits : List Bool) (i : Fin nStacks)
    (hOut : i ≠ quotientStreamOutIndex)
    (hScratch : i ≠ quotientStreamScratchIndex) :
    quotientPrepareNextInputLoopRunStacks M S bits
      (quotientStack M i) = S (quotientStack M i) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOutStack :
      quotientStack M i ≠ quotientStreamOutStack M := by
    intro h
    exact hOut (quotientStack_injective M h)
  have hScratchStack :
      quotientStack M i ≠ quotientStreamScratchStack M := by
    intro h
    exact hScratch (quotientStack_injective M h)
  have hNextStack := quotientStack_ne_nextInput M i
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientStreamOutStack M) []
        (quotientStack M i) = S (quotientStack M i)
      exact Function.update_of_ne hOutStack [] S
  | cons bit bits ih =>
      change quotientPrepareNextInputLoopRunStacks M
        (quotientPrepareNextInputLoopPushStacks M S bit bits) bits
        (quotientStack M i) = S (quotientStack M i)
      rw [ih]
      dsimp [quotientPrepareNextInputLoopPushStacks]
      exact (Function.update_of_ne hScratchStack _ _).trans
        ((Function.update_of_ne hNextStack _ _).trans
          (Function.update_of_ne hOutStack _ _))

/-- Exhausting the cofactor-restoration loop leaves its scratch stack empty. -/
theorem quotientRestoreCofactorRunStacks_scratch
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M) (bits : List Bool) :
    quotientRestoreCofactorRunStacks M S bits
      (quotientRestoreScratchStack M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientRestoreScratchStack M) []
        (quotientRestoreScratchStack M) = []
      exact Function.update_self _ _ _
  | cons bit bits ih =>
      change quotientRestoreCofactorRunStacks M
        (quotientRestoreCofactorPushStacks M S bit bits) bits
        (quotientRestoreScratchStack M) = []
      exact ih (quotientRestoreCofactorPushStacks M S bit bits)

/-- Cofactor restoration preserves every quotient stack except its own
scratch stack; the persistent cofactor is disjoint from the quotient region. -/
theorem quotientRestoreCofactorRunStacks_preserves_quotient
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (bits : List Bool) (i : Fin nStacks)
    (hScratch : i ≠ quotientStreamScratchIndex) :
    quotientRestoreCofactorRunStacks M S bits
      (quotientStack M i) = S (quotientStack M i) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hScratchStack :
      quotientStack M i ≠ quotientRestoreScratchStack M := by
    intro h
    exact hScratch (quotientStack_injective M h)
  have hCofactorStack := quotientStack_ne_persistentCofactor M i
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientRestoreScratchStack M) []
        (quotientStack M i) = S (quotientStack M i)
      exact Function.update_of_ne hScratchStack [] S
  | cons bit bits ih =>
      change quotientRestoreCofactorRunStacks M
        (quotientRestoreCofactorPushStacks M S bit bits) bits
        (quotientStack M i) = S (quotientStack M i)
      rw [ih]
      dsimp [quotientRestoreCofactorPushStacks]
      exact (Function.update_of_ne hCofactorStack _ _).trans
        (Function.update_of_ne hScratchStack _ _)

private theorem quotientStreamOut_ne_minFac
    (M : HighBandMinFacMachine) (k : M.machine.tm.K) :
    quotientStreamOutStack M ≠ Sum.inl k := by
  intro h
  cases h

private theorem quotientStreamScratch_ne_minFac
    (M : HighBandMinFacMachine) (k : M.machine.tm.K) :
    quotientStreamScratchStack M ≠ Sum.inl k := by
  intro h
  cases h

private theorem quotientNextInput_ne_minFac
    (M : HighBandMinFacMachine) (k : M.machine.tm.K) :
    nextInputBuffer M ≠ Sum.inl k := by
  intro h
  cases h

private theorem quotientRestoreScratch_ne_minFac
    (M : HighBandMinFacMachine) (k : M.machine.tm.K) :
    quotientRestoreScratchStack M ≠ Sum.inl k := by
  intro h
  cases h

private theorem quotientRestoreCofactor_ne_minFac
    (M : HighBandMinFacMachine) (k : M.machine.tm.K) :
    quotientRestoreCofactorStack M ≠ Sum.inl k := by
  intro h
  cases h

/-- One factor-save iteration preserves every stack outside its four
resources: minFac output, factor accumulator, divisor scratch, and count. -/
theorem quotientSaveFactorPushStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hOut : k ≠ quotientFactorOutputStack M)
    (hAcc : k ≠ factorAccumulator M)
    (hQ : k ≠ quotientStack M quotientFactorQIndex)
    (hCount : k ≠ quotientStack M quotientFactorCountIndex) :
    quotientSaveFactorPushStacks M S bit bits k = S k := by
  classical
  unfold quotientSaveFactorPushStacks
  simp [Function.update_of_ne, hOut, hAcc, hQ, hCount]

/-- The factor-save delimiter preserves every stack other than output and
accumulator. -/
theorem quotientSaveFactorDoneStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (k : HighBandMinFacQuotientStackIndex M)
    (hOut : k ≠ quotientFactorOutputStack M)
    (hAcc : k ≠ factorAccumulator M) :
    quotientSaveFactorDoneStacks M S k = S k := by
  classical
  unfold quotientSaveFactorDoneStacks
  exact (Function.update_of_ne hAcc _ _).trans
    (Function.update_of_ne hOut _ _)

/-- The complete factor-save loop preserves every stack outside its four
resources. -/
theorem quotientSaveFactorRunStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hOut : k ≠ quotientFactorOutputStack M)
    (hAcc : k ≠ factorAccumulator M)
    (hQ : k ≠ quotientStack M quotientFactorQIndex)
    (hCount : k ≠ quotientStack M quotientFactorCountIndex) :
    quotientSaveFactorRunStacks M S bits k = S k := by
  classical
  induction bits generalizing S with
  | nil =>
      exact quotientSaveFactorDoneStacks_preserves M S k hOut hAcc
  | cons bit bits ih =>
      change quotientSaveFactorRunStacks M
          (quotientSaveFactorPushStacks M S bit bits) bits k = S k
      rw [ih]
      exact quotientSaveFactorPushStacks_preserves M S bit bits k
        hOut hAcc hQ hCount

/-- A divisor-transfer iteration preserves any stack outside sQ and sD. -/
theorem quotientTransferDivisorPushStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hQ : k ≠ quotientTransferQStack M)
    (hD : k ≠ quotientTransferDStack M) :
    quotientTransferDivisorPushStacks M S bit bits k = S k := by
  classical
  unfold quotientTransferDivisorPushStacks
  exact (Function.update_of_ne hD _ _).trans
    (Function.update_of_ne hQ _ _)

/-- Divisor-transfer exhaustion clears sQ and leaves every other stack
unchanged. -/
theorem quotientTransferDivisorDoneStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (k : HighBandMinFacQuotientStackIndex M)
    (hQ : k ≠ quotientTransferQStack M) :
    quotientTransferDivisorDoneStacks M S k = S k := by
  classical
  unfold quotientTransferDivisorDoneStacks
  exact Function.update_of_ne hQ _ _

/-- The full divisor-transfer loop preserves every stack outside sQ and sD. -/
theorem quotientTransferDivisorRunStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hQ : k ≠ quotientTransferQStack M)
    (hD : k ≠ quotientTransferDStack M) :
    quotientTransferDivisorRunStacks M S bits k = S k := by
  induction bits generalizing S with
  | nil =>
      exact quotientTransferDivisorDoneStacks_preserves M S k hQ
  | cons bit bits ih =>
      change quotientTransferDivisorRunStacks M
          (quotientTransferDivisorPushStacks M S bit bits) bits k = S k
      rw [ih]
      exact quotientTransferDivisorPushStacks_preserves M S bit bits k hQ hD

/-- The four-stage division setup leaves the persistent cofactor buffer
unchanged. -/
theorem quotientSetupAtDivision_preserves_persistentCofactor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (width : ℕ) :
    quotientSetupAtDivision M S factorBits width
        (persistentCofactor M) =
      S (persistentCofactor M) := by
  classical
  unfold quotientSetupAtDivision
  have hSave :=
    quotientSaveFactorRunStacks_preserves M S factorBits
      (persistentCofactor M)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
  have hAlign :=
    quotientAlignRunStacks_preserves M
      (quotientSaveFactorRunStacks M S factorBits) width factorBits.length
      (persistentCofactor M)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
  have hRestore :=
    quotientRestoreWidthRunStacks_preserves M
      (quotientAlignRunStacks M
        (quotientSaveFactorRunStacks M S factorBits) width factorBits.length)
      width (persistentCofactor M)
      (by intro h; cases h)
      (by intro h; cases h)
  have hTransfer :=
    quotientTransferDivisorRunStacks_preserves M
      (quotientRestoreWidthRunStacks M width
        (quotientAlignRunStacks M
          (quotientSaveFactorRunStacks M S factorBits) width factorBits.length))
      factorBits.reverse (persistentCofactor M)
      (by intro h; cases h)
      (by intro h; cases h)
  exact hTransfer.trans (hRestore.trans (hAlign.trans hSave))

/-- Factor-save consumes the minFac output stack but preserves every
other original minFac stack. -/
theorem quotientSaveFactorRunStacks_preserves_minFac
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bits : List Bool) (k : M.machine.tm.K)
    (hk : k ≠ M.machine.tm.k₁) :
    quotientSaveFactorRunStacks M S bits (Sum.inl k) = S (Sum.inl k) := by
  classical
  have hOut : Sum.inl k ≠ quotientFactorOutputStack M := by
    intro h
    injection h with h'
    exact hk h'
  have hAcc : Sum.inl k ≠ factorAccumulator M := by
    intro h
    cases h
  have hQ : Sum.inl k ≠ quotientStack M quotientFactorQIndex := by
    intro h
    cases h
  have hCount : Sum.inl k ≠ quotientStack M quotientFactorCountIndex := by
    intro h
    cases h
  exact quotientSaveFactorRunStacks_preserves
    M S bits (Sum.inl k) hOut hAcc hQ hCount

/-- The four-stage setup leaves the original minFac stacks in the state
produced by factor-save. -/
theorem quotientSetupAtDivision_preserves_minFac
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (width : ℕ)
    (k : M.machine.tm.K) :
    quotientSetupAtDivision M S factorBits width (Sum.inl k) =
      quotientSaveFactorRunStacks M S factorBits (Sum.inl k) := by
  classical
  unfold quotientSetupAtDivision
  calc
    quotientTransferDivisorRunStacks M
        (quotientRestoreWidthRunStacks M width
          (quotientAlignRunStacks M
            (quotientSaveFactorRunStacks M S factorBits)
            width factorBits.length))
        factorBits.reverse (Sum.inl k) =
      quotientRestoreWidthRunStacks M width
        (quotientAlignRunStacks M
          (quotientSaveFactorRunStacks M S factorBits)
          width factorBits.length) (Sum.inl k) := by
        apply quotientTransferDivisorRunStacks_preserves
        · intro h
          cases h
        · intro h
          cases h
    _ = quotientAlignRunStacks M
          (quotientSaveFactorRunStacks M S factorBits)
          width factorBits.length (Sum.inl k) := by
        apply quotientRestoreWidthRunStacks_preserves
        · intro h
          cases h
        · intro h
          cases h
    _ = quotientSaveFactorRunStacks M S factorBits (Sum.inl k) := by
        apply quotientAlignRunStacks_preserves
        · intro h
          cases h
        · intro h
          cases h
        · intro h
          cases h
        · intro h
          cases h

/-- If the minFac call has left all non-output stacks empty, the setup
factor-save phase drains the output too, so every embedded minFac stack is
empty at quotient entry. -/
theorem quotientSetupAtDivision_minFacStacks_empty
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (width : ℕ)
    (hOther : ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₁ →
      S (Sum.inl k) = []) :
    ∀ k : M.machine.tm.K,
      quotientSetupAtDivision M S factorBits width (Sum.inl k) = [] := by
  intro k
  by_cases hk : k = M.machine.tm.k₁
  · subst k
    rw [quotientSetupAtDivision_preserves_minFac M S factorBits width M.machine.tm.k₁]
    simpa [quotientFactorOutputStack] using
      quotientSaveFactorRunStacks_output M S factorBits
  · rw [quotientSetupAtDivision_preserves_minFac M S factorBits width k]
    rw [quotientSaveFactorRunStacks_preserves_minFac M S factorBits k hk]
    exact hOther k hk

/-- The stream loop does not touch any of the original minFac stacks. -/
theorem quotientPrepareNextInputLoopRunStacks_preserves_minFac
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M) (bits : List Bool)
    (k : M.machine.tm.K) :
    quotientPrepareNextInputLoopRunStacks M S bits (Sum.inl k) =
      S (Sum.inl k) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientStreamOutStack M) []
        (Sum.inl k) = S (Sum.inl k)
      exact Function.update_of_ne
        (Ne.symm (quotientStreamOut_ne_minFac M k)) [] S
  | cons bit bits ih =>
      change quotientPrepareNextInputLoopRunStacks M
        (quotientPrepareNextInputLoopPushStacks M S bit bits) bits
        (Sum.inl k) = S (Sum.inl k)
      rw [ih]
      dsimp [quotientPrepareNextInputLoopPushStacks]
      exact (Function.update_of_ne
          (Ne.symm (quotientStreamScratch_ne_minFac M k)) _ _).trans
        ((Function.update_of_ne
          (Ne.symm (quotientNextInput_ne_minFac M k)) _ _).trans
          (Function.update_of_ne
            (Ne.symm (quotientStreamOut_ne_minFac M k)) _ _))

/-- The cofactor-restoration loop does not touch any original minFac stack. -/
theorem quotientRestoreCofactorRunStacks_preserves_minFac
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M) (bits : List Bool)
    (k : M.machine.tm.K) :
    quotientRestoreCofactorRunStacks M S bits (Sum.inl k) =
      S (Sum.inl k) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientRestoreScratchStack M) []
        (Sum.inl k) = S (Sum.inl k)
      exact Function.update_of_ne
        (Ne.symm (quotientRestoreScratch_ne_minFac M k)) [] S
  | cons bit bits ih =>
      change quotientRestoreCofactorRunStacks M
        (quotientRestoreCofactorPushStacks M S bit bits) bits
        (Sum.inl k) = S (Sum.inl k)
      rw [ih]
      dsimp [quotientRestoreCofactorPushStacks]
      exact (Function.update_of_ne
          (Ne.symm (quotientRestoreCofactor_ne_minFac M k)) _ _).trans
        (Function.update_of_ne
          (Ne.symm (quotientRestoreScratch_ne_minFac M k)) _ _)

/-- The quotient cleanup suffix leaves all embedded minFac stacks alone. -/
theorem quotientFiveStackCleanupSnapshot_preserves_minFac
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M) (k : M.machine.tm.K) :
    quotientFiveStackCleanupSnapshot M S (Sum.inl k) = S (Sum.inl k) := by
  classical
  exact (Function.update_of_ne
      (Ne.symm (quotientStack_ne_minFacStack M quotientSeenIndex k)) _ _).trans
    ((Function.update_of_ne
      (Ne.symm (quotientStack_ne_minFacStack M quotientRemainderIndex k)) _ _).trans
      ((Function.update_of_ne
        (Ne.symm (quotientStack_ne_minFacStack M quotientDivisorIndex k)) _ _).trans
        ((Function.update_of_ne
          (Ne.symm (quotientStack_ne_minFacStack M quotientWidthIndex k)) _ _).trans
          (Function.update_of_ne
            (Ne.symm (quotientStack_ne_minFacStack M quotientDividendIndex k))
            _ _))))

/-- Even dispatch preserves the complete embedded minFac stack region. -/
theorem quotientEvenNonterminalDispatchStacks_preserves_minFac
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool)
    (k : M.machine.tm.K) :
    quotientEvenNonterminalDispatchStacks M S bits (Sum.inl k) =
      S (Sum.inl k) := by
  classical
  unfold quotientEvenNonterminalDispatchStacks
  exact (Function.update_of_ne (by intro h; cases h) _ _).trans
    ((Function.update_of_ne (by intro h; cases h) _ _).trans
      (Function.update_of_ne (by intro h; cases h) _ _))

/-- Odd dispatch preserves the complete embedded minFac stack region. -/
theorem quotientOddAfterSecondScratchPush_preserves_minFac
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) (k : M.machine.tm.K) :
    quotientOddAfterSecondScratchPush M S bit bits (Sum.inl k) =
      S (Sum.inl k) := by
  classical
  unfold quotientOddAfterSecondScratchPush quotientOddAfterSecondBufferPush
    quotientOddAfterSecondPop quotientOddAfterFirstScratchPush
    quotientOddAfterFirstBufferPush quotientOddAfterFirstPop
  exact (Function.update_of_ne (by intro h; cases h) _ _).trans
    ((Function.update_of_ne (by intro h; cases h) _ _).trans
      ((Function.update_of_ne (by intro h; cases h) _ _).trans
        ((Function.update_of_ne (by intro h; cases h) _ _).trans
          ((Function.update_of_ne (by intro h; cases h) _ _).trans
            (Function.update_of_ne (by intro h; cases h) _ _)))))

/-- The full nonterminal restart suffix preserves every original minFac
stack. Only the reserved quotient workspace and two persistent cofactor/
next-input buffers are changed by this suffix. -/
theorem quotientNonterminalRestartResultStacks_preserves_minFac
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits seedScratch : List Bool) (k : M.machine.tm.K) :
    quotientNonterminalRestartResultStacks M S bits seedScratch
      (Sum.inl k) = S (Sum.inl k) := by
  classical
  let Sstream := quotientPrepareNextInputLoopRunStacks M S bits
  let scratchBits := bits.reverse ++ seedScratch
  let Srestore := quotientRestoreCofactorRunStacks M Sstream scratchBits
  have hStream :
      Sstream (Sum.inl k) = S (Sum.inl k) := by
    exact quotientPrepareNextInputLoopRunStacks_preserves_minFac M S bits k
  have hRestore :
      Srestore (Sum.inl k) = Sstream (Sum.inl k) := by
    exact quotientRestoreCofactorRunStacks_preserves_minFac
      M Sstream scratchBits k
  have hCleanup :
      quotientFiveStackCleanupSnapshot M Srestore (Sum.inl k) =
        Srestore (Sum.inl k) :=
    quotientFiveStackCleanupSnapshot_preserves_minFac M Srestore k
  simpa [quotientNonterminalRestartResultStacks, Srestore,
    Sstream, scratchBits] using hCleanup.trans (hRestore.trans hStream)

/-- The five-stack cleanup preserves every other quotient stack. -/
theorem quotientFiveStackCleanupSnapshot_preserves_quotient
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M) (i : Fin nStacks)
    (hNR : i ≠ quotientDividendIndex)
    (hW : i ≠ quotientWidthIndex)
    (hD : i ≠ quotientDivisorIndex)
    (hR : i ≠ quotientRemainderIndex)
    (hSeen : i ≠ quotientSeenIndex) :
    quotientFiveStackCleanupSnapshot M S (quotientStack M i) =
      S (quotientStack M i) := by
  classical
  have hNRStack : quotientStack M i ≠ quotientStack M quotientDividendIndex := by
    intro h
    exact hNR (quotientStack_injective M h)
  have hWStack : quotientStack M i ≠ quotientStack M quotientWidthIndex := by
    intro h
    exact hW (quotientStack_injective M h)
  have hDStack : quotientStack M i ≠ quotientStack M quotientDivisorIndex := by
    intro h
    exact hD (quotientStack_injective M h)
  have hRStack : quotientStack M i ≠ quotientStack M quotientRemainderIndex := by
    intro h
    exact hR (quotientStack_injective M h)
  have hSeenStack : quotientStack M i ≠ quotientStack M quotientSeenIndex := by
    intro h
    exact hSeen (quotientStack_injective M h)
  unfold quotientFiveStackCleanupSnapshot
  exact (Function.update_of_ne hSeenStack _ _).trans
    ((Function.update_of_ne hRStack _ _).trans
      ((Function.update_of_ne hDStack _ _).trans
        ((Function.update_of_ne hWStack _ _).trans
          (Function.update_of_ne hNRStack _ _))))

/-- Every one of the five retained quotient work stacks is empty after the
normal restart cleanup. -/
theorem quotientFiveStackCleanupSnapshot_clears_quotient
    (M : HighBandMinFacMachine) (S : QuotientCleanupStacks M)
    (i : Fin nStacks)
    (hi : i = quotientDividendIndex ∨ i = quotientWidthIndex ∨
      i = quotientDivisorIndex ∨ i = quotientRemainderIndex ∨
      i = quotientSeenIndex) :
    quotientFiveStackCleanupSnapshot M S (quotientStack M i) = [] := by
  have hne : ∀ a b : Fin nStacks, a ≠ b → quotientStack M a ≠ quotientStack M b :=
    fun a b h h' => h (quotientStack_injective M h')
  unfold quotientFiveStackCleanupSnapshot
  rcases hi with h | h | h | h | h <;> subst h
  · exact (Function.update_of_ne (hne _ _ (by decide)) _ _).trans
      ((Function.update_of_ne (hne _ _ (by decide)) _ _).trans
      ((Function.update_of_ne (hne _ _ (by decide)) _ _).trans
      ((Function.update_of_ne (hne _ _ (by decide)) _ _).trans
        (Function.update_self _ _ _))))
  · exact (Function.update_of_ne (hne _ _ (by decide)) _ _).trans
      ((Function.update_of_ne (hne _ _ (by decide)) _ _).trans
      ((Function.update_of_ne (hne _ _ (by decide)) _ _).trans
        (Function.update_self _ _ _)))
  · exact (Function.update_of_ne (hne _ _ (by decide)) _ _).trans
      ((Function.update_of_ne (hne _ _ (by decide)) _ _).trans
        (Function.update_self _ _ _))
  · exact (Function.update_of_ne (hne _ _ (by decide)) _ _).trans
      (Function.update_self _ _ _)
  · exact Function.update_self _ _ _

/-- Once the source quotient has completed, the nonterminal stream/restore/
cleanup suffix leaves every reserved quotient stack empty except those
provided as its dispatcher seeds: sOUT and sQ. These two are consumed by the
stream and restoration loops respectively. -/
theorem quotientNonterminalRestartResultStacks_quotient_empty
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits seedScratch : List Bool)
    (hWork : ∀ i : Fin nStacks,
      i ≠ quotientDividendIndex →
      i ≠ quotientWidthIndex →
      i ≠ quotientDivisorIndex →
      i ≠ quotientRemainderIndex →
      i ≠ quotientSeenIndex →
      i ≠ quotientStreamScratchIndex →
      i ≠ quotientStreamOutIndex →
      S (quotientStack M i) = []) :
    ∀ i : Fin nStacks,
      quotientNonterminalRestartResultStacks M S bits seedScratch
        (quotientStack M i) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let Sstream := quotientPrepareNextInputLoopRunStacks M S bits
  let scratchBits := bits.reverse ++ seedScratch
  let Srestore := quotientRestoreCofactorRunStacks M Sstream scratchBits
  intro i
  by_cases hNR : i = quotientDividendIndex
  · subst i
    first
      | exact quotientFiveStackCleanupSnapshot_clears_quotient M _ _
          (Or.inl rfl)
      | (unfold quotientNonterminalRestartResultStacks
         exact quotientFiveStackCleanupSnapshot_clears_quotient M _ _
          (Or.inl rfl))
  by_cases hW : i = quotientWidthIndex
  · subst i
    first
      | exact quotientFiveStackCleanupSnapshot_clears_quotient M _ _
          (Or.inr (Or.inl rfl))
      | (unfold quotientNonterminalRestartResultStacks
         exact quotientFiveStackCleanupSnapshot_clears_quotient M _ _
          (Or.inr (Or.inl rfl)))
  by_cases hD : i = quotientDivisorIndex
  · subst i
    first
      | exact quotientFiveStackCleanupSnapshot_clears_quotient M _ _
          (Or.inr (Or.inr (Or.inl rfl)))
      | (unfold quotientNonterminalRestartResultStacks
         exact quotientFiveStackCleanupSnapshot_clears_quotient M _ _
          (Or.inr (Or.inr (Or.inl rfl))))
  by_cases hR : i = quotientRemainderIndex
  · subst i
    first
      | exact quotientFiveStackCleanupSnapshot_clears_quotient M _ _
          (Or.inr (Or.inr (Or.inr (Or.inl rfl))))
      | (unfold quotientNonterminalRestartResultStacks
         exact quotientFiveStackCleanupSnapshot_clears_quotient M _ _
          (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))
  by_cases hSeen : i = quotientSeenIndex
  · subst i
    first
      | exact quotientFiveStackCleanupSnapshot_clears_quotient M _ _
          (Or.inr (Or.inr (Or.inr (Or.inr rfl))))
      | (unfold quotientNonterminalRestartResultStacks
         exact quotientFiveStackCleanupSnapshot_clears_quotient M _ _
          (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))
  by_cases hScratch : i = quotientStreamScratchIndex
  · have hRestoreScratch :
        Srestore (quotientRestoreScratchStack M) = [] := by
      dsimp [Srestore, scratchBits]
      exact quotientRestoreCofactorRunStacks_scratch M Sstream
        (bits.reverse ++ seedScratch)
    have hiScratch :
        quotientStack M i = quotientRestoreScratchStack M := by
      rw [hScratch]
      rfl
    have hRestoreEmpty : Srestore (quotientStack M i) = [] := by
      rw [hiScratch]
      exact hRestoreScratch
    have hCleanup :
        quotientFiveStackCleanupSnapshot M Srestore (quotientStack M i) =
          Srestore (quotientStack M i) :=
      quotientFiveStackCleanupSnapshot_preserves_quotient
        M Srestore i hNR hW hD hR hSeen
    simpa [quotientNonterminalRestartResultStacks, Srestore,
      Sstream, scratchBits] using hCleanup.trans hRestoreEmpty
  by_cases hOut : i = quotientStreamOutIndex
  · have hStreamOut :
        Sstream (quotientStreamOutStack M) = [] := by
      dsimp [Sstream]
      exact quotientPrepareNextInputLoopRunStacks_out M S bits
    have hiOut :
        quotientStack M i = quotientStreamOutStack M := by
      rw [hOut]
      rfl
    have hRestoreOut :
        Srestore (quotientStack M i) = Sstream (quotientStack M i) := by
      apply quotientRestoreCofactorRunStacks_preserves_quotient
      exact hScratch
    have hCleanup :
        quotientFiveStackCleanupSnapshot M Srestore (quotientStack M i) =
          Srestore (quotientStack M i) :=
      quotientFiveStackCleanupSnapshot_preserves_quotient
        M Srestore i hNR hW hD hR hSeen
    rw [quotientNonterminalRestartResultStacks, hCleanup,
      hRestoreOut, hiOut]
    exact hStreamOut
  · have hWork' := hWork i hNR hW hD hR hSeen hScratch hOut
    have hStream :
        Sstream (quotientStack M i) = [] := by
      dsimp [Sstream]
      rw [quotientPrepareNextInputLoopRunStacks_preserves_quotient
        M S bits i hOut hScratch]
      exact hWork'
    have hRestore :
        Srestore (quotientStack M i) = Sstream (quotientStack M i) := by
      apply quotientRestoreCofactorRunStacks_preserves_quotient
      exact hScratch
    have hCleanup :
        quotientFiveStackCleanupSnapshot M Srestore (quotientStack M i) =
          Srestore (quotientStack M i) :=
      quotientFiveStackCleanupSnapshot_preserves_quotient
        M Srestore i hNR hW hD hR hSeen
    rw [quotientNonterminalRestartResultStacks, hCleanup,
      hRestore, hStream]

/-- Derive the restart work precondition from the fixed quotient source's
post-execution ledger. The dispatcher may seed sOUT and sQ, but every other
source work stack remains empty. -/
theorem quotientResultWrapperStacks_restart_work_empty
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M)
    (w d : ℕ) (marks bits : List Bool) (source : Stacks)
    (hInput : HighBandBinaryQuotientInput w d marks bits source)
    (i : Fin nStacks)
    (hiNR : i ≠ quotientDividendIndex)
    (hiW : i ≠ quotientWidthIndex)
    (hiD : i ≠ quotientDivisorIndex)
    (hiR : i ≠ quotientRemainderIndex)
    (hiSeen : i ≠ quotientSeenIndex)
    (hiScratch : i ≠ quotientStreamScratchIndex)
    (hiOut : i ≠ quotientStreamOutIndex) :
    quotientResultWrapperStacks M base source (quotientStack M i) = [] := by
  have hExec :=
    highBandBinaryQuotient_exec_restart_work_empty w d marks bits source hInput
  rcases hExec with ⟨hCNT, hTMP, hNT, hPREV, hBOR, hDT, hShift, hX,
    hQ, hQMSB⟩
  have hIndex :
      i = quotientCountIndex ∨ i = quotientTemporaryIndex ∨
      i = quotientDividendCopyIndex ∨ i = quotientPreviousIndex ∨
      i = quotientBorrowIndex ∨ i = quotientDifferenceIndex ∨
      i = quotientShiftedIndex ∨ i = quotientCandidateIndex ∨
      i = quotientQMSBIndex := by
    fin_cases i <;> simp_all [quotientDividendIndex, quotientWidthIndex,
      quotientDivisorIndex, quotientRemainderIndex, quotientSeenIndex,
      quotientStreamScratchIndex, quotientStreamOutIndex,
      quotientCountIndex, quotientTemporaryIndex, quotientDividendCopyIndex,
      quotientPreviousIndex, quotientBorrowIndex, quotientDifferenceIndex,
      quotientShiftedIndex, quotientCandidateIndex, quotientQMSBIndex,
      sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP,
      sQ, sQMSB, sOUT, sSEEN]
  rcases hIndex with h | h | h | h | h | h | h | h | h
  · subst i
    simpa [quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, quotientCountIndex] using hCNT
  · subst i
    simpa [quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, quotientTemporaryIndex] using hTMP
  · subst i
    simpa [quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, quotientDividendCopyIndex] using hNT
  · subst i
    simpa [quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, quotientPreviousIndex] using hPREV
  · subst i
    simpa [quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, quotientBorrowIndex] using hBOR
  · subst i
    simpa [quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, quotientDifferenceIndex] using hDT
  · subst i
    simpa [quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, quotientShiftedIndex] using hShift
  · subst i
    simpa [quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, quotientCandidateIndex] using hX
  · subst i
    simpa [quotientResultWrapperStacks, quotientLiftStacksOver,
      quotientStackView, quotientStack, quotientQMSBIndex] using hQMSB

/-- Recover the persistent-controller portion of a combined stack
family. The quotient work stacks are disjoint and are handled separately. -/
def persistentStacksOfQuotient
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    PersistentStacks M :=
  fun k =>
    cast (congrArg List (persistentControllerStackAlphabet M k)).symm
      (S (persistentControllerStack M k))

/-- If the reserved quotient stacks are empty, installing the recovered
persistent-controller family reproduces the complete combined stack family. -/
theorem persistentControllerLiftStacks_ofQuotient
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (hQ : ∀ i : Fin nStacks, S (quotientStack M i) = []) :
    persistentControllerLiftStacks M
        (persistentStacksOfQuotient M S) = S := by
  funext k
  cases k with
  | inl k =>
      rfl
  | inr j =>
      cases j with
      | inl phase =>
          cases phase with
          | mk a b =>
              cases a <;> cases b <;> rfl
      | inr i =>
          exact (hQ i).symm

/-- Run the persistent next-input load phase from an arbitrary combined
internal state. The initial transition projects that state into the
persistent-controller summand; subsequent iterations use the ordinary
lifted controller trace. -/
theorem persistentLoadInput_reaches_from_global_state
    (M : HighBandMinFacMachine)
    (S : PersistentStacks M)
    (bits : List
      (PersistentControllerAlphabet M
        (persistentInputStack M)))
    (state : QuotientLiftGlobalState M)
    (hNext :
      S (persistentNextInputStack M) =
        bits) :
    Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr (.inl (true, true)))
        var := state
        stk := persistentControllerLiftStacks M S }
      { l := some (Sum.inr quotientPrepareDividendLabel)
        var := Sum.inl M.machine.tm.initialState
        stk := persistentControllerLiftStacks M
          (persistentLoadInputRunStacks
            M S bits) } := by
  classical
  let phase : Bool × Bool := (true, true)
  let route : Bool := true
  let sourceState := persistentControllerProjectState M state

  induction bits generalizing S state with
  | nil =>
      have hDone :=
        highBandMinFacPersistent_loadInput_done M S sourceState hNext
      have hLift :=
        persistentControllerStep_lift_from_global_state
          M phase (by decide) state S
      have hEdge :
          ({ l := some (Sum.inr quotientPrepareDividendLabel)
             var := Sum.inl M.machine.tm.initialState
             stk := persistentControllerLiftStacks M
               (persistentLoadInputRunStacks M S []) } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr (.inl phase))
              var := state
              stk := persistentControllerLiftStacks M S } := by
        rw [hLift]
        change
          ({ l := some (Sum.inr quotientPrepareDividendLabel)
             var := Sum.inl M.machine.tm.initialState
             stk := persistentControllerLiftStacks M
               (persistentLoadInputDoneStacks M S) } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          (Turing.TM2.step (highBandMinFacPersistentProgram M)
            (highBandMinFacPersistentCfg M (Sum.inr phase) sourceState S)).map
              (persistentControllerLiftCfgRouted M route)
        rw [hDone]
        simp [highBandMinFacPersistentCfg, persistentControllerEmbedLabel, persistentControllerLiftCfgRouted,
          persistentControllerTargetLabel, persistentControllerEmbedState,
          persistentLoadInputRunStacks, persistentLoadInputDoneStacks,
          route, phase]
      exact Relation.ReflTransGen.single hEdge
  | cons x xs ih =>
      let S' := persistentLoadInputPushStacks M S x xs
      have hStep :=
        highBandMinFacPersistent_loadInput_step M S x xs sourceState hNext
      have hNext' :
          S' (persistentNextInputStack M) = xs := by
        change Function.update
          (Function.update S (persistentNextInputStack M) xs)
          (persistentInputStack M)
          (x :: Function.update S (persistentNextInputStack M) xs
            (persistentInputStack M))
          (persistentNextInputStack M) = xs
        rw [Function.update_of_ne (persistentNextInput_ne_input M)]
        exact Function.update_self _ _ _
      have hLift :=
        persistentControllerStep_lift_from_global_state
          M phase (by decide) state S
      have hEdge :
          ({ l := some (Sum.inr (.inl phase))
             var := persistentControllerEmbedState M
               (Sum.inr (Sum.inr (some x)))
             stk := persistentControllerLiftStacks M S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr (.inl phase))
              var := state
              stk := persistentControllerLiftStacks M S } := by
        rw [hLift]
        change
          ({ l := some (Sum.inr (.inl phase))
             var := persistentControllerEmbedState M
               (Sum.inr (Sum.inr (some x)))
             stk := persistentControllerLiftStacks M S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          (Turing.TM2.step (highBandMinFacPersistentProgram M)
            (highBandMinFacPersistentCfg M (Sum.inr phase) sourceState S)).map
              (persistentControllerLiftCfgRouted M route)
        rw [hStep]
        simp [highBandMinFacPersistentCfg, persistentControllerEmbedLabel, persistentControllerLiftCfgRouted,
          persistentControllerTargetLabel, persistentControllerEmbedState,
          persistentLoadInputPushStacks, S', route, phase]
      have hrest :=
        ih S' (persistentControllerEmbedState M
          (Sum.inr (Sum.inr (some x)))) hNext'
      exact Relation.ReflTransGen.head hEdge hrest

/-- Exact even restart configuration after one factor round. -/
noncomputable def quotientEvenRestartEndpoint
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (cofactorBits factorBits tail : List Bool) :
    Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) where
  l := some (Sum.inr (.inl (true, true)))
  var := quotientEmbedState M none
  stk := quotientNonterminalRestartResultStacks M
    (quotientEvenNonterminalDispatchStacks M
      (quotientResultWrapperStacks M
        (quotientSetupAtDivision M S factorBits (cofactorBits.length + 1))
        (quotientControllerSourceStackView M
          (quotientSetupAtDivision M S factorBits
            (cofactorBits.length + 1))))
    tail) tail [false]

/-- Exact odd restart configuration after one factor round. -/
noncomputable def quotientOddRestartEndpoint
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (cofactorBits factorBits : List Bool)
    (bit : Bool) (tail : List Bool) :
    Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) where
  l := some (Sum.inr (.inl (true, true)))
  var := quotientEmbedState M none
  stk := quotientNonterminalRestartResultStacks M
    (quotientOddAfterSecondScratchPush M
      (quotientResultWrapperStacks M
        (quotientSetupAtDivision M S factorBits (cofactorBits.length + 1))
        (quotientControllerSourceStackView M
          (quotientSetupAtDivision M S factorBits
            (cofactorBits.length + 1))))
      bit tail)
    tail [bit, true]

/-- The even restart endpoint contains the quotient suffix in load order
on the next-input buffer and the complete quotient word on persistent
cofactor. The pre-round persistent cofactor must have been consumed by
dividend preparation. -/
theorem quotientEvenRestartEndpoint_buffers
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (cofactorBits factorBits tail : List Bool)
    (hCofactorEmpty :
      quotientSetupAtDivision M S factorBits (cofactorBits.length + 1)
        (persistentCofactor M) = []) :
    (quotientEvenRestartEndpoint M S cofactorBits factorBits tail).stk
        (nextInputBuffer M) =
      quotientNextWord M (tail.reverse ++ [false])
    ∧ (quotientEvenRestartEndpoint M S cofactorBits factorBits tail).stk
        (persistentCofactor M) =
      quotientCofactorWord M (false :: tail) := by
  let width := cofactorBits.length + 1
  let S₄ := quotientSetupAtDivision M S factorBits width
  let source := quotientControllerSourceStackView M S₄
  let base := quotientResultWrapperStacks M S₄ source
  let dispatched := quotientEvenNonterminalDispatchStacks M base tail
  have hBase : base (persistentCofactor M) = [] := hCofactorEmpty
  have hNextDispatched :
      dispatched (nextInputBuffer M) = quotientNextWord M [false] := by
    unfold dispatched quotientEvenNonterminalDispatchStacks
    exact (Function.update_of_ne
        (quotientStack_ne_nextInput M quotientQIndex).symm _ _).trans
      ((Function.update_self _ _ _).trans (by first | rfl | simp [quotientNextWord]))
  have hCofactorDispatched :
      dispatched (persistentCofactor M) = [] := by
    unfold dispatched quotientEvenNonterminalDispatchStacks
    exact (Function.update_of_ne
        (quotientStack_ne_persistentCofactor M quotientQIndex).symm _ _).trans
      ((Function.update_of_ne (by intro h; cases h) _ _).trans
      ((Function.update_of_ne
        (quotientStack_ne_persistentCofactor M quotientOutputIndex).symm _ _).trans hBase))
  have hBuffers :=
    quotientNonterminalRestartResultStacks_buffers M dispatched tail [false]
  constructor
  · change
      quotientNonterminalRestartResultStacks M dispatched tail [false]
        (nextInputBuffer M) =
        quotientNextWord M (tail.reverse ++ [false])
    calc
      _ = quotientNextWord M tail.reverse ++ dispatched (nextInputBuffer M) :=
        hBuffers.1
      _ = quotientNextWord M tail.reverse ++ quotientNextWord M [false] := by
        rw [hNextDispatched]
      _ = quotientNextWord M (tail.reverse ++ [false]) :=
        (quotientNextWord_append M tail.reverse [false]).symm
  · change
      quotientNonterminalRestartResultStacks M dispatched tail [false]
        (persistentCofactor M) =
        quotientCofactorWord M (false :: tail)
    calc
      _ = quotientCofactorWord M (tail.reverse ++ [false]).reverse ++
            dispatched (persistentCofactor M) := hBuffers.2
      _ = quotientCofactorWord M (false :: tail) := by
        rw [hCofactorDispatched]
        simp [List.reverse_append, List.reverse_reverse]

/-- The odd restart endpoint contains the quotient suffix in load order
and the complete odd quotient word on persistent cofactor. -/
theorem quotientOddRestartEndpoint_buffers
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (cofactorBits factorBits : List Bool)
    (bit : Bool) (tail : List Bool)
    (hCofactorEmpty :
      quotientSetupAtDivision M S factorBits (cofactorBits.length + 1)
        (persistentCofactor M) = [])
    (hNextEmpty :
      quotientSetupAtDivision M S factorBits (cofactorBits.length + 1)
        (nextInputBuffer M) = []) :
    (quotientOddRestartEndpoint M S cofactorBits factorBits bit tail).stk
        (nextInputBuffer M) =
      quotientNextWord M (tail.reverse ++ [bit, true])
    ∧ (quotientOddRestartEndpoint M S cofactorBits factorBits bit tail).stk
        (persistentCofactor M) =
      quotientCofactorWord M (true :: bit :: tail) := by
  let width := cofactorBits.length + 1
  let S₄ := quotientSetupAtDivision M S factorBits width
  let source := quotientControllerSourceStackView M S₄
  let base := quotientResultWrapperStacks M S₄ source
  let dispatched := quotientOddAfterSecondScratchPush M base bit tail
  have hBase : base (persistentCofactor M) = [] := hCofactorEmpty
  have hBaseNext : base (nextInputBuffer M) = [] := hNextEmpty
  have hNextDispatched :
      dispatched (nextInputBuffer M) = quotientNextWord M [bit, true] := by
    have := quotientOddAfterSecondScratchPush_buffer M base bit tail hBaseNext
    rw [show dispatched = quotientOddAfterSecondScratchPush M base bit tail from rfl,
      this]
    rfl
  have hCofactorDispatched :
      dispatched (persistentCofactor M) = [] := by
    have hQc : persistentCofactor M ≠ quotientStack M quotientQIndex :=
      (quotientStack_ne_persistentCofactor M quotientQIndex).symm
    have hOc : persistentCofactor M ≠ quotientStack M quotientOutputIndex :=
      (quotientStack_ne_persistentCofactor M quotientOutputIndex).symm
    have hNc : persistentCofactor M ≠ nextInputBuffer M := by
      intro h; cases h
    unfold dispatched quotientOddAfterSecondScratchPush
      quotientOddAfterSecondBufferPush quotientOddAfterSecondPop
      quotientOddAfterFirstScratchPush quotientOddAfterFirstBufferPush
      quotientOddAfterFirstPop
    exact (Function.update_of_ne hQc _ _).trans
      ((Function.update_of_ne hNc _ _).trans
      ((Function.update_of_ne hOc _ _).trans
      ((Function.update_of_ne hQc _ _).trans
      ((Function.update_of_ne hNc _ _).trans
      ((Function.update_of_ne hOc _ _).trans hBase)))))
  have hBuffers :=
    quotientNonterminalRestartResultStacks_buffers M dispatched tail [bit, true]
  constructor
  · change
      quotientNonterminalRestartResultStacks M dispatched tail [bit, true]
        (nextInputBuffer M) =
        quotientNextWord M (tail.reverse ++ [bit, true])
    calc
      _ = quotientNextWord M tail.reverse ++ dispatched (nextInputBuffer M) :=
        hBuffers.1
      _ = quotientNextWord M tail.reverse ++ quotientNextWord M [bit, true] := by
        rw [hNextDispatched]
      _ = quotientNextWord M (tail.reverse ++ [bit, true]) :=
        (quotientNextWord_append M tail.reverse [bit, true]).symm
  · change
      quotientNonterminalRestartResultStacks M dispatched tail [bit, true]
        (persistentCofactor M) =
        quotientCofactorWord M (true :: bit :: tail)
    calc
      _ = quotientCofactorWord M (tail.reverse ++ [bit, true]).reverse ++
            dispatched (persistentCofactor M) := hBuffers.2
      _ = quotientCofactorWord M (true :: bit :: tail) := by
        rw [hCofactorDispatched]
        simp [List.reverse_append, List.reverse_reverse]

/-- The even dispatcher changes only sOUT, the next-input buffer, and
sQ; every other quotient stack retains its previous word. -/
theorem quotientEvenNonterminalDispatchStacks_preserves_quotient
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool)
    (i : Fin nStacks)
    (hOut : i ≠ quotientOutputIndex)
    (hScratch : i ≠ quotientQIndex) :
    quotientEvenNonterminalDispatchStacks M S bits
      (quotientStack M i) = S (quotientStack M i) := by
  classical
  have hOutStack :
      quotientStack M i ≠ quotientStack M quotientOutputIndex := by
    intro h
    exact hOut (quotientStack_injective M h)
  have hScratchStack :
      quotientStack M i ≠ quotientStack M quotientQIndex := by
    intro h
    exact hScratch (quotientStack_injective M h)
  have hNextStack := quotientStack_ne_nextInput M i
  unfold quotientEvenNonterminalDispatchStacks
  exact (Function.update_of_ne hScratchStack _ _).trans
    ((Function.update_of_ne hNextStack _ _).trans
      (Function.update_of_ne hOutStack _ _))

/-- The odd dispatcher changes only sOUT, the next-input buffer, and sQ;
all other quotient stacks retain their pre-dispatch contents. -/
theorem quotientOddAfterSecondScratchPush_preserves_quotient
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (i : Fin nStacks)
    (hOut : i ≠ quotientOutputIndex)
    (hScratch : i ≠ quotientQIndex) :
    quotientOddAfterSecondScratchPush M S bit bits
      (quotientStack M i) = S (quotientStack M i) := by
  classical
  have hOutStack :
      quotientStack M i ≠ quotientStack M quotientOutputIndex := by
    intro h
    exact hOut (quotientStack_injective M h)
  have hScratchStack :
      quotientStack M i ≠ quotientStack M quotientQIndex := by
    intro h
    exact hScratch (quotientStack_injective M h)
  have hNextStack := quotientStack_ne_nextInput M i
  unfold quotientOddAfterSecondScratchPush
    quotientOddAfterSecondBufferPush quotientOddAfterSecondPop
    quotientOddAfterFirstScratchPush quotientOddAfterFirstBufferPush
    quotientOddAfterFirstPop
  exact (Function.update_of_ne hScratchStack _ _).trans
    ((Function.update_of_ne hNextStack _ _).trans
      ((Function.update_of_ne hOutStack _ _).trans
        ((Function.update_of_ne hScratchStack _ _).trans
          ((Function.update_of_ne hNextStack _ _).trans
            (Function.update_of_ne hOutStack _ _)))))

/-- All quotient work stacks are empty after an even quotient has been
dispatched and the stream/restore/cleanup suffix has completed. -/
theorem quotientEvenNonterminalRestartResultStacks_allQuotientEmpty
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M)
    (w d : ℕ) (marks dividend : List Bool) (source : Stacks)
    (tail : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks dividend source) :
    ∀ i : Fin nStacks,
      quotientNonterminalRestartResultStacks M
        (quotientEvenNonterminalDispatchStacks M
          (quotientResultWrapperStacks M base source) tail)
        tail [false] (quotientStack M i) = [] := by
  let S := quotientResultWrapperStacks M base source
  have hWork :
      ∀ i : Fin nStacks,
        i ≠ quotientDividendIndex →
        i ≠ quotientWidthIndex →
        i ≠ quotientDivisorIndex →
        i ≠ quotientRemainderIndex →
        i ≠ quotientSeenIndex →
        i ≠ quotientStreamScratchIndex →
        i ≠ quotientStreamOutIndex →
        (quotientEvenNonterminalDispatchStacks M S tail)
          (quotientStack M i) = [] := by
    intro i hNR hW hD hR hSeen hScratch hOut
    rw [quotientEvenNonterminalDispatchStacks_preserves_quotient
      M S tail i hOut hScratch]
    exact quotientResultWrapperStacks_restart_work_empty
      M base w d marks dividend source hInput i
      hNR hW hD hR hSeen hScratch hOut
  exact quotientNonterminalRestartResultStacks_quotient_empty
    M (quotientEvenNonterminalDispatchStacks M S tail)
    tail [false] hWork

/-- All quotient work stacks are empty after an odd quotient has been
dispatched and the stream/restore/cleanup suffix has completed. -/
theorem quotientOddNonterminalRestartResultStacks_allQuotientEmpty
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M)
    (w d : ℕ) (marks dividend : List Bool) (source : Stacks)
    (bit : Bool) (tail : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks dividend source) :
    ∀ i : Fin nStacks,
      quotientNonterminalRestartResultStacks M
        (quotientOddAfterSecondScratchPush M
          (quotientResultWrapperStacks M base source) bit tail)
        tail [bit, true] (quotientStack M i) = [] := by
  let S := quotientResultWrapperStacks M base source
  have hWork :
      ∀ i : Fin nStacks,
        i ≠ quotientDividendIndex →
        i ≠ quotientWidthIndex →
        i ≠ quotientDivisorIndex →
        i ≠ quotientRemainderIndex →
        i ≠ quotientSeenIndex →
        i ≠ quotientStreamScratchIndex →
        i ≠ quotientStreamOutIndex →
        (quotientOddAfterSecondScratchPush M S bit tail)
          (quotientStack M i) = [] := by
    intro i hNR hW hD hR hSeen hScratch hOut
    rw [quotientOddAfterSecondScratchPush_preserves_quotient
      M S bit tail i hOut hScratch]
    exact quotientResultWrapperStacks_restart_work_empty
      M base w d marks dividend source hInput i
      hNR hW hD hR hSeen hScratch hOut
  exact quotientNonterminalRestartResultStacks_quotient_empty
    M (quotientOddAfterSecondScratchPush M S bit tail)
    tail [bit, true] hWork

/-- A complete quotient restart snapshot has all sixteen quotient stacks
empty. This is the stack-reset invariant needed to call the factoring machine
again after loading the next cofactor. -/
theorem quotientNonterminalRestartResultStacks_allQuotientEmpty
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M)
    (source : Stacks) (bits seedScratch : List Bool)
    (hInput : HighBandBinaryQuotientInput
      (source sW).length (highBandBinaryValueLSB (source sD)) (source sW)
      (source sNR) source)
    (hNext : base (nextInputBuffer M) = []) :
    ∀ i : Fin nStacks,
      quotientNonterminalRestartResultStacks M
        (quotientResultWrapperStacks M base source) bits seedScratch
        (quotientStack M i) = [] := by
  classical
  let S := quotientResultWrapperStacks M base source
  have hWork :
      ∀ i : Fin nStacks,
        i ≠ quotientDividendIndex →
        i ≠ quotientWidthIndex →
        i ≠ quotientDivisorIndex →
        i ≠ quotientRemainderIndex →
        i ≠ quotientSeenIndex →
        i ≠ quotientStreamScratchIndex →
        i ≠ quotientStreamOutIndex →
        S (quotientStack M i) = [] := by
    intro i hiNR hiW hiD hiR hiSeen hiScratch hiOut
    exact quotientResultWrapperStacks_restart_work_empty M base
      (source sW).length (highBandBinaryValueLSB (source sD))
      (source sW) (source sNR) source hInput i
      hiNR hiW hiD hiR hiSeen hiScratch hiOut
  exact quotientNonterminalRestartResultStacks_quotient_empty
    M S bits seedScratch hWork

/-- From a real minFac halt boundary, the even restart snapshot has all
sixteen quotient stacks and all original minFac stacks empty. -/
theorem quotientEvenNonterminalRestartResultStacks_allMachineWorkEmpty
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (width d : ℕ)
    (marks dividend : List Bool) (tail : List Bool)
    (hInput : HighBandBinaryQuotientInput width d marks dividend
      (quotientControllerSourceStackView M
        (quotientSetupAtDivision M S factorBits width)))
    (hOther : ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₁ →
      S (Sum.inl k) = []) :
    (∀ i : Fin nStacks,
      quotientNonterminalRestartResultStacks M
        (quotientEvenNonterminalDispatchStacks M
          (quotientResultWrapperStacks M
            (quotientSetupAtDivision M S factorBits width)
            (quotientControllerSourceStackView M
              (quotientSetupAtDivision M S factorBits width)))
          tail)
        tail [false] (quotientStack M i) = [])
    ∧ (∀ k : M.machine.tm.K,
      quotientNonterminalRestartResultStacks M
        (quotientEvenNonterminalDispatchStacks M
          (quotientResultWrapperStacks M
            (quotientSetupAtDivision M S factorBits width)
            (quotientControllerSourceStackView M
              (quotientSetupAtDivision M S factorBits width)))
          tail)
        tail [false] (Sum.inl k) = []) := by
  let S₄ := quotientSetupAtDivision M S factorBits width
  let source := quotientControllerSourceStackView M S₄
  have hQempty :=
    quotientEvenNonterminalRestartResultStacks_allQuotientEmpty
      M S₄ width d marks dividend source tail (by
        simpa [S₄, source] using hInput)
  have hMinFacEmpty :
      ∀ k : M.machine.tm.K, S₄ (Sum.inl k) = [] := by
    exact quotientSetupAtDivision_minFacStacks_empty
      M S factorBits width hOther
  constructor
  · simpa [S₄, source] using hQempty
  · intro k
    have hBase :
        quotientResultWrapperStacks M S₄ source (Sum.inl k) =
          S₄ (Sum.inl k) := by
      simp [quotientResultWrapperStacks, quotientLiftStacksOver]
    calc
      quotientNonterminalRestartResultStacks M
          (quotientEvenNonterminalDispatchStacks M
            (quotientResultWrapperStacks M S₄ source) tail)
          tail [false] (Sum.inl k) =
        quotientEvenNonterminalDispatchStacks M
          (quotientResultWrapperStacks M S₄ source) tail (Sum.inl k) :=
        quotientNonterminalRestartResultStacks_preserves_minFac
          M (quotientEvenNonterminalDispatchStacks M
            (quotientResultWrapperStacks M S₄ source) tail)
          tail [false] k
      _ = quotientResultWrapperStacks M S₄ source (Sum.inl k) :=
        quotientEvenNonterminalDispatchStacks_preserves_minFac
          M (quotientResultWrapperStacks M S₄ source) tail k
      _ = [] := by rw [hBase]; exact hMinFacEmpty k

/-- The odd restart snapshot has the same all-work-stacks reset property. -/
theorem quotientOddNonterminalRestartResultStacks_allMachineWorkEmpty
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (width d : ℕ)
    (marks dividend : List Bool) (bit : Bool) (tail : List Bool)
    (hInput : HighBandBinaryQuotientInput width d marks dividend
      (quotientControllerSourceStackView M
        (quotientSetupAtDivision M S factorBits width)))
    (hOther : ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₁ →
      S (Sum.inl k) = []) :
    (∀ i : Fin nStacks,
      quotientNonterminalRestartResultStacks M
        (quotientOddAfterSecondScratchPush M
          (quotientResultWrapperStacks M
            (quotientSetupAtDivision M S factorBits width)
            (quotientControllerSourceStackView M
              (quotientSetupAtDivision M S factorBits width)))
          bit tail)
        tail [bit, true] (quotientStack M i) = [])
    ∧ (∀ k : M.machine.tm.K,
      quotientNonterminalRestartResultStacks M
        (quotientOddAfterSecondScratchPush M
          (quotientResultWrapperStacks M
            (quotientSetupAtDivision M S factorBits width)
            (quotientControllerSourceStackView M
              (quotientSetupAtDivision M S factorBits width)))
          bit tail)
        tail [bit, true] (Sum.inl k) = []) := by
  let S₄ := quotientSetupAtDivision M S factorBits width
  let source := quotientControllerSourceStackView M S₄
  have hQempty :=
    quotientOddNonterminalRestartResultStacks_allQuotientEmpty
      M S₄ width d marks dividend source bit tail (by
        simpa [S₄, source] using hInput)
  have hMinFacEmpty :
      ∀ k : M.machine.tm.K, S₄ (Sum.inl k) = [] := by
    exact quotientSetupAtDivision_minFacStacks_empty
      M S factorBits width hOther
  constructor
  · simpa [S₄, source] using hQempty
  · intro k
    have hBase :
        quotientResultWrapperStacks M S₄ source (Sum.inl k) =
          S₄ (Sum.inl k) := by
      simp [quotientResultWrapperStacks, quotientLiftStacksOver]
    calc
      quotientNonterminalRestartResultStacks M
          (quotientOddAfterSecondScratchPush M
            (quotientResultWrapperStacks M S₄ source) bit tail)
          tail [bit, true] (Sum.inl k) =
        quotientOddAfterSecondScratchPush M
          (quotientResultWrapperStacks M S₄ source) bit tail (Sum.inl k) :=
        quotientNonterminalRestartResultStacks_preserves_minFac
          M (quotientOddAfterSecondScratchPush M
            (quotientResultWrapperStacks M S₄ source) bit tail)
          tail [bit, true] k
      _ = quotientResultWrapperStacks M S₄ source (Sum.inl k) :=
        quotientOddAfterSecondScratchPush_preserves_minFac
          M (quotientResultWrapperStacks M S₄ source) bit tail k
      _ = [] := by rw [hBase]; exact hMinFacEmpty k

/-- The factor-round composition, strengthened with the quotient-workspace
reset invariant at both nonterminal endpoints. In the terminal case the
machine halts; in either restart case all sixteen quotient stacks are empty
and the persistent cofactor/accumulator remain in their controller-owned
stacks. -/
theorem quotientFactorRound_reaches_postdivision_with_reset
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (cofactorBits factorBits : List Bool)
    (hStart : HighBandBinaryQuotientSetupStart M cofactorBits factorBits S)
    (hdiv :
      highBandBinaryValueLSB factorBits ∣
        highBandBinaryValueLSB cofactorBits)
    (hquotientPos :
      0 < highBandBinaryValueLSB cofactorBits /
        highBandBinaryValueLSB factorBits) :
    (∃ final : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        final
      ∧ final.l = none)
    ∨ (∃ tail : List Bool,
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientEvenNonterminalDispatchStacks M
              (quotientResultWrapperStacks M
                (quotientSetupAtDivision M S factorBits
                  (cofactorBits.length + 1))
                (quotientControllerSourceStackView M
                  (quotientSetupAtDivision M S factorBits
                    (cofactorBits.length + 1))))
            tail) tail [false] }
      ∧ (∀ i : Fin nStacks,
          quotientNonterminalRestartResultStacks M
            (quotientEvenNonterminalDispatchStacks M
              (quotientResultWrapperStacks M
                (quotientSetupAtDivision M S factorBits
                  (cofactorBits.length + 1))
                (quotientControllerSourceStackView M
                  (quotientSetupAtDivision M S factorBits
                    (cofactorBits.length + 1))))
            tail) tail [false] (quotientStack M i) = []))
    ∨ (∃ bit : Bool, ∃ tail : List Bool,
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientOddAfterSecondScratchPush M
              (quotientResultWrapperStacks M
                (quotientSetupAtDivision M S factorBits
                  (cofactorBits.length + 1))
                (quotientControllerSourceStackView M
                  (quotientSetupAtDivision M S factorBits
                    (cofactorBits.length + 1))))
              bit tail)
            tail [bit, true] }
      ∧ (∀ i : Fin nStacks,
          quotientNonterminalRestartResultStacks M
            (quotientOddAfterSecondScratchPush M
              (quotientResultWrapperStacks M
                (quotientSetupAtDivision M S factorBits
                  (cofactorBits.length + 1))
                (quotientControllerSourceStackView M
                  (quotientSetupAtDivision M S factorBits
                    (cofactorBits.length + 1))))
              bit tail)
            tail [bit, true] (quotientStack M i) = [])) := by
  classical
  let w := cofactorBits.length + 1
  let d := highBandBinaryValueLSB factorBits
  let dividend := false :: cofactorBits.reverse
  let marks := List.replicate w true
  let S₄ := quotientSetupAtDivision M S factorBits w
  let source := quotientControllerSourceStackView M S₄

  have hSetup :=
    quotientSetupAtDivision_reaches_quotientRoot
      M S state cofactorBits factorBits hStart
  have hInput :=
    quotientSetupAtDivision_sourceInput
      M S cofactorBits factorBits hStart
  have hNext :=
    quotientSetupAtDivision_nextInput
      M S factorBits w hStart.nextInputEmpty
  have hdiv' : d ∣ highBandBinaryValueFrom 0 dividend := by
    simpa [d, dividend] using
      highBandBinaryPreparedWords_dvd cofactorBits factorBits hdiv
  have hquotientPos' :
      0 < highBandBinaryValueFrom 0 dividend / d := by
    simpa [d, dividend, highBandBinaryValueFrom_preparedDividend] using
      hquotientPos

  have hPost :=
    binaryQuotientTM2Program_reaches_postdivision_of_dvd
      M S₄ none w d marks dividend source hInput hdiv' hquotientPos' hNext
  rcases hPost with hterminal | heven | hodd
  · rcases hterminal with ⟨final, hrun, hhalt⟩
    exact Or.inl ⟨final, hSetup.trans hrun, hhalt⟩
  · rcases heven with ⟨tail, hrun⟩
    have hEmpty :=
      quotientEvenNonterminalRestartResultStacks_allQuotientEmpty
        M S₄ w d marks dividend source tail hInput
    exact Or.inr (Or.inl ⟨tail, hSetup.trans hrun, by
      simpa [w, d, dividend, marks, S₄, source] using hEmpty⟩)
  · rcases hodd with ⟨bit, tail, hrun⟩
    have hEmpty :=
      quotientOddNonterminalRestartResultStacks_allQuotientEmpty
        M S₄ w d marks dividend source bit tail hInput
    exact Or.inr (Or.inr ⟨bit, tail, hSetup.trans hrun, by
      simpa [w, d, dividend, marks, S₄, source] using hEmpty⟩)

/-- The post-factor-save setup (alignment, width restoration, and divisor
transfer) leaves the persistent factor accumulator unchanged. -/
theorem quotientSetupAtDivision_factorAccumulator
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
    quotientTransferDivisorRunStacks_preserves M
      (quotientRestoreWidthRunStacks M width
        (quotientAlignRunStacks M
          (quotientSaveFactorRunStacks M S factorBits) width factorBits.length))
      factorBits.reverse (factorAccumulator M)
      (by intro h; cases h)
      (by intro h; cases h)
  exact hTransfer.trans (hRestore.trans hAlign)

/-- A complete factor round from the actual minFac-return boundary, with a
strong restart invariant: in either nonterminal case every quotient stack
and every original minFac stack is empty at the returned controller port.
This is the reusable machine-state contract for the next minFac invocation. -/
theorem quotientFactorRound_reaches_postdivision_with_full_reset
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (cofactorBits factorBits : List Bool)
    (hStart : HighBandBinaryQuotientSetupStart M cofactorBits factorBits S)
    (hdiv :
      highBandBinaryValueLSB factorBits ∣
        highBandBinaryValueLSB cofactorBits)
    (hquotientPos :
      0 < highBandBinaryValueLSB cofactorBits /
        highBandBinaryValueLSB factorBits)
    (hCofactorEmpty : S (persistentCofactor M) = [])
    (hOther : ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₁ →
      S (Sum.inl k) = []) :
    (∃ final : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        final
      ∧ final.l = none
      ∧ Computability.encodeNat
          (highBandBinaryValueLSB cofactorBits /
            highBandBinaryValueLSB factorBits) = [true]
      ∧ final.stk (factorAccumulator M) =
          quotientFactorAccumulatorPush M factorBits.reverse (S (factorAccumulator M)))
    ∨ (∃ tail : List Bool,
      Computability.encodeNat
          (highBandBinaryValueLSB cofactorBits /
            highBandBinaryValueLSB factorBits) = false :: tail
      ∧ Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        (quotientEvenRestartEndpoint M S cofactorBits factorBits tail)
      ∧ (∀ i : Fin nStacks,
          (quotientEvenRestartEndpoint M S cofactorBits factorBits tail).stk
            (quotientStack M i) = [])
      ∧ (∀ k : M.machine.tm.K,
          (quotientEvenRestartEndpoint M S cofactorBits factorBits tail).stk
            (Sum.inl k) = [])
      ∧ (quotientEvenRestartEndpoint M S cofactorBits factorBits tail).stk
          (nextInputBuffer M) =
            quotientNextWord M (tail.reverse ++ [false])
      ∧ (quotientEvenRestartEndpoint M S cofactorBits factorBits tail).stk
          (persistentCofactor M) =
            quotientCofactorWord M (false :: tail)
      ∧ (quotientEvenRestartEndpoint M S cofactorBits factorBits tail).stk
          (factorAccumulator M) =
            quotientFactorAccumulatorPush M factorBits.reverse (S (factorAccumulator M)))
    ∨ (∃ bit : Bool, ∃ tail : List Bool,
      Computability.encodeNat
          (highBandBinaryValueLSB cofactorBits /
            highBandBinaryValueLSB factorBits) = true :: bit :: tail
      ∧ Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        (quotientOddRestartEndpoint M S cofactorBits factorBits bit tail)
      ∧ (∀ i : Fin nStacks,
          (quotientOddRestartEndpoint M S cofactorBits factorBits bit tail).stk
            (quotientStack M i) = [])
      ∧ (∀ k : M.machine.tm.K,
          (quotientOddRestartEndpoint M S cofactorBits factorBits bit tail).stk
            (Sum.inl k) = [])
      ∧ (quotientOddRestartEndpoint M S cofactorBits factorBits bit tail).stk
          (nextInputBuffer M) =
            quotientNextWord M (tail.reverse ++ [bit, true])
      ∧ (quotientOddRestartEndpoint M S cofactorBits factorBits bit tail).stk
          (persistentCofactor M) =
            quotientCofactorWord M (true :: bit :: tail)
      ∧ (quotientOddRestartEndpoint M S cofactorBits factorBits bit tail).stk
          (factorAccumulator M) =
            quotientFactorAccumulatorPush M factorBits.reverse (S (factorAccumulator M))) := by
  classical
  let w := cofactorBits.length + 1
  let d := highBandBinaryValueLSB factorBits
  let dividend := false :: cofactorBits.reverse
  let marks := List.replicate w true
  let S₄ := quotientSetupAtDivision M S factorBits w
  let source := quotientControllerSourceStackView M S₄
  have hInput :=
    quotientSetupAtDivision_sourceInput M S cofactorBits factorBits hStart
  have hSetup :=
    quotientSetupAtDivision_reaches_quotientRoot
      M S state cofactorBits factorBits hStart
  have hNext :=
    quotientSetupAtDivision_nextInput
      M S factorBits w hStart.nextInputEmpty
  have hAccumulatorSetup :
      S₄ (factorAccumulator M) =
        quotientFactorAccumulatorPush M factorBits.reverse (S (factorAccumulator M)) := by
    show quotientSetupAtDivision M S factorBits w (factorAccumulator M) = _
    rw [quotientSetupAtDivision_factorAccumulator]
    exact quotientSaveFactorRunStacks_accumulator M S factorBits
  have hCofactorSetup :
      S₄ (persistentCofactor M) = [] := by
    show quotientSetupAtDivision M S factorBits w (persistentCofactor M) = []
    rw [quotientSetupAtDivision_preserves_persistentCofactor]
    exact hCofactorEmpty
  have hOtherSetup :
      ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₁ →
        S₄ (Sum.inl k) = [] := by
    intro k hk
    exact quotientSetupAtDivision_minFacStacks_empty M S factorBits w hOther k

  have hRound :=
    binaryQuotientTM2Program_reaches_postdivision_of_dvd_with_encoding
      M S₄ none w d marks dividend source hInput
      (by simpa [d, dividend] using
        highBandBinaryPreparedWords_dvd cofactorBits factorBits hdiv)
      (by
        simpa [d, dividend, highBandBinaryValueFrom_preparedDividend] using
          hquotientPos)
      hNext
  rcases hRound with hterminal | heven | hodd
  · rcases hterminal with ⟨final, hrun, hhalt, hencoding, hAccumulator⟩
    exact Or.inl ⟨final, hSetup.trans hrun, hhalt, by
      simpa [d, dividend, highBandBinaryValueFrom_preparedDividend] using hencoding,
      hAccumulator.trans hAccumulatorSetup⟩
  · rcases heven with ⟨tail, hencoding, hrun, hAccumulator⟩
    have hFull :=
      quotientEvenNonterminalRestartResultStacks_allMachineWorkEmpty
        M S factorBits w d marks dividend tail
        (by simpa [S₄, source] using hInput) hOther
    refine Or.inr (Or.inl ⟨tail, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩)
    · simpa [d, dividend, highBandBinaryValueFrom_preparedDividend,
        quotientEvenRestartEndpoint, w, S₄, source] using hencoding
    · first
      | exact hSetup.trans hrun
      | simpa [quotientEvenRestartEndpoint, w, S₄, source] using hSetup.trans hrun
    · simpa [quotientEvenRestartEndpoint, w, S₄, source] using hFull.1
    · simpa [quotientEvenRestartEndpoint, w, S₄, source] using hFull.2
    · exact (quotientEvenRestartEndpoint_buffers M S cofactorBits factorBits tail
        hCofactorSetup).1
    · exact (quotientEvenRestartEndpoint_buffers M S cofactorBits factorBits tail
        hCofactorSetup).2
    · exact hAccumulator.trans hAccumulatorSetup
  · rcases hodd with ⟨bit, tail, hencoding, hrun, hAccumulator⟩
    have hFull :=
      quotientOddNonterminalRestartResultStacks_allMachineWorkEmpty
        M S factorBits w d marks dividend bit tail
        (by simpa [S₄, source] using hInput) hOther
    refine Or.inr (Or.inr ⟨bit, tail, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩)
    · simpa [d, dividend, highBandBinaryValueFrom_preparedDividend,
        quotientOddRestartEndpoint, w, S₄, source] using hencoding
    · first
      | exact hSetup.trans hrun
      | simpa [quotientOddRestartEndpoint, w, S₄, source] using hSetup.trans hrun
    · simpa [quotientOddRestartEndpoint, w, S₄, source] using hFull.1
    · simpa [quotientOddRestartEndpoint, w, S₄, source] using hFull.2
    · exact (quotientOddRestartEndpoint_buffers M S cofactorBits factorBits bit tail
        hCofactorSetup hNext).1
    · exact (quotientOddRestartEndpoint_buffers M S cofactorBits factorBits bit tail
        hCofactorSetup hNext).2
    · exact hAccumulator.trans hAccumulatorSetup

/-- Starting with the exact minFac call-start contract, execute one actual
minFac invocation and one quotient round. The resulting nonterminal restart
port has every quotient stack and every original minFac stack empty. -/
theorem quotientMinFacCall_reaches_factorRound_with_full_reset
    (M : HighBandMinFacMachine)
    (n : ℕ) (hn : 0 < n)
    (base : QuotientAuxStackFamily M)
    (hbase : QuotientMinFacCallStart M n base) :
    ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientPrepareDividendLabel)
          var := Sum.inl M.machine.tm.initialState
          stk := quotientMinFacInitialStacks M n base }
        final
      ∧ (final.l = none
          ∧ Computability.encodeNat (n / Nat.minFac n) = [true]
          ∧ final.stk (factorAccumulator M) =
              quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac n)).reverse (base (.inl (false, true))) ∨
        (final.l = some (Sum.inr (.inl (true, true)))
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ ∃ tail : List Bool,
              Computability.encodeNat (n / Nat.minFac n) = false :: tail
              ∧ final.stk (nextInputBuffer M) =
                  quotientNextWord M (tail.reverse ++ [false])
              ∧ final.stk (persistentCofactor M) =
                  quotientCofactorWord M (false :: tail)
              ∧ final.stk (factorAccumulator M) =
                  quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac n)).reverse (base (.inl (false, true)))) ∨
        (final.l = some (Sum.inr (.inl (true, true)))
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ ∃ bit : Bool, ∃ tail : List Bool,
              Computability.encodeNat (n / Nat.minFac n) = true :: bit :: tail
              ∧ final.stk (nextInputBuffer M) =
                  quotientNextWord M (tail.reverse ++ [bit, true])
              ∧ final.stk (persistentCofactor M) =
                  quotientCofactorWord M (true :: bit :: tail)
              ∧ final.stk (factorAccumulator M) =
                  quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac n)).reverse (base (.inl (false, true))))) := by
  obtain ⟨Sret, hCall, hStart, hCofactorEmpty, hOther,
    hAccumulatorBase⟩ :=
    quotientMinFacCall_reaches_setupStart M n hn base hbase
  have hdiv :
      highBandBinaryValueLSB (Computability.encodeNat (Nat.minFac n)) ∣
        highBandBinaryValueLSB (Computability.encodeNat n) := by
    rw [highBandBinaryValueLSB_encodeNat,
      highBandBinaryValueLSB_encodeNat]
    exact Nat.minFac_dvd n
  have hquotientPos :
      0 < highBandBinaryValueLSB (Computability.encodeNat n) /
        highBandBinaryValueLSB (Computability.encodeNat (Nat.minFac n)) := by
    rw [highBandBinaryValueLSB_encodeNat,
      highBandBinaryValueLSB_encodeNat]
    exact Nat.div_pos (Nat.minFac_le hn) (Nat.minFac_pos n)
  have hRound :=
    quotientFactorRound_reaches_postdivision_with_full_reset
      M Sret (Sum.inl M.machine.tm.initialState)
      (Computability.encodeNat n)
      (Computability.encodeNat (Nat.minFac n))
      hStart hdiv hquotientPos hCofactorEmpty hOther
  rcases hRound with hterminal | heven | hodd
  · rcases hterminal with ⟨final, hrun, hhalt, hencoding, hAccumulator⟩
    exact ⟨final, hCall.trans hrun, Or.inl ⟨hhalt, by
      simpa [highBandBinaryValueLSB_encodeNat] using hencoding,
      by simpa [hAccumulatorBase] using hAccumulator⟩⟩
  · rcases heven with
      ⟨tail, hencoding, hrun, hQempty, hMinFacEmpty, hNextBuffer,
        hCofactorBuffer, hAccumulator⟩
    let final := quotientEvenRestartEndpoint M Sret
      (Computability.encodeNat n)
      (Computability.encodeNat (Nat.minFac n)) tail
    refine ⟨final, hCall.trans ?_, Or.inr (Or.inl ?_)⟩
    · first
      | exact hrun
      | simpa [final, quotientEvenRestartEndpoint] using hrun
    · refine ⟨by simp [final, quotientEvenRestartEndpoint], ?_, ?_, ?_⟩
      · simpa [final, quotientEvenRestartEndpoint] using hQempty
      · simpa [final, quotientEvenRestartEndpoint] using hMinFacEmpty
      · exact ⟨tail, by
          simpa [highBandBinaryValueLSB_encodeNat] using hencoding,
        by simpa [final, quotientEvenRestartEndpoint] using hNextBuffer,
        by simpa [final, quotientEvenRestartEndpoint] using hCofactorBuffer,
        by simpa [final, quotientEvenRestartEndpoint, hAccumulatorBase] using
          hAccumulator⟩
  · rcases hodd with
      ⟨bit, tail, hencoding, hrun, hQempty, hMinFacEmpty, hNextBuffer,
        hCofactorBuffer, hAccumulator⟩
    let final := quotientOddRestartEndpoint M Sret
      (Computability.encodeNat n)
      (Computability.encodeNat (Nat.minFac n)) bit tail
    refine ⟨final, hCall.trans ?_, Or.inr (Or.inr ?_)⟩
    · first
      | exact hrun
      | simpa [final, quotientOddRestartEndpoint] using hrun
    · refine ⟨by simp [final, quotientOddRestartEndpoint], ?_, ?_, ?_⟩
      · simpa [final, quotientOddRestartEndpoint] using hQempty
      · simpa [final, quotientOddRestartEndpoint] using hMinFacEmpty
      · exact ⟨bit, tail, by
          simpa [highBandBinaryValueLSB_encodeNat] using hencoding,
        by simpa [final, quotientOddRestartEndpoint] using hNextBuffer,
        by simpa [final, quotientOddRestartEndpoint] using hCofactorBuffer,
        by simpa [final, quotientOddRestartEndpoint, hAccumulatorBase] using
          hAccumulator⟩

/-- Complete first factor round from the actual public finite-machine
input, now with the full nonterminal reset theorem. The initial copy/restore
controller is included; on a restart, both the sixteen quotient stacks and
all original minFac stacks are empty. -/
theorem highBandMinFacQuotient_reaches_firstFactorRound_with_full_reset
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n) :
    ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n)) final
      ∧ (final.l = none
          ∧ Computability.encodeNat (n / Nat.minFac n) = [true]
          ∧ final.stk (factorAccumulator M) =
              quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac n)).reverse [] ∨
        (final.l = some (Sum.inr (.inl (true, true)))
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ (∃ tail : List Bool,
              Computability.encodeNat (n / Nat.minFac n) = false :: tail
              ∧ final.stk (nextInputBuffer M) =
                  quotientNextWord M (tail.reverse ++ [false])
              ∧ final.stk (persistentCofactor M) =
                  quotientCofactorWord M (false :: tail)
              ∧ final.stk (factorAccumulator M) =
                  quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac n)).reverse [])) ∨
        (final.l = some (Sum.inr (.inl (true, true)))
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ (∃ bit : Bool, ∃ tail : List Bool,
              Computability.encodeNat (n / Nat.minFac n) = true :: bit :: tail
              ∧ final.stk (nextInputBuffer M) =
                  quotientNextWord M (tail.reverse ++ [bit, true])
              ∧ final.stk (persistentCofactor M) =
                  quotientCofactorWord M (true :: bit :: tail)
              ∧ final.stk (factorAccumulator M) =
                  quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac n)).reverse []))) := by
  obtain ⟨Sfinal, hReach, hInput, hCofactor, hScratch, hNext,
    hOtherMinFac, hAccumulatorEmpty⟩ := quotientInitialRestore_reaches M n
  let base : QuotientAuxStackFamily M := quotientInitialAuxBase M Sfinal
  have hBaseAccumulator : base (.inl (false, true)) = [] := by
    change cast (congrArg List
      (persistentControllerStackAlphabet M (.inr (false, true))))
      (Sfinal (.inr (false, true))) = []
    rw [hAccumulatorEmpty]
    rfl
  have hbase : QuotientMinFacCallStart M n base := by
    refine ⟨?_, ?_, ?_⟩
    · change cast (congrArg List
          (persistentControllerStackAlphabet M (.inr (false, false))))
          (Sfinal (.inr (false, false))) = []
      rw [hNext]
      rfl
    · change cast (congrArg List
          (persistentControllerStackAlphabet M (.inr (true, false))))
          (Sfinal (.inr (true, false))) =
        quotientCofactorWord M (Computability.encodeNat n)
      rw [hCofactor]
      simp [highBandMinFacQuotientInput, quotientCofactorWord]
      rfl
    · intro i
      rfl

  have hInitialStacks :
      quotientMinFacInitialStacks M n base =
        persistentControllerLiftStacks M Sfinal := by
    funext k
    cases k with
    | inl k =>
        by_cases hk : k = M.machine.tm.k₀
        · subst k
          simp [quotientMinFacInitialStacks, quotientMinFacStacksOver,
            quotientInitialAuxBase, persistentControllerLiftStacks,
            highBandMinFacQuotientInput, hInput, Turing.initList]
        · have hSfinal : Sfinal (.inl k) = [] := hOtherMinFac k hk
          simp [quotientMinFacInitialStacks, quotientMinFacStacksOver,
            quotientInitialAuxBase, persistentControllerLiftStacks,
            hSfinal, hk, Turing.initList]
    | inr i =>
        cases i with
        | inl phase =>
            first
            | rfl
            | simp [base, quotientMinFacInitialStacks, quotientMinFacStacksOver,
                quotientInitialAuxBase, persistentControllerLiftStacks,
                persistentControllerStackAlphabet]
        | inr i =>
            first
            | rfl
            | simp [base, quotientMinFacInitialStacks, quotientMinFacStacksOver,
                quotientInitialAuxBase, persistentControllerLiftStacks]

  obtain ⟨final, hRound, hEnd⟩ :=
    quotientMinFacCall_reaches_factorRound_with_full_reset
      M n hn base hbase
  refine ⟨final, hReach.trans ?_, ?_⟩
  · rw [← hInitialStacks]
    exact hRound
  · have hb : base (.inl (false, true)) =
        ([] : List (QuotientLiftGlobalAlphabet M (factorAccumulator M))) :=
      hBaseAccumulator
    first
    | (simp only [hb, quotientFactorAccumulatorPush, List.append_nil] at hEnd ⊢
       exact hEnd)
    | simpa [hb, quotientFactorAccumulatorPush] using hEnd

/-- Load the quotient from a clean nonterminal restart port and begin
the next actual minFac/quotient factor round.

The hypotheses identify the two restart encodings:
* nextInputBuffer contains the controller's load-order word;
* persistentCofactor contains the same quotient in canonical LSB-first order.

The reset hypotheses ensure that every quotient work stack and every
original minFac stack is empty at entry. The loader therefore reconstructs
the exact next minFac input while preserving the factor accumulator. -/
theorem quotientRestart_reaches_nextFactorRound
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (loadBits cofactorBits : List Bool)
    (q : ℕ)
    (hQ : ∀ i : Fin nStacks, S (quotientStack M i) = [])
    (hMinFac : ∀ k : M.machine.tm.K, S (Sum.inl k) = [])
    (hNextBuffer :
      S (nextInputBuffer M) = quotientNextWord M loadBits)
    (hCofactor :
      S (persistentCofactor M) = quotientCofactorWord M cofactorBits)
    (hEncoding : cofactorBits = Computability.encodeNat q)
    (hLoadOrder : loadBits.reverse = cofactorBits)
    (hq : 0 < q) :
    ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr (.inl (true, true)))
          var := state
          stk := S }
        final
      ∧ (final.l = none
          ∧ Computability.encodeNat (q / Nat.minFac q) = [true]
          ∧ final.stk (factorAccumulator M) =
              quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac q)).reverse (S (factorAccumulator M)) ∨
        (final.l = some (Sum.inr (.inl (true, true)))
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ ∃ tail : List Bool,
              Computability.encodeNat (q / Nat.minFac q) = false :: tail
              ∧ final.stk (nextInputBuffer M) =
                  quotientNextWord M (tail.reverse ++ [false])
              ∧ final.stk (persistentCofactor M) =
                  quotientCofactorWord M (false :: tail)
              ∧ final.stk (factorAccumulator M) =
                  quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac q)).reverse (S (factorAccumulator M))) ∨
        (final.l = some (Sum.inr (.inl (true, true)))
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ ∃ bit : Bool, ∃ tail : List Bool,
              Computability.encodeNat (q / Nat.minFac q) = true :: bit :: tail
              ∧ final.stk (nextInputBuffer M) =
                  quotientNextWord M (tail.reverse ++ [bit, true])
              ∧ final.stk (persistentCofactor M) =
                  quotientCofactorWord M (true :: bit :: tail)
              ∧ final.stk (factorAccumulator M) =
                  quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac q)).reverse (S (factorAccumulator M)))) := by
  classical
  let S₀ := persistentStacksOfQuotient M S
  let loadWord :
      List (PersistentControllerAlphabet M (persistentInputStack M)) :=
    quotientNextWord M loadBits
  let S₁ := persistentLoadInputRunStacks M S₀ loadWord
  let base : QuotientAuxStackFamily M := quotientInitialAuxBase M S₁

  have hLift :
      persistentControllerLiftStacks M S₀ = S :=
    persistentControllerLiftStacks_ofQuotient M S hQ

  have hNext :
      S₀ (persistentNextInputStack M) = loadWord := by
    first
    | exact hNextBuffer
    | simpa [S₀, loadWord, persistentStacksOfQuotient,
        persistentNextInputStack, persistentControllerStack,
        nextInputBuffer, persistentControllerStackAlphabet] using hNextBuffer

  have hLoad :=
    persistentLoadInput_reaches_from_global_state
      M S₀ loadWord state hNext

  have hLoad' :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr (.inl (true, true)))
          var := state
          stk := S }
        { l := some (Sum.inr quotientPrepareDividendLabel)
          var := Sum.inl M.machine.tm.initialState
          stk := persistentControllerLiftStacks M S₁ } := by
    simpa [hLift, S₁] using hLoad

  have hInput₀ :
      S₀ (persistentInputStack M) = [] := by
    first
    | exact hMinFac M.machine.tm.k₀
    | simpa [S₀, persistentStacksOfQuotient,
        persistentInputStack, persistentControllerStack,
        persistentControllerStackAlphabet] using hMinFac M.machine.tm.k₀

  have hInputLoaded :
      S₁ (persistentInputStack M) =
        highBandMinFacQuotientInput M q := by
    show persistentLoadInputRunStacks M S₀ loadWord (persistentInputStack M) = _
    rw [persistentLoadInputRunStacks_input]
    have hLO : loadBits.reverse = Computability.encodeNat q :=
      hLoadOrder.trans hEncoding
    simp [loadWord, hInput₀, quotientNextWord, highBandMinFacQuotientInput]
    have hrev :
        (List.map (fun bit : Bool => (some (M.machine.inputAlphabet.symm bit) :
            Option (M.machine.tm.Γ M.machine.tm.k₀))) loadBits).reverse =
          List.map (some ∘ M.machine.inputAlphabet.symm)
            (Computability.encodeNat q) := by
      first
      | (rw [List.reverse_map, hLO]; rfl)
      | (rw [← List.map_reverse, hLO]; rfl)
    exact hrev

  have hNextLoaded :
      S₁ (persistentNextInputStack M) = [] :=
    persistentLoadInputRunStacks_next M S₀ loadWord

  have hCofactor₀ :
      S₀ (persistentCofactorStack M) =
        quotientCofactorWord M cofactorBits := by
    first
    | exact hCofactor
    | simpa [S₀, persistentStacksOfQuotient,
        persistentCofactorStack, persistentControllerStack,
        persistentCofactor, persistentControllerStackAlphabet] using hCofactor

  have hAccumulator₀ :
      S₀ (.inr (false, true)) = S (factorAccumulator M) := by
    first
    | rfl
    | simp [S₀, persistentStacksOfQuotient, persistentControllerStack,
        factorAccumulator]

  have hAccumulatorInputNe :
      (.inr (false, true) : PersistentControllerStackIndex M) ≠
        persistentInputStack M := by
    intro h
    cases h

  have hAccumulatorNextNe :
      (.inr (false, true) : PersistentControllerStackIndex M) ≠
        persistentNextInputStack M := by
    intro h
    cases h

  have hAccumulatorLoaded :
      S₁ (.inr (false, true)) = S (factorAccumulator M) := by
    exact
      (persistentLoadInputRunStacks_preserves M S₀ loadWord
        (.inr (false, true)) hAccumulatorInputNe hAccumulatorNextNe).trans
        hAccumulator₀

  have hBaseAccumulator :
      base (.inl (false, true)) = S (factorAccumulator M) := by
    change cast (congrArg List
      (persistentControllerStackAlphabet M (.inr (false, true))))
      (S₁ (.inr (false, true))) = S (factorAccumulator M)
    rw [hAccumulatorLoaded]
    try rfl

  have hCofactorLoaded :
      S₁ (persistentCofactorStack M) =
        quotientCofactorWord M cofactorBits := by
    exact
      (persistentLoadInputRunStacks_preserves M S₀ loadWord
        (persistentCofactorStack M)
        (by intro h; cases h)
        (by intro h; cases h)).trans hCofactor₀

  have hOtherLoaded :
      ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₀ →
        S₁ (.inl k) = [] := by
    intro k hk
    have h0 : S₀ (.inl k) = [] := by
      first
      | exact hMinFac k
      | simpa [S₀, persistentStacksOfQuotient,
          persistentControllerStack, persistentControllerStackAlphabet] using
          hMinFac k
    have hInputNe :
        (.inl k : PersistentControllerStackIndex M) ≠
          persistentInputStack M := by
      intro h
      change Sum.inl k = Sum.inl M.machine.tm.k₀ at h
      injection h with h'
      exact hk h'
    have hNextNe :
        (.inl k : PersistentControllerStackIndex M) ≠
          persistentNextInputStack M := by
      intro h
      cases h
    calc
      S₁ (.inl k) = S₀ (.inl k) :=
        persistentLoadInputRunStacks_preserves M S₀ loadWord
          (.inl k) hInputNe hNextNe
      _ = [] := h0

  have hbase : QuotientMinFacCallStart M q base := by
    refine ⟨?_, ?_, ?_⟩
    · change cast (congrArg List
          (persistentControllerStackAlphabet M (.inr (false, false))))
          (S₁ (.inr (false, false))) = []
      first
      | exact hNextLoaded
      | simpa [persistentNextInputStack, quotientInitialAuxBase] using hNextLoaded
    · change cast (congrArg List
          (persistentControllerStackAlphabet M (.inr (true, false))))
          (S₁ (.inr (true, false))) =
        quotientCofactorWord M (Computability.encodeNat q)
      rw [hCofactorLoaded, hEncoding]
      rfl
    · intro i
      rfl

  have hInitialStacks :
      quotientMinFacInitialStacks M q base =
        persistentControllerLiftStacks M S₁ := by
    funext k
    cases k with
    | inl k =>
        by_cases hk : k = M.machine.tm.k₀
        · subst k
          have hInit :
              (Turing.initList M.machine.tm
                (List.map M.machine.inputAlphabet.invFun
                  (Computability.encodeNat q))).stk M.machine.tm.k₀ =
                List.map M.machine.inputAlphabet.invFun
                  (Computability.encodeNat q) :=
            quotientInitList_input M.machine.tm _
          first
          | exact (congrArg (List.map some) hInit).trans hInputLoaded.symm
          | simp [quotientMinFacInitialStacks, quotientMinFacStacksOver,
              persistentControllerLiftStacks, hInputLoaded, hInit,
              highBandMinFacQuotientInput, persistentInputStack]
        · have hInit :
              (Turing.initList M.machine.tm
                (List.map M.machine.inputAlphabet.invFun
                  (Computability.encodeNat q))).stk k = [] :=
            quotientInitList_other M.machine.tm _ k hk
          have hLoaded : S₁ (.inl k) = [] := hOtherLoaded k hk
          first
          | exact (congrArg (List.map some) hInit).trans hLoaded.symm
          | simp [quotientMinFacInitialStacks, quotientMinFacStacksOver,
              persistentControllerLiftStacks, hInit, hLoaded,
              quotientInitialAuxBase]
    | inr i =>
        cases i with
        | inl phase =>
            first
            | rfl
            | simp [base, quotientMinFacInitialStacks, quotientMinFacStacksOver,
                quotientInitialAuxBase, persistentControllerLiftStacks,
                persistentControllerStackAlphabet]
        | inr i =>
            first
            | rfl
            | simp [base, quotientMinFacInitialStacks, quotientMinFacStacksOver,
                quotientInitialAuxBase, persistentControllerLiftStacks]

  obtain ⟨final, hRound, hEnd⟩ :=
    quotientMinFacCall_reaches_factorRound_with_full_reset
      M q hq base hbase
  have hRound' :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientPrepareDividendLabel)
          var := Sum.inl M.machine.tm.initialState
          stk := persistentControllerLiftStacks M S₁ }
        final := by
    rw [← hInitialStacks]
    exact hRound
  refine ⟨final, hLoad'.trans hRound', ?_⟩
  simpa [hBaseAccumulator] using hEnd

/-- Even nonterminal endpoint specialized successor theorem. -/
theorem quotientEvenRestart_reaches_nextFactorRound
    (M : HighBandMinFacMachine)
    (state : QuotientLiftGlobalState M)
    (S : QuotientControllerGadgetStacks M)
    (q : ℕ) (tail : List Bool)
    (hQ : ∀ i : Fin nStacks, S (quotientStack M i) = [])
    (hMinFac : ∀ k : M.machine.tm.K, S (Sum.inl k) = [])
    (hEncoding : Computability.encodeNat q = false :: tail)
    (hNext :
      S (nextInputBuffer M) =
        quotientNextWord M (tail.reverse ++ [false]))
    (hCofactor :
      S (persistentCofactor M) = quotientCofactorWord M (false :: tail))
    (hq : 0 < q) :
    ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr (.inl (true, true)))
          var := state
          stk := S }
        final
      ∧ (final.l = none
          ∧ Computability.encodeNat (q / Nat.minFac q) = [true]
          ∧ final.stk (factorAccumulator M) =
              quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac q)).reverse (S (factorAccumulator M)) ∨
        (final.l = some (Sum.inr (.inl (true, true)))
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ ∃ tail : List Bool,
              Computability.encodeNat (q / Nat.minFac q) = false :: tail
              ∧ final.stk (nextInputBuffer M) =
                  quotientNextWord M (tail.reverse ++ [false])
              ∧ final.stk (persistentCofactor M) =
                  quotientCofactorWord M (false :: tail)
              ∧ final.stk (factorAccumulator M) =
                  quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac q)).reverse (S (factorAccumulator M))) ∨
        (final.l = some (Sum.inr (.inl (true, true)))
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ ∃ bit : Bool, ∃ tail : List Bool,
              Computability.encodeNat (q / Nat.minFac q) = true :: bit :: tail
              ∧ final.stk (nextInputBuffer M) =
                  quotientNextWord M (tail.reverse ++ [bit, true])
              ∧ final.stk (persistentCofactor M) =
                  quotientCofactorWord M (true :: bit :: tail)
              ∧ final.stk (factorAccumulator M) =
                  quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac q)).reverse (S (factorAccumulator M)))) := by
  apply quotientRestart_reaches_nextFactorRound M S state
    (tail.reverse ++ [false]) (false :: tail) q
    hQ hMinFac hNext hCofactor hEncoding.symm
  · simp [List.reverse_append]
  · exact hq

/-- Odd nonterminal endpoint specialized successor theorem. -/
theorem quotientOddRestart_reaches_nextFactorRound
    (M : HighBandMinFacMachine)
    (state : QuotientLiftGlobalState M)
    (S : QuotientControllerGadgetStacks M)
    (q : ℕ) (bit : Bool) (tail : List Bool)
    (hQ : ∀ i : Fin nStacks, S (quotientStack M i) = [])
    (hMinFac : ∀ k : M.machine.tm.K, S (Sum.inl k) = [])
    (hEncoding : Computability.encodeNat q = true :: bit :: tail)
    (hNext :
      S (nextInputBuffer M) =
        quotientNextWord M (tail.reverse ++ [bit, true]))
    (hCofactor :
      S (persistentCofactor M) =
        quotientCofactorWord M (true :: bit :: tail))
    (hq : 0 < q) :
    ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr (.inl (true, true)))
          var := state
          stk := S }
        final
      ∧ (final.l = none
          ∧ Computability.encodeNat (q / Nat.minFac q) = [true]
          ∧ final.stk (factorAccumulator M) =
              quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac q)).reverse (S (factorAccumulator M)) ∨
        (final.l = some (Sum.inr (.inl (true, true)))
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ ∃ tail : List Bool,
              Computability.encodeNat (q / Nat.minFac q) = false :: tail
              ∧ final.stk (nextInputBuffer M) =
                  quotientNextWord M (tail.reverse ++ [false])
              ∧ final.stk (persistentCofactor M) =
                  quotientCofactorWord M (false :: tail)
              ∧ final.stk (factorAccumulator M) =
                  quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac q)).reverse (S (factorAccumulator M))) ∨
        (final.l = some (Sum.inr (.inl (true, true)))
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ ∃ bit : Bool, ∃ tail : List Bool,
              Computability.encodeNat (q / Nat.minFac q) = true :: bit :: tail
              ∧ final.stk (nextInputBuffer M) =
                  quotientNextWord M (tail.reverse ++ [bit, true])
              ∧ final.stk (persistentCofactor M) =
                  quotientCofactorWord M (true :: bit :: tail)
              ∧ final.stk (factorAccumulator M) =
                  quotientFactorAccumulatorPush M (Computability.encodeNat (Nat.minFac q)).reverse (S (factorAccumulator M)))) := by
  apply quotientRestart_reaches_nextFactorRound M S state
    (tail.reverse ++ [bit, true]) (true :: bit :: tail) q
    hQ hMinFac hNext hCofactor hEncoding.symm
  · simp [List.reverse_append]
  · exact hq

end HighBandBinaryQuotientTM2RestartIteration
end ThreeTen
end DirichletDivisor
