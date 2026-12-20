module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2PostDivisionArithmetic

@[expose] public section

/-!
# Scratch-stack postcondition for the complete quotient source program

The division-loop and quotient-trimming proofs already track their scratch
resources internally. This module exposes those facts as one postcondition:
after the complete source quotient program, every non-payload workspace
stack is empty. These are precisely the ten quotient stacks not cleared by
the terminal controller's explicit six-stack cleanup.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2PostDivisionScratch

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientExec
open HighBandBinaryQuotientComposition
open HighBandBinaryQuotientTM2PostDivisionArithmetic
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout

/-- Complete source execution empties all ten quotient scratch stacks that
are not among the six stacks explicitly cleared by the terminal controller. -/
theorem binaryQuotientProgram_exec_scratch_empty
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (hInput : HighBandBinaryQuotientInput w d marks bits S) :
    let T := binaryQuotientProgram.exec S
    T sCNT = []
      ∧ T sTMP = []
      ∧ T sNT = []
      ∧ T sPREV = []
      ∧ T sBOR = []
      ∧ T sDT = []
      ∧ T sS = []
      ∧ T sX = []
      ∧ T sQ = []
      ∧ T sQMSB = [] := by
  let S₁ : Stacks := binaryLongDivision.exec S
  have hLong :=
    highBandBinaryQuotient_binaryLongDivision_exec
      w d marks bits S hInput.widthPos hInput.divisorPos
      hInput.divisorBound hInput.marksWidth hInput.widthStack
      hInput.dividendStack hInput.divisorStack hInput.remainderEmpty
      hInput.countEmpty hInput.temporaryEmpty hInput.dividendCopyEmpty
      hInput.previousBitEmpty hInput.borrowEmpty hInput.differenceEmpty
      hInput.shiftedEmpty hInput.candidateEmpty hInput.quotientEmpty
  dsimp only at hLong
  rcases hLong with
    ⟨_hNR, _hR, _hD, hQ, _hW, hCNT, hTMP, hNT,
      hPREV, hBOR, hDT, hS, hX⟩
  have hQMSB :
      S₁ sQMSB = [] := by
    calc
      S₁ sQMSB = S sQMSB :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          binaryLongDivision S sQMSB (by decide)
      _ = [] := hInput.quotientMSBEmpty
  have hOUT :
      S₁ sOUT = [] := by
    calc
      S₁ sOUT = S sOUT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          binaryLongDivision S sOUT (by decide)
      _ = [] := hInput.outputEmpty
  have hSEEN :
      S₁ sSEEN = [] := by
    calc
      S₁ sSEEN = S sSEEN :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          binaryLongDivision S sSEEN (by decide)
      _ = [] := hInput.seenEmpty
  have hStrip :=
    highBandBinaryQuotient_strip_exec S₁
      (highBandBinaryDivStream d 0 bits).1.reverse
      hQ hQMSB hSEEN hOUT
  dsimp only at hStrip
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
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hStrip.1, hStrip.2.1⟩
  · calc
      (stripQuotient.exec S₁) sCNT = S₁ sCNT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sCNT (by decide)
      _ = [] := hCNT
  · calc
      (stripQuotient.exec S₁) sTMP = S₁ sTMP :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sTMP (by decide)
      _ = [] := hTMP
  · calc
      (stripQuotient.exec S₁) sNT = S₁ sNT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sNT (by decide)
      _ = [] := hNT
  · calc
      (stripQuotient.exec S₁) sPREV = S₁ sPREV :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sPREV (by decide)
      _ = [] := hPREV
  · calc
      (stripQuotient.exec S₁) sBOR = S₁ sBOR :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sBOR (by decide)
      _ = [] := hBOR
  · calc
      (stripQuotient.exec S₁) sDT = S₁ sDT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sDT (by decide)
      _ = [] := hDT
  · calc
      (stripQuotient.exec S₁) sS = S₁ sS :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sS (by decide)
      _ = [] := hS
  · calc
      (stripQuotient.exec S₁) sX = S₁ sX :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sX (by decide)
      _ = [] := hX

/-- Transfer the ten source-level scratch postconditions to the actual
persistent-controller quotient-stack view immediately after division. -/
theorem quotientPostDivision_scratchStacks_empty
    (M : HighBandMinFacMachine)
    (SPost : QuotientControllerGadgetStacks M)
    (source : Stacks)
    (w d : ℕ) (marks bits : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks bits source)
    (hPost : ∀ i : Fin nStacks,
      SPost (quotientStack M i) =
        binaryQuotientProgram.exec source i.val) :
    SPost (quotientStack M ⟨sCNT, by decide⟩) = []
    ∧ SPost (quotientStack M ⟨sTMP, by decide⟩) = []
    ∧ SPost (quotientStack M ⟨sNT, by decide⟩) = []
    ∧ SPost (quotientStack M ⟨sPREV, by decide⟩) = []
    ∧ SPost (quotientStack M ⟨sBOR, by decide⟩) = []
    ∧ SPost (quotientStack M ⟨sDT, by decide⟩) = []
    ∧ SPost (quotientStack M ⟨sS, by decide⟩) = []
    ∧ SPost (quotientStack M ⟨sX, by decide⟩) = []
    ∧ SPost (quotientStack M ⟨sQ, by decide⟩) = []
    ∧ SPost (quotientStack M ⟨sQMSB, by decide⟩) = [] := by
  have hSource :=
    binaryQuotientProgram_exec_scratch_empty w d marks bits source hInput
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hPost ⟨sCNT, by decide⟩]
    exact hSource.1
  · rw [hPost ⟨sTMP, by decide⟩]
    exact hSource.2.1
  · rw [hPost ⟨sNT, by decide⟩]
    exact hSource.2.2.1
  · rw [hPost ⟨sPREV, by decide⟩]
    exact hSource.2.2.2.1
  · rw [hPost ⟨sBOR, by decide⟩]
    exact hSource.2.2.2.2.1
  · rw [hPost ⟨sDT, by decide⟩]
    exact hSource.2.2.2.2.2.1
  · rw [hPost ⟨sS, by decide⟩]
    exact hSource.2.2.2.2.2.2.1
  · rw [hPost ⟨sX, by decide⟩]
    exact hSource.2.2.2.2.2.2.2.1
  · rw [hPost ⟨sQ, by decide⟩]
    exact hSource.2.2.2.2.2.2.2.2.1
  · rw [hPost ⟨sQMSB, by decide⟩]
    exact hSource.2.2.2.2.2.2.2.2.2

end HighBandBinaryQuotientTM2PostDivisionScratch
end ThreeTen
end DirichletDivisor
