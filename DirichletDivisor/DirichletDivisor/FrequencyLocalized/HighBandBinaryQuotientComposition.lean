module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientExec
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientSpec

@[expose] public section

/-!
# Composition and arithmetic correctness of the binary quotient program

The source execution proof is kept separate in
`HighBandBinaryQuotientExec`. This module packages its initial stack
contract, composes long division with canonical quotient trimming, and
connects the resulting output stack to Mathlib's `encodeNat`.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientComposition

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientExec
open Computability

/-- Complete initial-stack contract for the fixed-width quotient source
program. The divisor and dividend are represented by LSB-first and
MSB-first bit lists respectively; every work and output stack starts empty. -/
structure HighBandBinaryQuotientInput
    (w d : ℕ) (marks bits : List Bool) (S : Stacks) : Prop where
  widthPos : 1 ≤ w
  divisorPos : 0 < d
  divisorBound : d ≤ 2 ^ (w - 1)
  marksWidth : marks.length = w
  widthStack : S sW = marks
  dividendStack : S sNR = bits
  divisorStack : S sD = highBandBinaryBitsW w d
  remainderEmpty : S sR = []
  countEmpty : S sCNT = []
  temporaryEmpty : S sTMP = []
  dividendCopyEmpty : S sNT = []
  previousBitEmpty : S sPREV = []
  borrowEmpty : S sBOR = []
  differenceEmpty : S sDT = []
  shiftedEmpty : S sS = []
  candidateEmpty : S sX = []
  quotientEmpty : S sQ = []
  quotientMSBEmpty : S sQMSB = []
  outputEmpty : S sOUT = []
  seenEmpty : S sSEEN = []

/-- Exact execution of the complete source program: long division produces
the fixed-width remainder and the reversed quotient stream; the trimming
phase then converts that stream to the canonical LSB-first output. -/
theorem highBandBinaryQuotient_binaryQuotientProgram_exec
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (h : HighBandBinaryQuotientInput w d marks bits S) :
    (binaryQuotientProgram.exec S) sOUT =
        highBandStripAux false
          (highBandBinaryDivStream d 0 bits).1 []
      ∧ (binaryQuotientProgram.exec S) sR =
          highBandBinaryBitsW w
            (highBandBinaryDivStream d 0 bits).2
      ∧ (binaryQuotientProgram.exec S) sD =
          highBandBinaryBitsW w d := by
  let S₁ : Stacks := binaryLongDivision.exec S
  have hlong :=
    highBandBinaryQuotient_binaryLongDivision_exec
      w d marks bits S h.widthPos h.divisorPos h.divisorBound
      h.marksWidth h.widthStack h.dividendStack h.divisorStack
      h.remainderEmpty h.countEmpty h.temporaryEmpty
      h.dividendCopyEmpty h.previousBitEmpty h.borrowEmpty
      h.differenceEmpty h.shiftedEmpty h.candidateEmpty
      h.quotientEmpty
  dsimp only at hlong
  have hRLong :
      S₁ sR =
        highBandBinaryBitsW w (highBandBinaryDivStream d 0 bits).2 :=
    hlong.2.1
  have hDLong : S₁ sD = highBandBinaryBitsW w d :=
    hlong.2.2.1
  have hQLong :
      S₁ sQ = (highBandBinaryDivStream d 0 bits).1.reverse :=
    hlong.2.2.2.1

  have hQMSBLong : S₁ sQMSB = [] := by
    calc
      S₁ sQMSB = S sQMSB :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          binaryLongDivision S sQMSB (by decide)
      _ = [] := h.quotientMSBEmpty
  have hOUTLong : S₁ sOUT = [] := by
    calc
      S₁ sOUT = S sOUT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          binaryLongDivision S sOUT (by decide)
      _ = [] := h.outputEmpty
  have hSEENLong : S₁ sSEEN = [] := by
    calc
      S₁ sSEEN = S sSEEN :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          binaryLongDivision S sSEEN (by decide)
      _ = [] := h.seenEmpty

  have hstrip :=
    highBandBinaryQuotient_strip_exec S₁
      (highBandBinaryDivStream d 0 bits).1.reverse
      hQLong hQMSBLong hSEENLong hOUTLong
  dsimp only at hstrip

  have hRFinal :
      (stripQuotient.exec S₁) sR =
        highBandBinaryBitsW w
          (highBandBinaryDivStream d 0 bits).2 := by
    calc
      (stripQuotient.exec S₁) sR = S₁ sR :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sR (by decide)
      _ = highBandBinaryBitsW w
          (highBandBinaryDivStream d 0 bits).2 := hRLong
  have hDFinal :
      (stripQuotient.exec S₁) sD = highBandBinaryBitsW w d := by
    calc
      (stripQuotient.exec S₁) sD = S₁ sD :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          stripQuotient S₁ sD (by decide)
      _ = highBandBinaryBitsW w d := hDLong

  change
    (stripQuotient.exec S₁) sOUT =
        highBandStripAux false
          (highBandBinaryDivStream d 0 bits).1 []
      ∧ (stripQuotient.exec S₁) sR =
          highBandBinaryBitsW w
            (highBandBinaryDivStream d 0 bits).2
      ∧ (stripQuotient.exec S₁) sD = highBandBinaryBitsW w d
  exact
    ⟨by simpa [List.reverse_reverse] using hstrip.2.2.2,
      hRFinal, hDFinal⟩

/-- If the divisor divides the input word's value, the complete source
program outputs the canonical binary encoding of the exact quotient and
leaves a zero remainder. -/
theorem highBandBinaryQuotient_binaryQuotientProgram_exec_of_dvd
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (h : HighBandBinaryQuotientInput w d marks bits S)
    (hdiv : d ∣ highBandBinaryValueFrom 0 bits) :
    (binaryQuotientProgram.exec S) sOUT =
        encodeNat (highBandBinaryValueFrom 0 bits / d)
      ∧ (binaryQuotientProgram.exec S) sR =
          highBandBinaryBitsW w 0 := by
  have hcomp :=
    highBandBinaryQuotient_binaryQuotientProgram_exec w d marks bits S h
  have hencode :=
    highBandBinaryDivStream_encodeNat_of_dvd d h.divisorPos bits hdiv
  have hremMod :=
    highBandBinaryDivStream_remainder_eq_mod d h.divisorPos bits
  have hremZero :
      (highBandBinaryDivStream d 0 bits).2 = 0 := by
    rw [hremMod]
    exact Nat.mod_eq_zero_of_dvd hdiv
  refine ⟨hcomp.1.trans hencode, ?_⟩
  calc
    (binaryQuotientProgram.exec S) sR =
        highBandBinaryBitsW w
          (highBandBinaryDivStream d 0 bits).2 := hcomp.2.1
    _ = highBandBinaryBitsW w 0 := by rw [hremZero]

end HighBandBinaryQuotientComposition
end ThreeTen
end DirichletDivisor
