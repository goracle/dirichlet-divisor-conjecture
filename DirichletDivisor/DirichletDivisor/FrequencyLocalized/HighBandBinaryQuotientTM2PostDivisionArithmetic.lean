module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2PostDivision
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientComposition

@[expose] public section

/-!
# Derive post-division control flow from quotient arithmetic

The source quotient program's divisibility theorem gives the exact canonical
Mathlib encoding of the quotient.  Its trimming theorem also empties the
quotient scratch stack.  Since every positive natural has either encoding
[true], false :: bits, or true :: bit :: bits, these arithmetic facts feed
the three already-compiled controller branches directly.

The theorem below deliberately keeps the prepared source-input contract and
the initially empty next-input buffer explicit.  The remaining wrapper step
is to derive that source contract from the dividend-preparation, factor-save,
alignment, width-restoration, and divisor-transfer traces.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2PostDivisionArithmetic

open Computability
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientExec
open HighBandBinaryQuotientComposition
open HighBandBinaryQuotientTM2PostDivision
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2LiftTraceOver
open HighBandBinaryQuotientTM2ControllerLift

/-- Every positive natural has exactly one of the three output shapes used
by the quotient controller: one, even, or odd and greater than one. -/
theorem highBand_encodeNat_positive_dispatch_cases (n : ℕ)
    (hn : 0 < n) :
    encodeNat n = [true] ∨
      (∃ bits, encodeNat n = false :: bits) ∨
      (∃ bit bits, encodeNat n = true :: bit :: bits) := by
  cases henc : encodeNat n with
  | nil =>
      have hzeroEncoding : encodeNat 0 = [] := by
        simp [Computability.encodeNat, Computability.encodeNum]
      have hEq : encodeNat n = encodeNat 0 := by
        rw [hzeroEncoding]
        exact henc
      have hnzero : n = 0 :=
        Computability.encodingNatBool.encode_injective hEq
      omega
  | cons head tail =>
      cases head with
      | false =>
          exact Or.inr (Or.inl ⟨tail, rfl⟩)
      | true =>
          cases tail with
          | nil =>
              exact Or.inl rfl
          | cons bit bits =>
              exact Or.inr (Or.inr ⟨bit, bits, rfl⟩)

/-- Under the complete source input contract, the quotient program always
empties its quotient scratch stack.  This is the stack postcondition needed
by the combined TM2 dispatcher, and is independent of divisibility. -/
theorem highBandBinaryQuotient_binaryQuotientProgram_exec_sQ_empty
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (h : HighBandBinaryQuotientInput w d marks bits S) :
    (binaryQuotientProgram.exec S) sQ = [] := by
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
  change (stripQuotient.exec S₁) sQ = []
  exact hstrip.1

/-- One complete arithmetic quotient call now determines and executes the
actual post-division branch in the combined finite TM2 table.

The source input must satisfy HighBandBinaryQuotientInput, the divisor must
divide the dividend value, the resulting quotient must be positive, and the
wrapper's next-input buffer must initially be empty.  The conclusion is
exhaustive: halt for quotient one, or reach the persistent restart port via
the even or odd stream branch. -/
theorem binaryQuotientTM2Program_reaches_postdivision_of_dvd
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (state : Option Bool)
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (hInput : HighBandBinaryQuotientInput w d marks bits S)
    (hdiv : d ∣ highBandBinaryValueFrom 0 bits)
    (hquotientPos : 0 < highBandBinaryValueFrom 0 bits / d)
    (hNext : base (nextInputBuffer M) = []) :
    (∃ final : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state S))
        final
      ∧ final.l = none)
    ∨ (∃ tail : List Bool,
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state S))
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientEvenNonterminalDispatchStacks M
              (quotientResultWrapperStacks M base S) tail) tail [false] })
    ∨ (∃ bit : Bool, ∃ tail : List Bool,
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state S))
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientOddAfterSecondScratchPush M
              (quotientResultWrapperStacks M base S) bit tail)
            tail [bit, true] }) := by
  have hsource :=
    highBandBinaryQuotient_binaryQuotientProgram_exec_of_dvd
      w d marks bits S hInput hdiv
  have hQsource :=
    highBandBinaryQuotient_binaryQuotientProgram_exec_sQ_empty
      w d marks bits S hInput
  have hcases :=
    highBand_encodeNat_positive_dispatch_cases
      (highBandBinaryValueFrom 0 bits / d) hquotientPos
  rcases hcases with hterminal | heven | hodd
  · have hOut :
        (Prog.exec binaryQuotientProgram S) sOUT = [true] := by
      calc
        (Prog.exec binaryQuotientProgram S) sOUT =
            encodeNat (highBandBinaryValueFrom 0 bits / d) := hsource.1
        _ = [true] := hterminal
    exact Or.inl
      (binaryQuotientTM2Program_terminal_branch
        M base state S hNext hOut hQsource)
  · rcases heven with ⟨tail, hencoding⟩
    have hOut :
        (Prog.exec binaryQuotientProgram S) sOUT = false :: tail := by
      calc
        (Prog.exec binaryQuotientProgram S) sOUT =
            encodeNat (highBandBinaryValueFrom 0 bits / d) := hsource.1
        _ = false :: tail := hencoding
    exact Or.inr (Or.inl ⟨tail,
      binaryQuotientTM2Program_even_restart_branch
        M base state S tail hNext hOut hQsource⟩)
  · rcases hodd with ⟨bit, tail, hencoding⟩
    have hOut :
        (Prog.exec binaryQuotientProgram S) sOUT = true :: bit :: tail := by
      calc
        (Prog.exec binaryQuotientProgram S) sOUT =
            encodeNat (highBandBinaryValueFrom 0 bits / d) := hsource.1
        _ = true :: bit :: tail := hencoding
    exact Or.inr (Or.inr ⟨bit, tail,
      binaryQuotientTM2Program_odd_restart_branch
        M base state S bit tail hNext hOut hQsource⟩)

end HighBandBinaryQuotientTM2PostDivisionArithmetic
end ThreeTen
end DirichletDivisor
