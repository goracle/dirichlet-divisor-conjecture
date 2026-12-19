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
    obtain ⟨final, hreach, hfinal, -⟩ :=
      binaryQuotientTM2Program_terminal_branch
        M base state S hNext hOut hQsource
    exact Or.inl ⟨final, hreach, hfinal⟩
  · rcases heven with ⟨tail, hencoding⟩
    have hOut :
        (Prog.exec binaryQuotientProgram S) sOUT = false :: tail := by
      calc
        (Prog.exec binaryQuotientProgram S) sOUT =
            encodeNat (highBandBinaryValueFrom 0 bits / d) := hsource.1
        _ = false :: tail := hencoding
    exact Or.inr (Or.inl ⟨tail,
      (binaryQuotientTM2Program_even_restart_branch
        M base state S tail hNext hOut hQsource).1⟩)
  · rcases hodd with ⟨bit, tail, hencoding⟩
    have hOut :
        (Prog.exec binaryQuotientProgram S) sOUT = true :: bit :: tail := by
      calc
        (Prog.exec binaryQuotientProgram S) sOUT =
            encodeNat (highBandBinaryValueFrom 0 bits / d) := hsource.1
        _ = true :: bit :: tail := hencoding
    exact Or.inr (Or.inr ⟨bit, tail,
      (binaryQuotientTM2Program_odd_restart_branch
        M base state S bit tail hNext hOut hQsource).1⟩)


/-- LSB-first value distributes over concatenation, with the right word
shifted by the length of the left word. -/
theorem highBandBinaryValueLSB_append
    (bits tail : List Bool) :
    highBandBinaryValueLSB (bits ++ tail) =
      highBandBinaryValueLSB bits +
        2 ^ bits.length * highBandBinaryValueLSB tail := by
  induction bits with
  | nil =>
      simp [highBandBinaryValueLSB]
  | cons bit bits ih =>
      simp only [List.cons_append, highBandBinaryValueLSB,
        List.length_cons, pow_succ]
      rw [ih]
      ring

/-- A word consisting only of false bits has LSB-first value zero. -/
theorem highBandBinaryValueLSB_replicate_false :
    ∀ padding : ℕ,
      highBandBinaryValueLSB (List.replicate padding false) = 0
  | 0 => rfl
  | padding + 1 => by
      rw [List.replicate_succ']
      rw [highBandBinaryValueLSB_append]
      simp [highBandBinaryValueLSB_replicate_false padding, highBandBinaryValueLSB]

/-- Appending high-order zeroes does not change an LSB-first value. -/
theorem highBandBinaryValueLSB_append_false
    (bits : List Bool) (padding : ℕ) :
    highBandBinaryValueLSB (bits ++ List.replicate padding false) =
      highBandBinaryValueLSB bits := by
  rw [highBandBinaryValueLSB_append,
    highBandBinaryValueLSB_replicate_false]
  simp


/-- The fixed-width LSB-first representation of a word is that word followed
by any requested number of high-order zeroes. -/
theorem highBandBinaryBitsW_append_false
    (bits : List Bool) (padding : ℕ) :
    highBandBinaryBitsW (bits.length + padding)
        (highBandBinaryValueLSB bits) =
      bits ++ List.replicate padding false := by
  have hlen :
      (bits ++ List.replicate padding false).length =
        bits.length + padding := by
    simp
  have hval :
      highBandBinaryValueLSB (bits ++ List.replicate padding false) =
        highBandBinaryValueLSB bits :=
    highBandBinaryValueLSB_append_false bits padding
  rw [← hlen, ← hval]
  exact highBandBinaryBitsW_value (bits ++ List.replicate padding false)

/-- Appending a suffix to an MSB-first word is equivalent to starting
the suffix scan at the value of the prefix. -/
theorem highBandBinaryValueFrom_append
    (v : ℕ) (bits tail : List Bool) :
    highBandBinaryValueFrom v (bits ++ tail) =
      highBandBinaryValueFrom
        (highBandBinaryValueFrom v bits) tail := by
  induction bits generalizing v with
  | nil =>
      rfl
  | cons bit bits ih =>
      change highBandBinaryValueFrom (2 * v + bit.toNat)
          (bits ++ tail) =
        highBandBinaryValueFrom
          (highBandBinaryValueFrom (2 * v + bit.toNat) bits) tail
      exact ih _

/-- MSB-first evaluation of the reversed word agrees with the LSB-first
value of the original word. -/
theorem highBandBinaryValueFrom_reverse
    (bits : List Bool) :
    highBandBinaryValueFrom 0 bits.reverse =
      highBandBinaryValueLSB bits := by
  induction bits with
  | nil =>
      rfl
  | cons bit bits ih =>
      calc
        highBandBinaryValueFrom 0 (bit :: bits).reverse =
            highBandBinaryValueFrom
              (highBandBinaryValueFrom 0 bits.reverse) [bit] := by
                rw [List.reverse_cons, highBandBinaryValueFrom_append]
        _ = 2 * highBandBinaryValueLSB bits + bit.toNat := by
              rw [ih]
              simp [highBandBinaryValueFrom]
        _ = highBandBinaryValueLSB (bit :: bits) := by
              simp [highBandBinaryValueLSB]
              ring

/-- The leading zero added by dividend preparation leaves the cofactor's
integer value unchanged. -/
theorem highBandBinaryValueFrom_preparedDividend
    (cofactorBits : List Bool) :
    highBandBinaryValueFrom 0 (false :: cofactorBits.reverse) =
      highBandBinaryValueLSB cofactorBits := by
  simp [highBandBinaryValueFrom, highBandBinaryValueFrom_reverse]

/-- Arithmetic contract of the two bit words produced by controller setup.

The cofactor is stored LSB-first. Dividend preparation reverses it to
MSB-first and prepends a zero. Factor-save/alignment/transfer put the
LSB-first factor word on the divisor stack, followed by the zero padding
needed to reach the dividend width. If the factor word fits in the original
cofactor width, the resulting divisor is within the strict half-width bound
required by restoring division. -/
theorem highBandBinaryPreparedWords_spec
    (cofactorBits factorBits : List Bool)
    (hfit : factorBits.length ≤ cofactorBits.length)
    (hfactorPos : 0 < highBandBinaryValueLSB factorBits) :
    1 ≤ cofactorBits.length + 1
      ∧ 0 < highBandBinaryValueLSB factorBits
      ∧ highBandBinaryValueLSB factorBits ≤
          2 ^ ((cofactorBits.length + 1) - 1)
      ∧ (false :: cofactorBits.reverse).length =
          cofactorBits.length + 1
      ∧ highBandBinaryValueFrom 0
          (false :: cofactorBits.reverse) =
            highBandBinaryValueLSB cofactorBits
      ∧ factorBits ++
          List.replicate
            ((cofactorBits.length + 1) - factorBits.length) false =
          highBandBinaryBitsW (cofactorBits.length + 1)
            (highBandBinaryValueLSB factorBits) := by
  have hpow : 2 ^ factorBits.length ≤ 2 ^ cofactorBits.length := by
    exact Nat.pow_le_pow_right (by norm_num) hfit
  have hbound :
      highBandBinaryValueLSB factorBits ≤
        2 ^ cofactorBits.length :=
    (highBandBinaryValueLSB_lt factorBits).le.trans hpow
  have hpad :
      factorBits.length +
          ((cofactorBits.length + 1) - factorBits.length) =
        cofactorBits.length + 1 := by
    omega
  refine ⟨by omega, hfactorPos, ?_, by simp, ?_, ?_⟩
  · simpa using hbound
  · exact highBandBinaryValueFrom_preparedDividend cofactorBits
  · calc
      factorBits ++
          List.replicate
            ((cofactorBits.length + 1) - factorBits.length) false =
        highBandBinaryBitsW
          (factorBits.length +
            ((cofactorBits.length + 1) - factorBits.length))
          (highBandBinaryValueLSB factorBits) :=
        (highBandBinaryBitsW_append_false factorBits
          ((cofactorBits.length + 1) - factorBits.length)).symm
      _ = highBandBinaryBitsW (cofactorBits.length + 1)
          (highBandBinaryValueLSB factorBits) := by rw [hpad]

/-- Divisibility of the factor into the cofactor transfers unchanged to the
MSB-first, leading-zero-padded dividend supplied to the source routine. -/
theorem highBandBinaryPreparedWords_dvd
    (cofactorBits factorBits : List Bool)
    (hdiv :
      highBandBinaryValueLSB factorBits ∣
        highBandBinaryValueLSB cofactorBits) :
    highBandBinaryValueLSB factorBits ∣
      highBandBinaryValueFrom 0 (false :: cofactorBits.reverse) := by
  rw [highBandBinaryValueFrom_preparedDividend]
  exact hdiv


/-- The exact Boolean-stack snapshot expected at quotient entry when the
persistent cofactor and selected factor have the supplied LSB-first words.
Every work/output stack is empty; only the width, dividend, and divisor
stacks are populated. -/
def highBandBinaryPreparedStacks
    (cofactorBits factorBits : List Bool) : Stacks :=
  fun k =>
    if k = sW then
      List.replicate (cofactorBits.length + 1) true
    else if k = sNR then
      false :: cofactorBits.reverse
    else if k = sD then
      factorBits ++
        List.replicate
          ((cofactorBits.length + 1) - factorBits.length) false
    else
      []

/-- The canonical prepared-stack snapshot satisfies the complete source
quotient input contract whenever the factor word fits the cofactor width. -/
theorem highBandBinaryPreparedStacks_input
    (cofactorBits factorBits : List Bool)
    (hfit : factorBits.length ≤ cofactorBits.length)
    (hfactorPos : 0 < highBandBinaryValueLSB factorBits) :
    HighBandBinaryQuotientInput
      (cofactorBits.length + 1)
      (highBandBinaryValueLSB factorBits)
      (List.replicate (cofactorBits.length + 1) true)
      (false :: cofactorBits.reverse)
      (highBandBinaryPreparedStacks cofactorBits factorBits) := by
  rcases highBandBinaryPreparedWords_spec
      cofactorBits factorBits hfit hfactorPos with
    ⟨hw, hd, hdbound, hbits, hvalue, hdivisor⟩
  refine
    { widthPos := hw
      divisorPos := hd
      divisorBound := hdbound
      marksWidth := by simp
      widthStack := by
        simp [highBandBinaryPreparedStacks, sW]
      dividendStack := by
        simp [highBandBinaryPreparedStacks, sNR, sW]
      divisorStack := by
        simpa [highBandBinaryPreparedStacks, sD, sNR, sW] using hdivisor
      remainderEmpty := by
        simp [highBandBinaryPreparedStacks, sR, sD, sNR, sW]
      countEmpty := by
        simp [highBandBinaryPreparedStacks, sCNT, sD, sNR, sW]
      temporaryEmpty := by
        simp [highBandBinaryPreparedStacks, sTMP, sD, sNR, sW]
      dividendCopyEmpty := by
        simp [highBandBinaryPreparedStacks, sNT, sD, sNR, sW]
      previousBitEmpty := by
        simp [highBandBinaryPreparedStacks, sPREV, sD, sNR, sW]
      borrowEmpty := by
        simp [highBandBinaryPreparedStacks, sBOR, sD, sNR, sW]
      differenceEmpty := by
        simp [highBandBinaryPreparedStacks, sDT, sD, sNR, sW]
      shiftedEmpty := by
        simp [highBandBinaryPreparedStacks, sS, sD, sNR, sW]
      candidateEmpty := by
        simp [highBandBinaryPreparedStacks, sX, sD, sNR, sW]
      quotientEmpty := by
        simp [highBandBinaryPreparedStacks, sQ, sD, sNR, sW]
      quotientMSBEmpty := by
        simp [highBandBinaryPreparedStacks, sQMSB, sD, sNR, sW]
      outputEmpty := by
        simp [highBandBinaryPreparedStacks, sOUT, sD, sNR, sW]
      seenEmpty := by
        simp [highBandBinaryPreparedStacks, sSEEN, sD, sNR, sW] }

/-- Source-level factor/cofactor words, with their actual fixed-width
quotient-stack initialization, now feed directly into the combined TM2
post-division theorem. This is the arithmetic/controller interface before
the remaining theorem identifying the controller's composed setup snapshot
with highBandBinaryPreparedStacks. -/
theorem binaryQuotientTM2Program_reaches_postdivision_of_factor_dvd
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (state : Option Bool)
    (cofactorBits factorBits : List Bool)
    (hfit : factorBits.length ≤ cofactorBits.length)
    (hfactorPos : 0 < highBandBinaryValueLSB factorBits)
    (hdiv :
      highBandBinaryValueLSB factorBits ∣
        highBandBinaryValueLSB cofactorBits)
    (hquotientPos :
      0 < highBandBinaryValueLSB cofactorBits /
        highBandBinaryValueLSB factorBits)
    (hNext : base (nextInputBuffer M) = []) :
    (∃ final : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state
            (highBandBinaryPreparedStacks cofactorBits factorBits)))
        final
      ∧ final.l = none)
    ∨ (∃ tail : List Bool,
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state
            (highBandBinaryPreparedStacks cofactorBits factorBits)))
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientEvenNonterminalDispatchStacks M
              (quotientResultWrapperStacks M base
                (highBandBinaryPreparedStacks cofactorBits factorBits)) tail)
            tail [false] })
    ∨ (∃ bit : Bool, ∃ tail : List Bool,
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state
            (highBandBinaryPreparedStacks cofactorBits factorBits)))
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientOddAfterSecondScratchPush M
              (quotientResultWrapperStacks M base
                (highBandBinaryPreparedStacks cofactorBits factorBits))
              bit tail)
            tail [bit, true] }) := by
  apply binaryQuotientTM2Program_reaches_postdivision_of_dvd
    M base state (cofactorBits.length + 1)
    (highBandBinaryValueLSB factorBits)
    (List.replicate (cofactorBits.length + 1) true)
    (false :: cofactorBits.reverse)
    (highBandBinaryPreparedStacks cofactorBits factorBits)
    (highBandBinaryPreparedStacks_input cofactorBits factorBits hfit hfactorPos)
    ?_ (by rw [highBandBinaryValueFrom_preparedDividend]; exact hquotientPos) hNext
  simpa [highBandBinaryValueFrom_preparedDividend] using hdiv

/-- The exact post-division dispatcher trace together with the canonical
binary word selected by its terminal/even/odd branch. This keeps the
quotient-encoding witness available for the next minFac-call induction. -/
theorem binaryQuotientTM2Program_reaches_postdivision_of_dvd_with_encoding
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
      ∧ final.l = none
      ∧ encodeNat (highBandBinaryValueFrom 0 bits / d) = [true]
      ∧ final.stk (factorAccumulator M) = base (factorAccumulator M))
    ∨ (∃ tail : List Bool,
      encodeNat (highBandBinaryValueFrom 0 bits / d) = false :: tail
      ∧ Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state S))
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientEvenNonterminalDispatchStacks M
              (quotientResultWrapperStacks M base S) tail) tail [false] }
      ∧ (quotientNonterminalRestartResultStacks M
          (quotientEvenNonterminalDispatchStacks M
            (quotientResultWrapperStacks M base S) tail) tail [false])
          (factorAccumulator M) = base (factorAccumulator M))
    ∨ (∃ bit : Bool, ∃ tail : List Bool,
      encodeNat (highBandBinaryValueFrom 0 bits / d) = true :: bit :: tail
      ∧ Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state S))
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientOddAfterSecondScratchPush M
              (quotientResultWrapperStacks M base S) bit tail)
            tail [bit, true] }
      ∧ (quotientNonterminalRestartResultStacks M
          (quotientOddAfterSecondScratchPush M
            (quotientResultWrapperStacks M base S) bit tail)
          tail [bit, true]) (factorAccumulator M) =
            base (factorAccumulator M)) := by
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
    have hrun :=
      binaryQuotientTM2Program_terminal_branch
        M base state S hNext hOut hQsource
    obtain ⟨final, hreach, hfinal, hterminalAcc⟩ := hrun
    exact Or.inl ⟨final, hreach, hfinal, hterminal, hterminalAcc⟩
  · rcases heven with ⟨tail, hencoding⟩
    have hOut :
        (Prog.exec binaryQuotientProgram S) sOUT = false :: tail := by
      calc
        (Prog.exec binaryQuotientProgram S) sOUT =
            encodeNat (highBandBinaryValueFrom 0 bits / d) := hsource.1
        _ = false :: tail := hencoding
    rcases binaryQuotientTM2Program_even_restart_branch
        M base state S tail hNext hOut hQsource with ⟨hreach, hacc⟩
    exact Or.inr (Or.inl ⟨tail, hencoding, hreach, hacc⟩)
  · rcases hodd with ⟨bit, tail, hencoding⟩
    have hOut :
        (Prog.exec binaryQuotientProgram S) sOUT = true :: bit :: tail := by
      calc
        (Prog.exec binaryQuotientProgram S) sOUT =
            encodeNat (highBandBinaryValueFrom 0 bits / d) := hsource.1
        _ = true :: bit :: tail := hencoding
    rcases binaryQuotientTM2Program_odd_restart_branch
        M base state S bit tail hNext hOut hQsource with ⟨hreach, hacc⟩
    exact Or.inr (Or.inr ⟨bit, tail, hencoding, hreach, hacc⟩)

end HighBandBinaryQuotientTM2PostDivisionArithmetic
end ThreeTen
end DirichletDivisor
