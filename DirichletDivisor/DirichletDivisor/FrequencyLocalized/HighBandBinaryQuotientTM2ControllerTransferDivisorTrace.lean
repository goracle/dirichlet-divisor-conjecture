module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTransferDivisorSteps

@[expose] public section

/-!
# Divisor transfer: arbitrary-length loop invariant and reachability

Draining an MSB-first word from sQ and pushing each bit onto sD reverses its
order. The result is therefore the original LSB-first factor word followed
by the high-order zero padding produced by alignment.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- Recursive stack snapshot after transferring every bit in the q-buffer. -/
noncomputable def quotientTransferDivisorRunStacks
    (M : HighBandMinFacMachine) :
    List Bool → QuotientControllerGadgetStacks M →
      QuotientControllerGadgetStacks M
  | [], S => quotientTransferDivisorDoneStacks M S
  | bit :: bits, S =>
      quotientTransferDivisorRunStacks M
        (quotientTransferDivisorPushStacks M S bit bits) bits

/-- Transfer always empties the factor scratch stack. -/
theorem quotientTransferDivisorRunStacks_q
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientTransferDivisorRunStacks M S bits
      (quotientTransferQStack M) = [] := by
  induction bits generalizing S with
  | nil =>
      exact quotientTransferDivisorDoneStacks_q M S
  | cons bit bits ih =>
      change quotientTransferDivisorRunStacks M
        (quotientTransferDivisorPushStacks M S bit bits) bits
        (quotientTransferQStack M) = []
      exact ih (quotientTransferDivisorPushStacks M S bit bits)

/-- The transferred word is reversed on sD, ahead of its previous contents. -/
theorem quotientTransferDivisorRunStacks_divisor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientTransferDivisorRunStacks M S bits
      (quotientTransferDStack M) =
        bits.reverse ++ S (quotientTransferDStack M) := by
  induction bits generalizing S with
  | nil =>
      exact quotientTransferDivisorDoneStacks_divisor M S
  | cons bit bits ih =>
      change quotientTransferDivisorRunStacks M
        (quotientTransferDivisorPushStacks M S bit bits) bits
        (quotientTransferDStack M) =
          (bit :: bits).reverse ++ S (quotientTransferDStack M)
      rw [ih, quotientTransferDivisorPushStacks_divisor,
        List.reverse_cons, List.append_assoc]
      rfl

private theorem highBandMinFacQuotientProgram_transferDivisor
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M (Sum.inr quotientTransferDivisorLabel) =
      quotientTransferDivisorStmt M := rfl

private theorem quotientTransferDivisor_edge
    (M : HighBandMinFacMachine) (state : Option Bool)
    (S : QuotientControllerGadgetStacks M)
    (c : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M))
    (hStep : Turing.TM2.stepAux (quotientTransferDivisorStmt M)
      (quotientEmbedState M state) S = c) :
    c ∈ Turing.TM2.step (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientTransferDivisorLabel)
        var := quotientEmbedState M state
        stk := S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  change c ∈ some (Turing.TM2.stepAux
    (highBandMinFacQuotientProgram M (Sum.inr quotientTransferDivisorLabel))
    (quotientEmbedState M state) S)
  rw [highBandMinFacQuotientProgram_transferDivisor, hStep]
  rfl

/-- Drain all buffered factor bits and enter the quotient syntax-tree root.
If sQ initially contains `word`, then sQ is empty at the destination and
sD has `word.reverse` prepended to its previous contents. -/
theorem quotientTransferDivisor_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (word : List Bool)
    (hQ : S (quotientTransferQStack M) = word) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientTransferDivisorLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := some (Sum.inr
          (quotientProgramNodeLabel (progNodeEntry binaryQuotientProgram)))
        var := quotientEmbedState M none
        stk := quotientTransferDivisorRunStacks M S word } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction word generalizing S state with
  | nil =>
      have hStep := quotientTransferDivisorStmt_empty_step M S state hQ
      have hEdge := quotientTransferDivisor_edge M state S _ hStep
      exact Relation.ReflTransGen.single hEdge
  | cons bit bits ih =>
      have hHead : S (quotientTransferQStack M) = bit :: bits := hQ
      let S' := quotientTransferDivisorPushStacks M S bit bits
      have hStep := quotientTransferDivisorStmt_present_step M S state bit bits hHead
      have hEdge : ({ l := some (Sum.inr quotientTransferDivisorLabel)
          var := quotientEmbedState M (some bit)
          stk := S' } :
          Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientTransferDivisorLabel)
              var := quotientEmbedState M state
              stk := S } := by
        change ({ l := some (Sum.inr quotientTransferDivisorLabel)
            var := quotientEmbedState M (some bit)
            stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientTransferDivisorLabel))
            (quotientEmbedState M state) S)
        rw [highBandMinFacQuotientProgram_transferDivisor, hStep]
        rfl
      have hTail : S' (quotientTransferQStack M) = bits := by
        simpa [S'] using quotientTransferDivisorPushStacks_q M S bit bits
      have hRest := ih S' (some bit) hTail
      exact Relation.ReflTransGen.head hEdge hRest

/-- The factor-save buffer stores the reverse of the canonical LSB-first
encoding. Transferring it therefore restores the canonical factor bits on sD. -/
theorem quotientTransferDivisorRunStacks_factor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (factorBits : List Bool) :
    quotientTransferDivisorRunStacks M S factorBits.reverse
      (quotientTransferDStack M) =
        factorBits ++ S (quotientTransferDStack M) := by
  rw [quotientTransferDivisorRunStacks_divisor,
    List.reverse_reverse]

/-- With the alignment zero-padding already on sD, transferring a canonical
factor word reconstructs its LSB-first encoding followed by those high zeroes. -/
theorem quotientTransferDivisorRunStacks_factor_padded
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (w e : ℕ)
    (prior : List (QuotientLiftGlobalAlphabet M (quotientTransferDStack M)))
    (hDivisor : S (quotientTransferDStack M) =
      quotientAlignDivisorWord M (w - e) ++ prior) :
    quotientTransferDivisorRunStacks M S factorBits.reverse
      (quotientTransferDStack M) =
        factorBits ++ (quotientAlignDivisorWord M (w - e) ++ prior) := by
  rw [quotientTransferDivisorRunStacks_factor, hDivisor]

/-- Factor-specific form of the transfer reachability theorem. -/
theorem quotientTransferDivisor_factor_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (factorBits : List Bool)
    (hQ : S (quotientTransferQStack M) = factorBits.reverse) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientTransferDivisorLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := some (Sum.inr
          (quotientProgramNodeLabel (progNodeEntry binaryQuotientProgram)))
        var := quotientEmbedState M none
        stk := quotientTransferDivisorRunStacks M S factorBits.reverse } := by
  exact quotientTransferDivisor_reaches M S state factorBits.reverse hQ

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
