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
    QuotientControllerGadgetStacks M → List Bool →
      QuotientControllerGadgetStacks M
  | S, [] => quotientTransferDivisorDoneStacks M S
  | S, bit :: bits =>
      quotientTransferDivisorRunStacks M
        (quotientTransferDivisorPushStacks M S bit bits) bits

/-- The word transferred onto sD, typed on the divisor alphabet: the reversal of
the drained bits. -/
def quotientTransferWord (M : HighBandMinFacMachine) (bits : List Bool) :
    List (QuotientLiftGlobalAlphabet M (quotientTransferDStack M)) :=
  bits.reverse

/-- A factor word typed on the divisor alphabet. -/
def quotientTransferFactorWord (M : HighBandMinFacMachine) (bits : List Bool) :
    List (QuotientLiftGlobalAlphabet M (quotientTransferDStack M)) :=
  bits

theorem quotientTransferWord_cons_append
    (M : HighBandMinFacMachine) (bit : Bool) (bits : List Bool)
    (X : List (QuotientLiftGlobalAlphabet M (quotientTransferDStack M))) :
    quotientTransferWord M (bit :: bits) ++ X =
      quotientTransferWord M bits ++
        (List.cons (α := QuotientLiftGlobalAlphabet M (quotientTransferDStack M))
          bit X) := by
  have h : ∀ Y : List Bool,
      (bit :: bits).reverse ++ Y = bits.reverse ++ bit :: Y := by
    intro Y
    simp
  exact h X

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
      exact ih (quotientTransferDivisorPushStacks M S bit bits)

/-- The transferred word is reversed on sD, ahead of its previous contents. -/
theorem quotientTransferDivisorRunStacks_divisor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientTransferDivisorRunStacks M S bits
      (quotientTransferDStack M) =
        quotientTransferWord M bits ++ S (quotientTransferDStack M) := by
  induction bits generalizing S with
  | nil =>
      exact quotientTransferDivisorDoneStacks_divisor M S
  | cons bit bits ih =>
      have h1 := ih (quotientTransferDivisorPushStacks M S bit bits)
      have h2 := quotientTransferDivisorPushStacks_divisor M S bit bits
      exact (h1.trans (congrArg (fun L => quotientTransferWord M bits ++ L) h2)).trans
        (quotientTransferWord_cons_append M bit bits _).symm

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
      have hStep := quotientTransferDivisorStmt_present_step M S state bit bits hHead
      have hEdge := quotientTransferDivisor_edge M state S _ hStep
      have hRest := ih (quotientTransferDivisorPushStacks M S bit bits) (some bit)
        (quotientTransferDivisorPushStacks_q M S bit bits)
      exact Relation.ReflTransGen.head hEdge hRest

/-- The factor-save buffer stores the reverse of the canonical LSB-first
encoding. Transferring it therefore restores the canonical factor bits on sD. -/
theorem quotientTransferDivisorRunStacks_factor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (factorBits : List Bool) :
    quotientTransferDivisorRunStacks M S factorBits.reverse
      (quotientTransferDStack M) =
        quotientTransferFactorWord M factorBits ++ S (quotientTransferDStack M) := by
  have h : ∀ Y : List Bool, factorBits.reverse.reverse ++ Y = factorBits ++ Y := by
    intro Y
    simp
  exact (quotientTransferDivisorRunStacks_divisor M S factorBits.reverse).trans
    (h _)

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
        quotientTransferFactorWord M factorBits ++
          (quotientAlignDivisorWord M (w - e) ++ prior) := by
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
