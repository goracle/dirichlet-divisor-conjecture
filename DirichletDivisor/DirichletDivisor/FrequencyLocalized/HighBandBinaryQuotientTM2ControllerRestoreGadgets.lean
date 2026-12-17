module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerStreamGadgets

@[expose] public section

/-!
# Cofactor-restoration loop transition facts

The controller-gadget module owns the restoration statement. This file
isolates one quotient-bit transfer and the exhaustion transition, together
with private dependent-stack update lemmas. The already-green controller
and streaming modules remain unchanged.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

abbrev QuotientRestoreCofactorStacks (M : HighBandMinFacMachine) :=
  QuotientControllerStreamStacks M

/-- The quotient scratch stack consumed by the cofactor-restoration loop. -/
abbrev quotientRestoreScratchStack (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientStackIndex M :=
  quotientStreamScratchStack M

/-- The persistent copy of the cofactor, receiving each restored bit. -/
abbrev quotientRestoreCofactorStack (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientStackIndex M :=
  persistentCofactor M

private theorem quotientRestoreScratch_ne_cofactor
    (M : HighBandMinFacMachine) :
    quotientRestoreScratchStack M ≠ quotientRestoreCofactorStack M := by
  exact quotientStack_ne_persistentCofactor M quotientStreamScratchIndex

/-- Dependent update at the queried stack. -/
private theorem quotientRestore_update_same
    {ι : Type} [DecidableEq ι] {A : ι → Type}
    (S : ∀ i, List (A i)) (i : ι) (xs : List (A i)) :
    Function.update S i xs i = xs := by
  classical
  simp [Function.update]

/-- A dependent update leaves every distinct stack unchanged. -/
private theorem quotientRestore_update_ne
    {ι : Type} [DecidableEq ι] {A : ι → Type}
    (S : ∀ i, List (A i)) (i j : ι) (xs : List (A i))
    (h : i ≠ j) :
    Function.update S i xs j = S j := by
  exact Function.update_of_ne (Ne.symm h) xs S

/-- Stack snapshot after one nonempty cofactor-restoration iteration:
the bit is removed from the quotient scratch stack and its corresponding
input-alphabet symbol is pushed onto the persistent cofactor. -/
noncomputable def quotientRestoreCofactorPushStacks
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (bit : Bool) (bits : List Bool) :
    QuotientRestoreCofactorStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  let scratch : HighBandMinFacQuotientStackIndex M :=
    quotientRestoreScratchStack M
  let cofactor : HighBandMinFacQuotientStackIndex M :=
    quotientRestoreCofactorStack M
  let S₁ := Function.update S scratch bits
  exact Function.update S₁ cofactor
    (some (M.machine.inputAlphabet.invFun bit) :: S₁ cofactor)

/-- After one restoration step, the quotient scratch stack contains only
the unconsumed suffix. -/
@[simp] theorem quotientRestoreCofactorPushStacks_scratch
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientRestoreCofactorPushStacks M S bit bits
      (quotientRestoreScratchStack M) = bits := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let scratch := quotientRestoreScratchStack M
  let cofactor := quotientRestoreCofactorStack M
  let S₁ := Function.update S scratch bits
  have hScratchCofactor := quotientRestoreScratch_ne_cofactor M
  change Function.update S₁ cofactor
    (some (M.machine.inputAlphabet.invFun bit) :: S₁ cofactor) scratch = bits
  rw [quotientRestore_update_ne S₁ cofactor scratch _
    (Ne.symm hScratchCofactor)]
  exact quotientRestore_update_same S scratch bits

/-- After one restoration step, the persistent cofactor has the new bit
on top of its previous contents. -/
@[simp] theorem quotientRestoreCofactorPushStacks_cofactor
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientRestoreCofactorPushStacks M S bit bits
      (quotientRestoreCofactorStack M) =
        some (M.machine.inputAlphabet.invFun bit) ::
          S (quotientRestoreCofactorStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let scratch := quotientRestoreScratchStack M
  let cofactor := quotientRestoreCofactorStack M
  let S₁ := Function.update S scratch bits
  have hScratchCofactor := quotientRestoreScratch_ne_cofactor M
  change Function.update S₁ cofactor
    (some (M.machine.inputAlphabet.invFun bit) :: S₁ cofactor) cofactor =
      some (M.machine.inputAlphabet.invFun bit) :: S cofactor
  rw [quotientRestore_update_same S₁ cofactor
    (some (M.machine.inputAlphabet.invFun bit) :: S₁ cofactor)]
  exact congrArg
    (fun xs => some (M.machine.inputAlphabet.invFun bit) :: xs)
    (quotientRestore_update_ne S scratch cofactor bits hScratchCofactor)

/-- A nonempty cofactor-restoration step consumes one Boolean quotient bit,
pushes its input-alphabet representative onto the persistent cofactor, and
returns to the restoration-loop label. -/
theorem quotientRestoreCofactorStmt_present_step
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (bit : Bool) (bits : List Bool)
    (hScratch :
      S (quotientRestoreScratchStack M) = bit :: bits) :
    Turing.TM2.stepAux
      (quotientRestoreCofactorStmt M)
      (quotientEmbedState M (some bit)) S =
      { l := some (Sum.inr quotientRestoreCofactorLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientRestoreCofactorPushStacks M S bit bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hS :
      Function.update S (quotientRestoreScratchStack M) (bit :: bits) = S :=
    Function.update_eq_self_iff.2 hScratch.symm
  have key : Turing.TM2.stepAux
      (quotientRestoreCofactorStmt M)
      (quotientEmbedState M (some bit))
      (Function.update S (quotientRestoreScratchStack M) (bit :: bits)) =
      { l := some (Sum.inr quotientRestoreCofactorLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientRestoreCofactorPushStacks M
          (Function.update S (quotientRestoreScratchStack M) (bit :: bits))
          bit bits } := by
    first
      | rfl
      | (simp [quotientRestoreCofactorStmt,
          quotientRestoreCofactorPushStacks,
          quotientEmbedState, Turing.TM2.stepAux])
  rw [hS] at key
  exact key

/-- An exhausted quotient scratch stack terminates the restoration loop and
advances to quotient workspace cleanup. -/
theorem quotientRestoreCofactorStmt_empty_step
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (hScratch : S (quotientRestoreScratchStack M) = []) :
    Turing.TM2.stepAux
      (quotientRestoreCofactorStmt M)
      (quotientEmbedState M none) S =
      { l := some (Sum.inr quotientClearDividendLabel)
        var := quotientEmbedState M none
        stk := Function.update S (quotientRestoreScratchStack M) [] } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hS :
      Function.update S (quotientRestoreScratchStack M) [] = S :=
    Function.update_eq_self_iff.2 hScratch.symm
  have key : Turing.TM2.stepAux
      (quotientRestoreCofactorStmt M)
      (quotientEmbedState M none)
      (Function.update S (quotientRestoreScratchStack M) []) =
      { l := some (Sum.inr quotientClearDividendLabel)
        var := quotientEmbedState M none
        stk := Function.update
          (Function.update S (quotientRestoreScratchStack M) [])
          (quotientRestoreScratchStack M) [] } := by
    first
      | rfl
      | (simp [quotientRestoreCofactorStmt,
          quotientEmbedState, Turing.TM2.stepAux])
  rw [hS] at key
  exact key

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
