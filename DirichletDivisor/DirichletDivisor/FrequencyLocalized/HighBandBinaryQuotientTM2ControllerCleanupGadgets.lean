module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerRestoreGadgets

@[expose] public section

/-!
# Quotient workspace cleanup transitions

The controller-gadget module defines the generic stack-clearing statement
and the finite controller table. This file proves its local semantics once
for an arbitrary reserved quotient stack. The terminal and restart cleanup
phases can then reuse exactly the same theorem, without duplicating the
nested pop/branch proof.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

abbrev QuotientCleanupStacks (M : HighBandMinFacMachine) :=
  QuotientRestoreCofactorStacks M

/-- The stack family after one pop from quotient stack i. -/
def quotientClearStackPopStacks
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M)
    (i : Fin nStacks) (bits : List Bool) :
    QuotientCleanupStacks M :=
  Function.update S (quotientStack M i)
    (cast (congrArg List (quotientLiftStackAlphabet M i).symm) bits)

/-- The stack-specific pop snapshot contains precisely the unconsumed suffix. -/
@[simp] theorem quotientClearStackPopStacks_at
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M)
    (i : Fin nStacks) (bits : List Bool) :
    quotientClearStackPopStacks M S i bits (quotientStack M i) = bits := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hAlphabet := quotientLiftStackAlphabet M i
  cases hAlphabet
  unfold quotientClearStackPopStacks
  rw [Function.update_self]
  try rfl

/-- A pop snapshot leaves each other quotient stack unchanged. -/
theorem quotientClearStackPopStacks_of_ne
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M)
    (i j : Fin nStacks) (bits : List Bool)
    (h : i ≠ j) :
    quotientClearStackPopStacks M S i bits (quotientStack M j) =
      S (quotientStack M j) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hAlphabet := quotientLiftStackAlphabet M i
  cases hAlphabet
  unfold quotientClearStackPopStacks
  have hstack : quotientStack M i ≠ quotientStack M j := by
    intro hij
    exact h (quotientStack_injective M hij)
  exact Function.update_of_ne (Ne.symm hstack) _ S

/-- One nonempty iteration of quotientClearStackStmt: consume the head,
retain the suffix, and jump back to the same cleanup label. The target stack
is arbitrary, so this theorem covers every restart and terminal cleanup
phase in the finite controller table. -/
theorem quotientClearStackStmt_present_step
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M)
    (i : Fin nStacks)
    (loopLabel : QuotientLiftLabel)
    (nextLabel : QuotientLiftGlobalLabel M)
    (bit : Bool) (bits : List Bool)
    (hStack : S (quotientStack M i) = bit :: bits) :
    Turing.TM2.stepAux
      (quotientClearStackStmt M i loopLabel nextLabel)
      (quotientEmbedState M (some bit)) S =
      { l := some (Sum.inr loopLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientClearStackPopStacks M S i bits } := by
  have hAlphabet := quotientLiftStackAlphabet M i
  cases hAlphabet
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let k : HighBandMinFacQuotientStackIndex M := quotientStack M i
  have hhead : (S k).head? = some bit := by
    rw [hStack]
    rfl
  have htail : (S k).tail = bits := by
    rw [hStack]
    rfl
  change
    Turing.TM2.stepAux
      (quotientClearStackStmt M i loopLabel nextLabel)
      (quotientEmbedState M (some bit)) S =
      { l := some (Sum.inr loopLabel)
        var := quotientEmbedState M (some bit)
        stk := Function.update S k bits }
  unfold quotientClearStackStmt
  show Turing.TM2.stepAux _ (quotientEmbedState M (S k).head?)
    (Function.update S k (S k).tail) = _
  first
    | rw [hhead, htail]
    | erw [hhead, htail]
  rfl

/-- Exhaustion of a cleanup stack: the empty pop advances to nextLabel
without changing the other stacks. -/
theorem quotientClearStackStmt_empty_step
    (M : HighBandMinFacMachine)
    (S : QuotientCleanupStacks M)
    (i : Fin nStacks)
    (loopLabel : QuotientLiftLabel)
    (nextLabel : QuotientLiftGlobalLabel M)
    (hStack : S (quotientStack M i) = []) :
    Turing.TM2.stepAux
      (quotientClearStackStmt M i loopLabel nextLabel)
      (quotientEmbedState M none) S =
      { l := some nextLabel
        var := quotientEmbedState M none
        stk := quotientClearStackPopStacks M S i [] } := by
  have hAlphabet := quotientLiftStackAlphabet M i
  cases hAlphabet
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let k : HighBandMinFacQuotientStackIndex M := quotientStack M i
  have hhead : (S k).head? = none := by
    rw [hStack]
    rfl
  have htail : (S k).tail = [] := by
    rw [hStack]
    rfl
  change
    Turing.TM2.stepAux
      (quotientClearStackStmt M i loopLabel nextLabel)
      (quotientEmbedState M none) S =
      { l := some nextLabel
        var := quotientEmbedState M none
        stk := Function.update S k [] }
  unfold quotientClearStackStmt
  show Turing.TM2.stepAux _ (quotientEmbedState M (S k).head?)
    (Function.update S k (S k).tail) = _
  first
    | rw [hhead, htail]
    | erw [hhead, htail]
  rfl

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
