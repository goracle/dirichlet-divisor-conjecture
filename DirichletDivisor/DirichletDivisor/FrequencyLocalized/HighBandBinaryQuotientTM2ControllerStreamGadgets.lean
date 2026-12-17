module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerGadgets

@[expose] public section

/-!
# Streaming-loop transition facts for the binary quotient controller

The controller-gadget module owns the statement itself. This file isolates
the one-bit streaming transition and its stack-local consequences, keeping
the nested pop/push execution proof out of the already-large gadget module.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

abbrev QuotientControllerStreamStacks (M : HighBandMinFacMachine) :=
  ∀ k : HighBandMinFacQuotientStackIndex M,
    List (QuotientLiftGlobalAlphabet M k)

/-- Stable finite indices for the two quotient stacks used by the
streaming loop. Reusing these definitions avoids generating distinct proof
terms for the same dependent stack index in update snapshots and theorem
statements. -/
abbrev quotientStreamOutIndex : Fin nStacks :=
  ⟨sOUT, by decide⟩

abbrev quotientStreamScratchIndex : Fin nStacks :=
  ⟨sQ, by decide⟩

/-- These are written as the sum constructors rather than through
quotientStack, so the Boolean alphabet reduces directly in dependent goals. -/
abbrev quotientStreamOutStack (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientStackIndex M :=
  Sum.inr (Sum.inr quotientStreamOutIndex)

abbrev quotientStreamScratchStack (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientStackIndex M :=
  Sum.inr (Sum.inr quotientStreamScratchIndex)

private theorem quotientStreamOut_ne_nextInput
    (M : HighBandMinFacMachine) :
    quotientStreamOutStack M ≠ nextInputBuffer M := by
  simp [quotientStreamOutStack, quotientStreamOutIndex, nextInputBuffer]

private theorem quotientStreamOut_ne_scratch
    (M : HighBandMinFacMachine) :
    quotientStreamOutStack M ≠
      quotientStreamScratchStack M := by
  intro h
  have h1 := Sum.inr.inj h
  have h2 := Sum.inr.inj h1
  exact absurd h2 (by decide)

private theorem quotientStreamNext_ne_scratch
    (M : HighBandMinFacMachine) :
    nextInputBuffer M ≠ quotientStreamScratchStack M := by
  simp [nextInputBuffer, quotientStreamScratchStack, quotientStreamScratchIndex]

/-- Updating a dependent stack family at its queried index returns
the supplied stack. -/
private theorem quotientStream_update_same
    {ι : Type} [DecidableEq ι] {A : ι → Type}
    (S : ∀ i, List (A i)) (i : ι) (xs : List (A i)) :
    Function.update S i xs i = xs := by
  classical
  simp [Function.update]

/-- Updating a dependent stack family away from the queried index leaves
that stack unchanged. -/
private theorem quotientStream_update_ne
    {ι : Type} [DecidableEq ι] {A : ι → Type}
    (S : ∀ i, List (A i)) (i j : ι) (xs : List (A i))
    (h : i ≠ j) :
    Function.update S i xs j = S j := by
  exact Function.update_of_ne (Ne.symm h) xs S

/-- Stack family after one nonempty output bit has been streamed. The popped
bit is pushed onto both transfer stacks; all prior contents of those stacks
are retained underneath it. -/
noncomputable def quotientPrepareNextInputLoopPushStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool) :
    QuotientControllerStreamStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStreamOutStack M
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let scratch : HighBandMinFacQuotientStackIndex M :=
    quotientStreamScratchStack M
  let S₁ := Function.update S out bits
  let S₂ := Function.update S₁ next
    (some (M.machine.inputAlphabet.invFun bit) :: S₁ next)
  exact Function.update S₂ scratch (bit :: S₂ scratch)

/-- The streaming transition leaves the unconsumed output suffix on sOUT. -/
@[simp] theorem quotientPrepareNextInputLoopPushStacks_out
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientPrepareNextInputLoopPushStacks M S bit bits
      (quotientStreamOutStack M) = bits := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp only [quotientPrepareNextInputLoopPushStacks]
  exact (Function.update_of_ne (quotientStreamOut_ne_scratch M) _ _).trans
    ((Function.update_of_ne (quotientStreamOut_ne_nextInput M) _ _).trans
      (quotientStream_update_same S (quotientStreamOutStack M) bits))

/-- The new input symbol is placed on top of the existing next-input buffer. -/
@[simp] theorem quotientPrepareNextInputLoopPushStacks_next
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientPrepareNextInputLoopPushStacks M S bit bits
      (nextInputBuffer M) =
        some (M.machine.inputAlphabet.invFun bit) ::
          S (nextInputBuffer M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp only [quotientPrepareNextInputLoopPushStacks]
  exact (Function.update_of_ne (quotientStreamNext_ne_scratch M) _ _).trans
    ((quotientStream_update_same _ _ _).trans
      (congrArg (List.cons _)
        (Function.update_of_ne (quotientStreamOut_ne_nextInput M).symm _ _)))

/-- The new Boolean is placed on top of the quotient scratch stack. -/
@[simp] theorem quotientPrepareNextInputLoopPushStacks_scratch
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientPrepareNextInputLoopPushStacks M S bit bits
      (quotientStreamScratchStack M) =
        bit :: S (quotientStreamScratchStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp only [quotientPrepareNextInputLoopPushStacks]
  exact (quotientStream_update_same _ _ _).trans
    (congrArg (List.cons bit)
      ((Function.update_of_ne (quotientStreamNext_ne_scratch M).symm _ _).trans
        (Function.update_of_ne (quotientStreamOut_ne_scratch M).symm _ _)))

/-- One nonempty streaming-loop step consumes the output head, prepends its
input-alphabet representative to nextInputBuffer, copies the Boolean to sQ,
and returns to the streaming-loop label. Destination stacks may already
contain earlier streamed bits. -/
theorem quotientPrepareNextInputLoopStmt_present_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool)
    (hOut :
      S (quotientStreamOutStack M) = bit :: bits) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputLoopStmt M)
      (quotientEmbedState M (some bit)) S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientPrepareNextInputLoopPushStacks M S bit bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  -- Replace `S` by the snapshot with the output stack made explicit, so that the
  -- stack pop reduces by computation instead of by (type-incorrect) rewriting.
  have hS : Function.update S (quotientStreamOutStack M) (bit :: bits) = S :=
    Function.update_eq_self_iff.2 hOut.symm
  have key : Turing.TM2.stepAux
      (quotientPrepareNextInputLoopStmt M)
      (quotientEmbedState M (some bit))
      (Function.update S (quotientStreamOutStack M) (bit :: bits)) =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientPrepareNextInputLoopPushStacks M
          (Function.update S (quotientStreamOutStack M) (bit :: bits)) bit bits } := by
    first
      | rfl
      | (simp [quotientPrepareNextInputLoopStmt, quotientPrepareNextInputLoopPushStacks,
          quotientEmbedState, Turing.TM2.stepAux])
  rw [hS] at key
  exact key

/-- An exhausted output stack exits the streaming loop and starts cofactor
reconstruction. The pop of an empty stack is the identity update at sOUT. -/
theorem quotientPrepareNextInputLoopStmt_empty_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (hOut :
      S (quotientStreamOutStack M) = []) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputLoopStmt M)
      (quotientEmbedState M none) S =
      { l := some (Sum.inr quotientRestoreCofactorLabel)
        var := quotientEmbedState M none
        stk := Function.update S
          (quotientStreamOutStack M) [] } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hS : Function.update S (quotientStreamOutStack M) [] = S :=
    Function.update_eq_self_iff.2 hOut.symm
  have key : Turing.TM2.stepAux
      (quotientPrepareNextInputLoopStmt M)
      (quotientEmbedState M none)
      (Function.update S (quotientStreamOutStack M) []) =
      { l := some (Sum.inr quotientRestoreCofactorLabel)
        var := quotientEmbedState M none
        stk := Function.update (Function.update S (quotientStreamOutStack M) [])
          (quotientStreamOutStack M) [] } := by
    first
      | rfl
      | (simp [quotientPrepareNextInputLoopStmt, quotientEmbedState, Turing.TM2.stepAux])
  rw [hS] at key
  exact key

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
