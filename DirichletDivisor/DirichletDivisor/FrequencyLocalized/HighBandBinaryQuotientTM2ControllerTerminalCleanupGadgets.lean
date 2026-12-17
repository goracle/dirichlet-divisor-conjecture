module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerCleanupGadgets

@[expose] public section

/-!
# Terminal next-input cleanup transitions

The quotient-one branch has already cleared the six quotient work stacks.
This file proves the last loop: drain the persistent next-input buffer,
then restore the wrapper's designated initial local state and halt.
The buffer's alphabet is intentionally left dependent; each stored source
symbol is discarded, and only the presence of a symbol controls the loop.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

abbrev QuotientTerminalCleanupStacks (M : HighBandMinFacMachine) :=
  QuotientCleanupStacks M

/-- Stack family after one terminal-cleanup pop from the persistent
next-input buffer. The popped symbol is discarded; the remaining suffix
stays on the buffer. -/
noncomputable def quotientTerminalClearNextInputBufferPopStacks
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) :
    QuotientTerminalCleanupStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  exact Function.update S (nextInputBuffer M)
    (S (nextInputBuffer M)).tail

/-- A dependent update returns the supplied suffix at the buffer index. -/
private theorem quotientTerminal_update_same
    {ι : Type} [DecidableEq ι] {A : ι → Type}
    (S : ∀ i, List (A i)) (i : ι) (xs : List (A i)) :
    Function.update S i xs i = xs := by
  classical
  simp [Function.update]

/-- A dependent update does not alter any stack away from the buffer. -/
private theorem quotientTerminal_update_ne
    {ι : Type} [DecidableEq ι] {A : ι → Type}
    (S : ∀ i, List (A i)) (i j : ι) (xs : List (A i))
    (h : i ≠ j) :
    Function.update S i xs j = S j := by
  exact Function.update_of_ne (Ne.symm h) xs S

/-- The terminal pop snapshot contains exactly the unconsumed buffer suffix. -/
@[simp] theorem quotientTerminalClearNextInputBufferPopStacks_at
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) :
    quotientTerminalClearNextInputBufferPopStacks M S
      (nextInputBuffer M) = (S (nextInputBuffer M)).tail := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp only [quotientTerminalClearNextInputBufferPopStacks]
  exact quotientTerminal_update_same S (nextInputBuffer M)
    (S (nextInputBuffer M)).tail

/-- The terminal pop snapshot leaves every other stack unchanged. -/
theorem quotientTerminalClearNextInputBufferPopStacks_of_ne
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (k : HighBandMinFacQuotientStackIndex M)
    (h : nextInputBuffer M ≠ k) :
    quotientTerminalClearNextInputBufferPopStacks M S k = S k := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp only [quotientTerminalClearNextInputBufferPopStacks]
  exact quotientTerminal_update_ne S (nextInputBuffer M) k
    (S (nextInputBuffer M)).tail h

/-- A nonempty terminal-buffer iteration discards one input-alphabet symbol,
records only that the buffer was nonempty, and returns to the terminal
cleanup label. The current quotient-local state is irrelevant. -/
theorem quotientClearNextInputBufferStmt_present_step
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (state : Option Bool)
    (head : QuotientLiftGlobalAlphabet M (nextInputBuffer M))
    (bits : List (QuotientLiftGlobalAlphabet M (nextInputBuffer M)))
    (hBuffer : S (nextInputBuffer M) = head :: bits) :
    Turing.TM2.stepAux
      (quotientClearNextInputBufferStmt M)
      (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientTerminalClearNextInputLabel)
        var := quotientEmbedState M (some true)
        stk := quotientTerminalClearNextInputBufferPopStacks M S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hS :
      Function.update S (nextInputBuffer M) (head :: bits) = S :=
    Function.update_eq_self_iff.2 hBuffer.symm
  have key :
      Turing.TM2.stepAux
        (quotientClearNextInputBufferStmt M)
        (quotientEmbedState M state)
        (Function.update S (nextInputBuffer M) (head :: bits)) =
      { l := some (Sum.inr quotientTerminalClearNextInputLabel)
        var := quotientEmbedState M (some true)
        stk := quotientTerminalClearNextInputBufferPopStacks M
          (Function.update S (nextInputBuffer M) (head :: bits)) } := by
    first
      | rfl
      | simp [quotientClearNextInputBufferStmt,
          quotientTerminalClearNextInputBufferPopStacks,
          quotientEmbedState, Turing.TM2.stepAux]
  rw [hS] at key
  exact key

/-- An empty terminal buffer restores the wrapper's initial local state and
halts. The factor accumulator is untouched because only nextInputBuffer is
popped. -/
theorem quotientClearNextInputBufferStmt_empty_step
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (state : Option Bool)
    (hBuffer : S (nextInputBuffer M) = []) :
    Turing.TM2.stepAux
      (quotientClearNextInputBufferStmt M)
      (quotientEmbedState M state) S =
      { l := none
        var := Sum.inr (.inl (.inr none))
        stk := quotientTerminalClearNextInputBufferPopStacks M S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hS :
      Function.update S (nextInputBuffer M) [] = S :=
    Function.update_eq_self_iff.2 hBuffer.symm
  have key :
      Turing.TM2.stepAux
        (quotientClearNextInputBufferStmt M)
        (quotientEmbedState M state)
        (Function.update S (nextInputBuffer M) []) =
      { l := none
        var := Sum.inr (.inl (.inr none))
        stk := quotientTerminalClearNextInputBufferPopStacks M
          (Function.update S (nextInputBuffer M) []) } := by
    first
      | rfl
      | simp [quotientClearNextInputBufferStmt,
          quotientTerminalClearNextInputBufferPopStacks,
          quotientEmbedState, Turing.TM2.stepAux]
  rw [hS] at key
  exact key

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
