module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerLift
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTerminalCleanupGadgets

@[expose] public section

/-!
# Multi-step terminal-buffer execution

Compose the one-pop terminal cleanup transition into a genuine TM2
reachability theorem. The theorem is stated for an arbitrary dependent stack
family and arbitrary quotient-local input state: after one step per buffered
symbol, the wrapper restores its initial local state and halts, while every
stack except nextInputBuffer is preserved.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- The combined wrapper dispatches the terminal next-input label to the
terminal-buffer pop/branch statement. -/
@[simp] theorem highBandMinFacQuotientProgram_terminalClearNextInput
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientTerminalClearNextInputLabel) =
        quotientClearNextInputBufferStmt M := rfl

/-- Repeated execution of the terminal next-input cleanup drains the buffer
and halts. The run uses exactly one TM2 transition per symbol plus the final
empty-buffer transition, and preserves all other stacks. -/
theorem highBandMinFacQuotientTerminalBuffer_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (state : Option Bool)
    (bits : List (QuotientLiftGlobalAlphabet M (nextInputBuffer M)))
    (hBuffer : S (nextInputBuffer M) = bits) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientTerminalClearNextInputLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := none
        var := Sum.inr (.inl (.inr none))
        stk := Function.update S (nextInputBuffer M) [] } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S state with
  | nil =>
      have hBuffer' : S (nextInputBuffer M) = [] := hBuffer
      have hStep := quotientClearNextInputBufferStmt_empty_step
        M S state hBuffer'
      have hPop :
          quotientTerminalClearNextInputBufferPopStacks M S =
            Function.update S (nextInputBuffer M) [] := by
        funext k
        by_cases hk : k = nextInputBuffer M
        · subst k
          simp [hBuffer']
        · have hother :
            quotientTerminalClearNextInputBufferPopStacks M S k = S k :=
              quotientTerminalClearNextInputBufferPopStacks_of_ne
                M S k (Ne.symm hk)
          exact hother.trans (Function.update_of_ne hk _ _).symm
      apply Relation.ReflTransGen.single
      change
        ({ l := none
           var := Sum.inr (.inl (.inr none))
           stk := Function.update S (nextInputBuffer M) [] } :
          Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientTerminalClearNextInputLabel))
            (quotientEmbedState M state) S)
      rw [highBandMinFacQuotientProgram_terminalClearNextInput, hStep]
      simp [hPop]
  | cons head bits ih =>
      let S' : QuotientTerminalCleanupStacks M :=
        quotientTerminalClearNextInputBufferPopStacks M S
      have hBuffer' : S' (nextInputBuffer M) = bits := by
        simpa [S', hBuffer] using
          quotientTerminalClearNextInputBufferPopStacks_at M S
      have hStep := quotientClearNextInputBufferStmt_present_step
        M S state head bits hBuffer
      have hFinal :
          Function.update S' (nextInputBuffer M) [] =
            Function.update S (nextInputBuffer M) [] := by
        funext k
        by_cases hk : k = nextInputBuffer M
        · subst k
          simp
        · have hother : S' k = S k := by
            exact quotientTerminalClearNextInputBufferPopStacks_of_ne
              M S k (Ne.symm hk)
          exact (Function.update_of_ne hk _ _).trans
            (hother.trans (Function.update_of_ne hk _ _).symm)
      have hedge :
          ({ l := some (Sum.inr quotientTerminalClearNextInputLabel)
             var := quotientEmbedState M (some true)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
            Turing.TM2.step (highBandMinFacQuotientProgram M)
              { l := some (Sum.inr quotientTerminalClearNextInputLabel)
                var := quotientEmbedState M state
                stk := S } := by
        change
          ({ l := some (Sum.inr quotientTerminalClearNextInputLabel)
             var := quotientEmbedState M (some true)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
            some (Turing.TM2.stepAux
              (highBandMinFacQuotientProgram M
                (Sum.inr quotientTerminalClearNextInputLabel))
              (quotientEmbedState M state) S)
        rw [highBandMinFacQuotientProgram_terminalClearNextInput, hStep]
        rfl
      have hrest := ih S' (some true) hBuffer'
      rw [hFinal] at hrest
      exact Relation.ReflTransGen.head hedge hrest

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
