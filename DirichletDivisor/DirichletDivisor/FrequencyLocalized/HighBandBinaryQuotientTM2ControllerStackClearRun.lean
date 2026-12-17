module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTerminalCleanupRun

@[expose] public section

/-!
# Multi-step quotient-stack clearing

The cleanup gadget already proves one pop transition. This file iterates that
fact over an arbitrary Boolean quotient stack and packages the result as
TM2 reachability for a statement table which dispatches the loop label to the
same clearing statement. This is the reusable loop theorem needed to compose
the six terminal cleanup phases and the five restart cleanup phases.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- Repeated execution of a quotient-stack cleanup loop consumes the whole
stack, takes one transition per bit plus the final empty-stack transition,
and advances to nextLabel. All other stacks are unchanged. -/
theorem quotientClearStackStmt_reaches
    (M : HighBandMinFacMachine)
    (P : QuotientLiftGlobalLabel M →
      Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M))
    (i : Fin nStacks)
    (loopLabel : QuotientLiftLabel)
    (nextLabel : QuotientLiftGlobalLabel M)
    (S : QuotientCleanupStacks M)
    (state : Option Bool)
    (bits : List Bool)
    (hStack : S (quotientStack M i) = bits)
    (hLoop : P (Sum.inr loopLabel) =
      quotientClearStackStmt M i loopLabel nextLabel) :
    Turing.TM2.Reaches P
      { l := some (Sum.inr loopLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := some nextLabel
        var := quotientEmbedState M none
        stk := Function.update S (quotientStack M i) [] } := by
  have hAlphabet := quotientLiftStackAlphabet M i
  cases hAlphabet
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S state with
  | nil =>
      have hStack' : S (quotientStack M i) = [] := hStack
      have hStep := quotientClearStackStmt_empty_step
        M S i loopLabel nextLabel hStack'
      have hSnapshot :
          quotientClearStackPopStacks M S i [] =
            Function.update S (quotientStack M i) [] := by
        change Function.update S (quotientStack M i) [] =
          Function.update S (quotientStack M i) []
        rfl
      have hStepState :
          Turing.TM2.stepAux
            (quotientClearStackStmt M i loopLabel nextLabel)
            (quotientEmbedState M state) S =
          { l := some nextLabel
            var := quotientEmbedState M none
            stk := quotientClearStackPopStacks M S i [] } := by
        cases state <;> simpa [quotientClearStackStmt] using hStep
      have hedge :
          ({ l := some nextLabel
             var := quotientEmbedState M none
             stk := Function.update S (quotientStack M i) [] } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step P
            { l := some (Sum.inr loopLabel)
              var := quotientEmbedState M state
              stk := S } := by
        change
          ({ l := some nextLabel
             var := quotientEmbedState M none
             stk := Function.update S (quotientStack M i) [] } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (P (Sum.inr loopLabel)) (quotientEmbedState M state) S)
        rw [hLoop, hStepState, hSnapshot]
        rfl
      exact Relation.ReflTransGen.single hedge
  | cons bit bits ih =>
      let S' : QuotientCleanupStacks M :=
        quotientClearStackPopStacks M S i bits
      have hStack' : S' (quotientStack M i) = bits := by
        simpa [S'] using quotientClearStackPopStacks_at M S i bits
      have hStep := quotientClearStackStmt_present_step
        M S i loopLabel nextLabel bit bits hStack
      have hSnapshot :
          S' = Function.update S (quotientStack M i) bits := by
        funext j
        by_cases hj : j = quotientStack M i
        · subst j
          change S' (quotientStack M i) =
            Function.update S (quotientStack M i) bits (quotientStack M i)
          rw [hStack']
          simp
        · change
            Function.update S (quotientStack M i)
              (cast (congrArg List (quotientLiftStackAlphabet M i).symm) bits) j =
            Function.update S (quotientStack M i) bits j
          calc
            Function.update S (quotientStack M i)
                (cast (congrArg List (quotientLiftStackAlphabet M i).symm) bits) j =
                S j :=
              Function.update_of_ne hj _ S
            _ = Function.update S (quotientStack M i) bits j :=
              (Function.update_of_ne hj _ S).symm
      have hStepState :
          Turing.TM2.stepAux
            (quotientClearStackStmt M i loopLabel nextLabel)
            (quotientEmbedState M state) S =
          { l := some (Sum.inr loopLabel)
            var := quotientEmbedState M (some bit)
            stk := quotientClearStackPopStacks M S i bits } := by
        cases state <;> simpa [quotientClearStackStmt] using hStep
      have hedge :
          ({ l := some (Sum.inr loopLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step P
            { l := some (Sum.inr loopLabel)
              var := quotientEmbedState M state
              stk := S } := by
        change
          ({ l := some (Sum.inr loopLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (P (Sum.inr loopLabel)) (quotientEmbedState M state) S)
        rw [hLoop, hStepState]
        rw [hSnapshot]
        rfl
      have hFinal :
          Function.update S' (quotientStack M i) [] =
            Function.update S (quotientStack M i) [] := by
        rw [hSnapshot]
        funext k
        by_cases hk : k = quotientStack M i
        · subst k
          simp
        · calc
            Function.update (Function.update S (quotientStack M i) bits)
                (quotientStack M i) [] k =
                Function.update S (quotientStack M i) bits k :=
              Function.update_of_ne hk _ _
            _ = S k :=
              Function.update_of_ne hk _ _
            _ = Function.update S (quotientStack M i) [] k :=
              (Function.update_of_ne hk _ _).symm
      have hrest := ih S' (some bit) hStack'
      rw [hFinal] at hrest
      exact Relation.ReflTransGen.head hedge hrest

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
