module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerRestoreWidthSteps

@[expose] public section

/-!
# Width-marker restoration: loop invariant and reachability

The recursive trace consumes the stashed width markers, rebuilds sW in its
original order, empties sNT, and reaches the divisor-transfer phase.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- The width marker word restored from the stash. -/
def quotientRestoreWidthWord (M : HighBandMinFacMachine) (n : ℕ) :
    List (QuotientLiftGlobalAlphabet M (quotientAlignWidthStack M)) :=
  List.replicate n true

theorem quotientRestoreWidthWord_succ_append
    (M : HighBandMinFacMachine) (n : ℕ)
    (X : List (QuotientLiftGlobalAlphabet M (quotientAlignWidthStack M))) :
    quotientRestoreWidthWord M (n + 1) ++ X =
      quotientRestoreWidthWord M n ++
        (List.cons (α := QuotientLiftGlobalAlphabet M (quotientAlignWidthStack M)) true X) := by
  induction n with
  | zero => rfl
  | succ n ih =>
      exact congrArg
        (List.cons (α := QuotientLiftGlobalAlphabet M (quotientAlignWidthStack M)) true) ih

/-- Exact stack snapshot after restoring n markers from sNT to sW. -/
noncomputable def quotientRestoreWidthRunStacks
    (M : HighBandMinFacMachine) :
    ℕ → QuotientControllerGadgetStacks M → QuotientControllerGadgetStacks M
  | 0, S => S
  | w + 1, S =>
      quotientRestoreWidthRunStacks M w
        (quotientRestoreWidthPushStacks M S (List.replicate w true))

theorem quotientRestoreWidthRunStacks_zero
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M) :
    quotientRestoreWidthRunStacks M 0 S = S := rfl

theorem quotientRestoreWidthRunStacks_succ
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M) (w : ℕ) :
    quotientRestoreWidthRunStacks M (w + 1) S =
      quotientRestoreWidthRunStacks M w
        (quotientRestoreWidthPushStacks M S (List.replicate w true)) := rfl

/-- Restoration empties the stash when it initially contains exactly n markers. -/
theorem quotientRestoreWidthRunStacks_stash_empty
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w : ℕ)
    (hStash : S (quotientAlignStashStack M) =
      List.replicate w true) :
    quotientRestoreWidthRunStacks M w S
      (quotientAlignStashStack M) = [] := by
  induction w generalizing S with
  | zero =>
      simpa [quotientRestoreWidthRunStacks] using hStash
  | succ w ih =>
      change quotientRestoreWidthRunStacks M w
        (quotientRestoreWidthPushStacks M S (List.replicate w true))
        (quotientAlignStashStack M) = []
      apply ih
      exact quotientRestoreWidthPushStacks_stash M S _

/-- Restoration rebuilds the width-marker word in its original order. -/
theorem quotientRestoreWidthRunStacks_width
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w : ℕ) :
    quotientRestoreWidthRunStacks M w S
      (quotientAlignWidthStack M) =
        quotientRestoreWidthWord M w ++ S (quotientAlignWidthStack M) := by
  induction w generalizing S with
  | zero => rfl
  | succ w ih =>
      change quotientRestoreWidthRunStacks M w
        (quotientRestoreWidthPushStacks M S (List.replicate w true))
        (quotientAlignWidthStack M) =
          quotientRestoreWidthWord M (w + 1) ++
            S (quotientAlignWidthStack M)
      rw [ih, quotientRestoreWidthPushStacks_width]
      exact (quotientRestoreWidthWord_succ_append M w _).symm

private theorem highBandMinFacQuotientProgram_restoreWidth
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M (Sum.inr quotientRestoreWidthLabel) =
      quotientRestoreWidthStmt M := rfl

private theorem quotientRestoreWidth_edge
    (M : HighBandMinFacMachine) (state : Option Bool)
    (S : QuotientControllerGadgetStacks M)
    (c : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M))
    (hStep : Turing.TM2.stepAux (quotientRestoreWidthStmt M)
      (quotientEmbedState M state) S = c) :
    c ∈ Turing.TM2.step (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientRestoreWidthLabel)
        var := quotientEmbedState M state
        stk := S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  change c ∈ some (Turing.TM2.stepAux
    (highBandMinFacQuotientProgram M (Sum.inr quotientRestoreWidthLabel))
    (quotientEmbedState M state) S)
  rw [highBandMinFacQuotientProgram_restoreWidth, hStep]
  rfl

/-- Restore all stashed width markers in the combined finite table. If sNT
starts with n true markers, the result has those n markers on sW, sNT empty,
and control at divisor transfer. -/
theorem quotientRestoreWidth_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (w : ℕ)
    (hStash : S (quotientAlignStashStack M) = List.replicate w true) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientRestoreWidthLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := some (Sum.inr quotientTransferDivisorLabel)
        var := quotientEmbedState M none
        stk := quotientRestoreWidthRunStacks M w S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction w generalizing S state with
  | zero =>
      have hEmpty : S (quotientAlignStashStack M) = [] := by
        simpa using hStash
      have hStep := quotientRestoreWidthStmt_empty_step M S state hEmpty
      have hEdge := quotientRestoreWidth_edge M state S _ hStep
      exact Relation.ReflTransGen.single hEdge
  | succ w ih =>
      have hHead : S (quotientAlignStashStack M) =
          true :: List.replicate w true := by
        simpa using hStash
      let S' := quotientRestoreWidthPushStacks M S (List.replicate w true)
      have hStep := quotientRestoreWidthStmt_present_step M S state
        (List.replicate w true) hHead
      have hEdge : ({ l := some (Sum.inr quotientRestoreWidthLabel)
          var := quotientEmbedState M (some true)
          stk := S' } :
          Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientRestoreWidthLabel)
              var := quotientEmbedState M state
              stk := S } := by
        change ({ l := some (Sum.inr quotientRestoreWidthLabel)
            var := quotientEmbedState M (some true)
            stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientRestoreWidthLabel))
            (quotientEmbedState M state) S)
        rw [highBandMinFacQuotientProgram_restoreWidth, hStep]
        rfl
      have hTail : S' (quotientAlignStashStack M) =
          List.replicate w true := by
        simpa [S'] using quotientRestoreWidthPushStacks_stash M S _
      have hRest := ih S' (some true) hTail
      exact Relation.ReflTransGen.head hEdge hRest

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
