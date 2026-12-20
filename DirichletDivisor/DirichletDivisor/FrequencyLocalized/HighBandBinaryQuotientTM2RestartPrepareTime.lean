module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2RestartLoadTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2InitialCallTime

@[expose] public section

/-!
# Exact timing from a nonterminal restart through dividend preparation

The live restart loader restores the next minFac input from the buffered
quotient word. The following dividend-preparation loop consumes the
persistent cofactor and rebuilds the quotient dividend and width markers.
This module composes their exact transition counts in the combined finite
TM2 table, starting from the actual quotient-local state at the restart port.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2RestartPrepareTime

open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2RestartIteration
open HighBandBinaryQuotientTM2RestartLoadTime
open HighBandBinaryQuotientTM2InitialCallTime

/-- From a clean nonterminal restart port, load the next minFac input and
prepare the next quotient dividend. The loader costs
|quotientNextWord(loadBits)|+1, and dividend preparation costs
|cofactorBits|+1. The endpoint is the actual minFac-main configuration
with the quotient dividend and width-marker stacks prepared. -/
theorem quotientRestartPrepareDividend_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (loadBits cofactorBits : List Bool)
    (hQ : ∀ i : Fin nStacks, S (quotientStack M i) = [])
    (hNext : S (nextInputBuffer M) = quotientNextWord M loadBits)
    (hCofactor :
      S (persistentCofactor M) = quotientCofactorWord M cofactorBits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr (.inl (true, true)))
        var := state
        stk := S }
      (some
        { l := some (Sum.inl M.machine.tm.main)
          var := Sum.inl M.machine.tm.initialState
          stk := quotientPrepareDividendRunStacks M
            (persistentControllerLiftStacks M
              (persistentLoadInputRunStacks M
                (persistentStacksOfQuotient M S)
                (quotientNextWord M loadBits)))
            cofactorBits }),
      hRun.steps =
        (quotientNextWord M loadBits).length + cofactorBits.length + 2 := by
  let S₀ : PersistentStacks M := persistentStacksOfQuotient M S
  let loadWord :
      List (PersistentControllerAlphabet M (persistentNextInputStack M)) :=
    quotientNextWord M loadBits
  let S₁ : PersistentStacks M :=
    persistentLoadInputRunStacks M S₀ loadWord
  let SLoaded : QuotientControllerGadgetStacks M :=
    persistentControllerLiftStacks M S₁

  have hCofactor₀ :
      S₀ (persistentCofactorStack M) =
        quotientCofactorWord M cofactorBits := by
    first
    | exact hCofactor
    | simpa [S₀, persistentStacksOfQuotient,
        persistentCofactorStack, persistentControllerStack,
        persistentCofactor, persistentControllerStackAlphabet] using hCofactor

  have hCofactorLoaded :
      S₁ (persistentCofactorStack M) =
        quotientCofactorWord M cofactorBits := by
    exact
      (persistentLoadInputRunStacks_preserves M S₀ loadWord
        (persistentCofactorStack M)
        (by intro h; cases h)
        (by intro h; cases h)).trans hCofactor₀

  have hCofactorPrepared :
      SLoaded (persistentCofactor M) =
        quotientCofactorWord M cofactorBits := by
    change cast (congrArg List
      (persistentControllerStackAlphabet M (.inr (true, false))))
      (S₁ (.inr (true, false))) =
        quotientCofactorWord M cofactorBits
    rw [hCofactorLoaded]
    first
    | rfl
    | simp [persistentControllerStackAlphabet]

  obtain ⟨hLoad, hLoadSteps⟩ :=
    quotientRestartLoadInput_evalsTo
      M S state loadBits hQ hNext

  obtain ⟨hPrep, hPrepSteps⟩ :=
    quotientPrepareDividend_evalsTo_from_global_state
      M SLoaded (Sum.inl M.machine.tm.initialState)
      cofactorBits hCofactorPrepared

  have hAll := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr (.inl (true, true)))
      var := state
      stk := S }
    { l := some (Sum.inr quotientPrepareDividendLabel)
      var := Sum.inl M.machine.tm.initialState
      stk := SLoaded }
    (some
      { l := some (Sum.inl M.machine.tm.main)
        var := Sum.inl M.machine.tm.initialState
        stk := quotientPrepareDividendRunStacks M SLoaded cofactorBits })
    hLoad hPrep

  refine ⟨hAll, ?_⟩
  change hPrep.steps + hLoad.steps =
    (quotientNextWord M loadBits).length + cofactorBits.length + 2
  rw [hPrepSteps, hLoadSteps]
  simp [loadWord, S₁, S₀, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm]

end HighBandBinaryQuotientTM2RestartPrepareTime
end ThreeTen
end DirichletDivisor
