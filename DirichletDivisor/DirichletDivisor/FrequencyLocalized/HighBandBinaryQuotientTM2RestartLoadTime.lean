module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2InitialInputTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2RestartIteration

@[expose] public section

/-!
# Exact timing for the live nonterminal restart loader

The persistent-controller loader already has an exact length-plus-one timer.
This module first extends that timer to the quotient-local internal state
that is present at the actual restart port, then transports it back to the
complete combined stack family when all sixteen quotient work stacks are
empty. The result is an exact combined-table timing theorem, not merely a
reachability statement.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2RestartLoadTime

open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2InitialInputTime
open HighBandBinaryQuotientTM2RestartIteration

/-- A concrete transition is a one-step EvalsTo witness. -/
private def evalsTo_of_step
    {σ : Type*} (step : σ → Option σ) (a b : σ)
    (h : step a = some b) :
    StateTransition.EvalsTo step a (some b) := by
  refine ⟨1, ?_⟩
  first
    | exact h
    | simpa [Function.iterate_one, flip, Option.bind] using h

/-- Re-index an `EvalsTo` witness along an equality of start configurations,
keeping the step count. -/
private theorem evalsTo_cast_start
    {C : Type*} {step : C → Option C} {a a' : C} {b : Option C}
    (h : StateTransition.EvalsTo step a b) (ha : a = a') :
    ∃ h' : StateTransition.EvalsTo step a' b, h'.steps = h.steps := by
  subst ha
  exact ⟨h, rfl⟩

/-- Generic exact timing for a finite list loop whose control state may
change after each consumed symbol. -/
private theorem listLoop_globalState_evalsTo
    {A I S C : Type*}
    (step : C → Option C)
    (active : S → I → List A → C)
    (finish : S → C)
    (pushState : S → A → List A → S)
    (nextState : S → I → A → List A → I)
    (runState : S → List A → S)
    (Inv : S → List A → Prop)
    (hDone : ∀ s state, Inv s [] →
      step (active s state []) = some (finish (runState s [])))
    (hCons : ∀ s state x xs, Inv s (x :: xs) →
      step (active s state (x :: xs)) =
          some (active (pushState s x xs)
            (nextState s state x xs) xs)
        ∧ Inv (pushState s x xs) xs)
    (hRun : ∀ s x xs,
      runState s (x :: xs) = runState (pushState s x xs) xs) :
    ∀ s state bits, Inv s bits →
      ∃ hRun : StateTransition.EvalsTo step
        (active s state bits) (some (finish (runState s bits))),
        hRun.steps = bits.length + 1 := by
  intro s state bits
  induction bits generalizing s state with
  | nil =>
      intro hInv
      refine ⟨evalsTo_of_step step _ _ (hDone s state hInv), ?_⟩
      rfl
  | cons x xs ih =>
      intro hInv
      obtain ⟨hHeadEq, hInv'⟩ := hCons s state x xs hInv
      let hHead := evalsTo_of_step step _ _ hHeadEq
      have hHeadSteps : hHead.steps = 1 := rfl
      obtain ⟨hTail, hTailSteps⟩ :=
        ih (pushState s x xs) (nextState s state x xs) hInv'
      rw [hRun s x xs]
      refine ⟨StateTransition.EvalsTo.trans step
        (active s state (x :: xs))
        (active (pushState s x xs) (nextState s state x xs) xs)
        (some (finish (runState (pushState s x xs) xs)))
        hHead hTail, ?_⟩
      change hTail.steps + hHead.steps = (x :: xs).length + 1
      rw [hHeadSteps, hTailSteps]
      simp

/-- Run the persistent next-input loop from an arbitrary global internal
state. The controller's first pop normalizes that state; each subsequent
iteration starts from the actual embedded controller state. The exact cost
is one transition per buffered symbol and one final empty-buffer transition.
-/
theorem quotientRestartLoadInput_evalsTo_from_global_state
    (M : HighBandMinFacMachine)
    (S : PersistentStacks M)
    (state : QuotientLiftGlobalState M)
    (bits : List
      (PersistentControllerAlphabet M (persistentNextInputStack M)))
    (hNext : S (persistentNextInputStack M) = bits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr (.inl (true, true)))
        var := state
        stk := persistentControllerLiftStacks M S }
      (some
        { l := some (Sum.inr quotientPrepareDividendLabel)
          var := Sum.inl M.machine.tm.initialState
          stk := persistentControllerLiftStacks M
            (persistentLoadInputRunStacks M S bits) }),
      hRun.steps = bits.length + 1 := by
  let phase : Bool × Bool := (true, true)
  let active : PersistentStacks M →
      QuotientLiftGlobalState M →
      List (PersistentControllerAlphabet M (persistentNextInputStack M)) →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S state _ =>
      { l := some (Sum.inr (.inl phase))
        var := state
        stk := persistentControllerLiftStacks M S }
  let finish : PersistentStacks M →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S =>
      { l := some (Sum.inr quotientPrepareDividendLabel)
        var := Sum.inl M.machine.tm.initialState
        stk := persistentControllerLiftStacks M S }
  let pushState := persistentLoadInputPushStacks M
  let nextState := fun (_ : PersistentStacks M)
      (_ : QuotientLiftGlobalState M)
      (x : PersistentControllerAlphabet M (persistentNextInputStack M))
      (_ : List (PersistentControllerAlphabet M (persistentNextInputStack M))) =>
        persistentControllerEmbedState M (Sum.inr (Sum.inr (some x)))
  let runState := persistentLoadInputRunStacks M
  let Inv : PersistentStacks M →
      List (PersistentControllerAlphabet M (persistentNextInputStack M)) →
        Prop :=
    fun S bits => S (persistentNextInputStack M) = bits

  have hDone : ∀ S state, Inv S [] →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state []) = some (finish (runState S [])) := by
    intro S state hInv
    have hSource :=
      highBandMinFacPersistent_loadInput_done M S
        (persistentControllerProjectState M state) hInv
    have hLift :=
      persistentControllerStep_lift_from_global_state
        M phase (by decide) state S
    rw [hSource] at hLift
    simpa [active, finish, runState, persistentLoadInputRunStacks,
      persistentLoadInputDoneStacks, highBandMinFacPersistentCfg,
      persistentControllerLiftCfgRouted, persistentControllerTargetLabel,
      persistentControllerEmbedState, persistentControllerLiftStacks,
      persistentControllerRouteMainThroughDividend, phase] using hLift

  have hCons : ∀ S state x xs, Inv S (x :: xs) →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state (x :: xs)) =
          some (active (pushState S x xs) (nextState S state x xs) xs)
        ∧ Inv (pushState S x xs) xs := by
    intro S state x xs hInv
    have hSource :=
      highBandMinFacPersistent_loadInput_step M S x xs
        (persistentControllerProjectState M state) hInv
    have hLift :=
      persistentControllerStep_lift_from_global_state
        M phase (by decide) state S
    rw [hSource] at hLift
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state (x :: xs)) =
          some (active (pushState S x xs)
            (nextState S state x xs) xs) := by
      simpa [active, pushState, nextState, persistentLoadInputPushStacks,
        highBandMinFacPersistentCfg, persistentControllerLiftCfgRouted,
        persistentControllerTargetLabel, persistentControllerEmbedState,
        persistentControllerLiftStacks,
        persistentControllerRouteMainThroughDividend, phase] using hLift
    have hInv' : Inv (pushState S x xs) xs := by
      have hNe : persistentNextInputStack M ≠ persistentInputStack M :=
        persistentNextInput_ne_input M
      simp [Inv, pushState, persistentLoadInputPushStacks,
        persistentNextInputStack, persistentInputStack, hNe.symm]
    exact ⟨hStep, hInv'⟩

  have hRun : ∀ S x xs,
      runState S (x :: xs) = runState (pushState S x xs) xs := by
    intro S x xs
    rfl

  obtain ⟨hRun, hSteps⟩ :=
    listLoop_globalState_evalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      active finish pushState nextState runState Inv
      hDone hCons hRun S state bits hNext
  exact ⟨hRun, hSteps⟩

/-- Lift the exact restart-loader timer to the full combined stack family.
The quotient workspace must be empty, exactly as supplied by the nonterminal
restart-reset theorem. The live next-input buffer is interpreted as the
persistent controller's load-order word. -/
theorem quotientRestartLoadInput_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (loadBits : List Bool)
    (hQ : ∀ i : Fin nStacks, S (quotientStack M i) = [])
    (hNext : S (nextInputBuffer M) = quotientNextWord M loadBits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr (.inl (true, true)))
        var := state
        stk := S }
      (some
        { l := some (Sum.inr quotientPrepareDividendLabel)
          var := Sum.inl M.machine.tm.initialState
          stk := persistentControllerLiftStacks M
            (persistentLoadInputRunStacks M
              (persistentStacksOfQuotient M S)
              (quotientNextWord M loadBits)) }),
      hRun.steps = (quotientNextWord M loadBits).length + 1 := by
  let S₀ : PersistentStacks M := persistentStacksOfQuotient M S
  let loadWord : List
      (PersistentControllerAlphabet M (persistentNextInputStack M)) :=
    quotientNextWord M loadBits

  have hLift :
      persistentControllerLiftStacks M S₀ = S :=
    persistentControllerLiftStacks_ofQuotient M S hQ

  have hNext' : S₀ (persistentNextInputStack M) = loadWord := by
    first
      | exact hNext
      | simpa [S₀, loadWord, persistentStacksOfQuotient,
          persistentNextInputStack, persistentControllerStack,
          nextInputBuffer, persistentControllerStackAlphabet] using hNext

  obtain ⟨hRun, hSteps⟩ :=
    quotientRestartLoadInput_evalsTo_from_global_state
      M S₀ state loadWord hNext'

  obtain ⟨hRun', hCast⟩ := evalsTo_cast_start
    (a' := { l := some (Sum.inr (.inl (true, true)))
             var := state
             stk := S }) hRun (by rw [hLift])
  refine ⟨hRun', ?_⟩
  rw [hCast]
  exact hSteps

end HighBandBinaryQuotientTM2RestartLoadTime
end ThreeTen
end DirichletDivisor
