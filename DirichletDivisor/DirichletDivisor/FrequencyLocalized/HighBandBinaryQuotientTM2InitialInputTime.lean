module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2InitialInput
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTime

@[expose] public section

/-!
# Exact transition counts for persistent input-copy and restart loops

The persistent controller's three stack-transfer loops have explicit
one-transition TM2 step equations.  This module upgrades their existing
reachability proofs to exact EvalsTo witnesses in the combined quotient /
minFac table.  Each loop consumes one symbol per transition and performs one
final empty-stack transition.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2InitialInputTime

open StateTransition
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- A single step is an exact one-transition EvalsTo witness. -/
private def evalsTo_of_step
    {C : Type*} (step : C → Option C) (a b : C)
    (h : step a = some b) :
    StateTransition.EvalsTo step a (some b) := by
  refine ⟨1, ?_⟩
  first
    | exact h
    | simpa [Function.iterate_one, flip, Option.bind] using h

/-- Generic exact timing theorem for a list-consuming loop.  The loop state
may carry any finite-control value, and the next control state may depend on
the consumed symbol. -/
private theorem listLoop_evalsTo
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
      exact ⟨evalsTo_of_step step _ _ (hDone s state hInv), rfl⟩
  | cons x xs ih =>
      intro hInv
      obtain ⟨hHeadEq, hInv'⟩ := hCons s state x xs hInv
      let hHead := evalsTo_of_step step _ _ hHeadEq
      obtain ⟨hTail, hTailSteps⟩ :=
        ih (pushState s x xs) (nextState s state x xs) hInv'
      rw [hRun s x xs]
      refine ⟨StateTransition.EvalsTo.trans step
        (active s state (x :: xs))
        (active (pushState s x xs) (nextState s state x xs) xs)
        (some (finish (runState (pushState s x xs) xs)))
        hHead hTail, ?_⟩
      change hTail.steps + 1 = (x :: xs).length + 1
      rw [hTailSteps]
      simp

/-- The initial public-input copy pass moves the embedded minFac input word
to the persistent scratch stack in exactly |bits|+1 transitions. -/
theorem quotientInitialCopy_evalsTo
    (M : HighBandMinFacMachine)
    (S : PersistentStacks M)
    (state : PersistentControllerState M)
    (bits : List (PersistentControllerAlphabet M (persistentInputStack M)))
    (hInput : S (persistentInputStack M) = bits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      (persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend (false, false))
        (highBandMinFacPersistentCfg M (Sum.inr (false, false)) state S))
      (some (persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend (false, false))
        (highBandMinFacPersistentCfg M (Sum.inr (false, true))
          (Sum.inr (Sum.inr none))
          (persistentCopyInputRunStacks M S bits)))),
      hRun.steps = bits.length + 1 := by
  let phase : Bool × Bool := (false, false)
  let active : PersistentStacks M → PersistentControllerState M →
      List (PersistentControllerAlphabet M (persistentInputStack M)) →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S state _ =>
      persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend phase)
        (highBandMinFacPersistentCfg M (Sum.inr phase) state S)
  let finish : PersistentStacks M →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S =>
      persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend phase)
        (highBandMinFacPersistentCfg M (Sum.inr (false, true))
          (Sum.inr (Sum.inr none)) S)
  let pushState := persistentCopyInputPushStacks M
  let nextState := fun (_ : PersistentStacks M)
      (_ : PersistentControllerState M)
      (x : PersistentControllerAlphabet M (persistentInputStack M))
      (_ : List (PersistentControllerAlphabet M (persistentInputStack M))) =>
        (Sum.inr (Sum.inr (some x)) :
          PersistentControllerState M)
  let runState := persistentCopyInputRunStacks M
  let Inv : PersistentStacks M →
      List (PersistentControllerAlphabet M (persistentInputStack M)) → Prop :=
    fun S bits => S (persistentInputStack M) = bits
  have hDone : ∀ S state, Inv S [] →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state []) = some (finish (runState S [])) := by
    intro S state hInv
    have hSource :=
      highBandMinFacPersistent_copyInput_done M S state hInv
    have hLift := persistentControllerStep_lift M phase (by decide)
      (highBandMinFacPersistentCfg M (Sum.inr phase) state S) rfl
    rw [hSource] at hLift
    simpa [persistentCopyInputRunStacks, persistentCopyInputDoneStacks,
      persistentCopyInputPushStacks, active, finish, runState,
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
      highBandMinFacPersistent_copyInput_step M S x xs state hInv
    have hLift := persistentControllerStep_lift M phase (by decide)
      (highBandMinFacPersistentCfg M (Sum.inr phase) state S) rfl
    rw [hSource] at hLift
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state (x :: xs)) =
          some (active (pushState S x xs)
            (nextState S state x xs) xs) := by
      simpa [persistentCopyInputRunStacks, persistentCopyInputDoneStacks,
      persistentCopyInputPushStacks, active, pushState, nextState,
        persistentControllerLiftCfgRouted, persistentControllerTargetLabel,
        persistentControllerEmbedState, persistentControllerLiftStacks,
        persistentControllerRouteMainThroughDividend, phase] using hLift
    have hInv' : Inv (pushState S x xs) xs := by
      have hNe : persistentInputStack M ≠ persistentCopyScratchStack M := by
        intro h
        cases h
      simp [Inv, pushState, persistentCopyInputPushStacks,
        persistentInputStack, persistentCopyScratchStack, hNe]
    exact ⟨hStep, hInv'⟩
  have hRun : ∀ S x xs,
      runState S (x :: xs) = runState (pushState S x xs) xs := by
    intro S x xs
    rfl
  obtain ⟨hRun, hSteps⟩ :=
    listLoop_evalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      active finish pushState nextState runState Inv
      hDone hCons hRun S state bits hInput
  exact ⟨hRun, hSteps⟩

/-- The initial restore pass reconstructs the original minFac input and a
separate persistent cofactor in exactly |bits|+1 transitions. -/
theorem quotientInitialRestorePass_evalsTo
    (M : HighBandMinFacMachine)
    (S : PersistentStacks M)
    (state : PersistentControllerState M)
    (bits : List (PersistentControllerAlphabet M (persistentCopyScratchStack M)))
    (hScratch : S (persistentCopyScratchStack M) = bits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      (persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend (false, true))
        (highBandMinFacPersistentCfg M (Sum.inr (false, true)) state S))
      (some (persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend (false, true))
        (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
          (Sum.inl M.machine.tm.initialState)
          (persistentRestoreInputRunStacks M S bits)))),
      hRun.steps = bits.length + 1 := by
  let phase : Bool × Bool := (false, true)
  let active : PersistentStacks M → PersistentControllerState M →
      List (PersistentControllerAlphabet M (persistentCopyScratchStack M)) →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S state _ =>
      persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend phase)
        (highBandMinFacPersistentCfg M (Sum.inr phase) state S)
  let finish : PersistentStacks M →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S =>
      persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend phase)
        (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
          (Sum.inl M.machine.tm.initialState) S)
  let pushState := persistentRestoreInputPushStacks M
  let nextState := fun (_ : PersistentStacks M)
      (_ : PersistentControllerState M)
      (x : PersistentControllerAlphabet M (persistentCopyScratchStack M))
      (_ : List (PersistentControllerAlphabet M (persistentCopyScratchStack M))) =>
        (Sum.inr (Sum.inr (some x)) :
          PersistentControllerState M)
  let runState := persistentRestoreInputRunStacks M
  let Inv : PersistentStacks M →
      List (PersistentControllerAlphabet M (persistentCopyScratchStack M)) → Prop :=
    fun S bits => S (persistentCopyScratchStack M) = bits
  have hDone : ∀ S state, Inv S [] →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state []) = some (finish (runState S [])) := by
    intro S state hInv
    have hSource :=
      highBandMinFacPersistent_restoreInput_done M S
        state hInv
    have hLift := persistentControllerStep_lift M phase (by decide)
      (highBandMinFacPersistentCfg M (Sum.inr phase) state S) rfl
    rw [hSource] at hLift
    simpa [persistentRestoreInputRunStacks, persistentRestoreInputDoneStacks,
      persistentRestoreInputPushStacks, active, finish, runState,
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
      highBandMinFacPersistent_restoreInput_step M S x xs state hInv
    have hLift := persistentControllerStep_lift M phase (by decide)
      (highBandMinFacPersistentCfg M (Sum.inr phase) state S) rfl
    rw [hSource] at hLift
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state (x :: xs)) =
          some (active (pushState S x xs)
            (nextState S state x xs) xs) := by
      simpa [persistentRestoreInputRunStacks, persistentRestoreInputDoneStacks,
      persistentRestoreInputPushStacks, active, pushState, nextState,
        persistentControllerLiftCfgRouted, persistentControllerTargetLabel,
        persistentControllerEmbedState, persistentControllerLiftStacks,
        persistentControllerRouteMainThroughDividend, phase] using hLift
    have hInv' : Inv (pushState S x xs) xs := by
      have hInputNe : persistentCopyScratchStack M ≠ persistentInputStack M := by
        intro h
        cases h
      have hCofactorNe :
          persistentCopyScratchStack M ≠ persistentCofactorStack M := by
        intro h
        cases h
      simp [Inv, pushState, persistentRestoreInputPushStacks,
        persistentCopyScratchStack, persistentInputStack,
        persistentCofactorStack, hInputNe, hCofactorNe]
    exact ⟨hStep, hInv'⟩
  have hRun : ∀ S x xs,
      runState S (x :: xs) = runState (pushState S x xs) xs := by
    intro S x xs
    rfl
  obtain ⟨hRun, hSteps⟩ :=
    listLoop_evalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      active finish pushState nextState runState Inv
      hDone hCons hRun S state bits hScratch
  exact ⟨hRun, hSteps⟩

/-- The restart loader transfers the next-input word back to the minFac
input stack in exactly |bits|+1 combined-table transitions. -/
theorem quotientRestartLoadInput_evalsTo
    (M : HighBandMinFacMachine)
    (S : PersistentStacks M)
    (state : PersistentControllerState M)
    (bits : List (PersistentControllerAlphabet M (persistentNextInputStack M)))
    (hNext : S (persistentNextInputStack M) = bits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      (persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend (true, true))
        (highBandMinFacPersistentCfg M (Sum.inr (true, true)) state S))
      (some (persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend (true, true))
        (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
          (Sum.inl M.machine.tm.initialState)
          (persistentLoadInputRunStacks M S bits)))),
      hRun.steps = bits.length + 1 := by
  let phase : Bool × Bool := (true, true)
  let active : PersistentStacks M → PersistentControllerState M →
      List (PersistentControllerAlphabet M (persistentNextInputStack M)) →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S state _ =>
      persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend phase)
        (highBandMinFacPersistentCfg M (Sum.inr phase) state S)
  let finish : PersistentStacks M →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S =>
      persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend phase)
        (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
          (Sum.inl M.machine.tm.initialState) S)
  let pushState := persistentLoadInputPushStacks M
  let nextState := fun (_ : PersistentStacks M)
      (_ : PersistentControllerState M)
      (x : PersistentControllerAlphabet M (persistentNextInputStack M))
      (_ : List (PersistentControllerAlphabet M (persistentNextInputStack M))) =>
        (Sum.inr (Sum.inr (some x)) :
          PersistentControllerState M)
  let runState := persistentLoadInputRunStacks M
  let Inv : PersistentStacks M →
      List (PersistentControllerAlphabet M (persistentNextInputStack M)) → Prop :=
    fun S bits => S (persistentNextInputStack M) = bits
  have hDone : ∀ S state, Inv S [] →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state []) = some (finish (runState S [])) := by
    intro S state hInv
    have hSource :=
      highBandMinFacPersistent_loadInput_done M S
        state hInv
    have hLift := persistentControllerStep_lift M phase (by decide)
      (highBandMinFacPersistentCfg M (Sum.inr phase) state S) rfl
    rw [hSource] at hLift
    simpa [persistentLoadInputRunStacks, persistentLoadInputDoneStacks,
      persistentLoadInputPushStacks, active, finish, runState,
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
      highBandMinFacPersistent_loadInput_step M S x xs state hInv
    have hLift := persistentControllerStep_lift M phase (by decide)
      (highBandMinFacPersistentCfg M (Sum.inr phase) state S) rfl
    rw [hSource] at hLift
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state (x :: xs)) =
          some (active (pushState S x xs)
            (nextState S state x xs) xs) := by
      simpa [persistentLoadInputRunStacks, persistentLoadInputDoneStacks,
      persistentLoadInputPushStacks, active, pushState, nextState,
        persistentControllerLiftCfgRouted, persistentControllerTargetLabel,
        persistentControllerEmbedState, persistentControllerLiftStacks,
        persistentControllerRouteMainThroughDividend, phase] using hLift
    have hInv' : Inv (pushState S x xs) xs := by
      have hNe : persistentNextInputStack M ≠ persistentInputStack M := by
        exact persistentNextInput_ne_input M
      simp [Inv, pushState, persistentLoadInputPushStacks,
        persistentNextInputStack, persistentInputStack, hNe.symm]
    exact ⟨hStep, hInv'⟩
  have hRun : ∀ S x xs,
      runState S (x :: xs) = runState (pushState S x xs) xs := by
    intro S x xs
    rfl
  obtain ⟨hRun, hSteps⟩ :=
    listLoop_evalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      active finish pushState nextState runState Inv
      hDone hCons hRun S state bits hNext
  exact ⟨hRun, hSteps⟩

end HighBandBinaryQuotientTM2InitialInputTime
end ThreeTen
end DirichletDivisor
