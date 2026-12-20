module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2InitialPreludeTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2MinFacCall

@[expose] public section

/-!
# Exact public-input to first minFac-return timing

The public-input prelude, dividend preparation, and actual external minFac
call are composed in the one combined finite TM2 table.  The first dividend
pop overwrites the incoming global state, so the timing bridge accepts the
real state produced by the public-input controller rather than assuming a
quotient-local state at the entry boundary.

For an input word of length L, the two persistent input passes cost 2L+2,
dividend preparation costs L+1, and the minFac subroutine retains its supplied
time bound.  Thus the wrapper overhead before the minFac-return port is
exactly 3L+3.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2InitialCallTime

open Computability
open StateTransition
open HighBandBinaryQuotientTM2ControllerTime
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2InitialInputTime
open HighBandBinaryQuotientTM2InitialPreludeTime
open HighBandBinaryQuotientTM2MinFacCall
open HighBandBinaryQuotientTM2Lift

/-- A finite TM2 configuration is determined by its label, state, and
dependent stack family. -/
private theorem tm2Cfg_ext
    {K : Type*} [DecidableEq K] {Γ : K → Type*} {Λ σ : Type*}
    {a b : Turing.TM2.Cfg Γ Λ σ}
    (hl : a.l = b.l) (hv : a.var = b.var)
    (hs : ∀ k, a.stk k = b.stk k) :
    a = b := by
  cases a with
  | mk al av astk =>
    cases b with
    | mk bl bv bstk =>
      cases hl
      cases hv
      have hstk : astk = bstk := funext hs
      cases hstk
      rfl

/-- Re-index a timed execution witness along an equality of its start
configurations, preserving the step count. -/
private theorem evalsTo_cast_start
    {C : Type*} {step : C → Option C} {a a' : C}
    {b : Option C}
    (h : StateTransition.EvalsTo step a b) (ha : a = a') :
    ∃ h' : StateTransition.EvalsTo step a' b, h'.steps = h.steps := by
  subst ha
  exact ⟨h, rfl⟩

/-- The dividend-preparation statement discards its incoming local state
during its first pop: the pop handler constructs the next state solely from
the symbol just read. -/
private theorem quotientPrepareDividend_stepAux_state_irrel
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M) :
    Turing.TM2.stepAux (quotientPrepareDividendStmt M) state S =
      Turing.TM2.stepAux (quotientPrepareDividendStmt M)
        (quotientEmbedState M none) S := by
  simp [quotientPrepareDividendStmt, Turing.TM2.stepAux]

/-- A concrete transition is an EvalsTo witness with one step. -/
private def evalsTo_of_step
    {σ : Type*} (step : σ → Option σ) (a b : σ)
    (h : step a = some b) :
    StateTransition.EvalsTo step a (some b) := by
  refine ⟨1, ?_⟩
  first
    | exact h
    | simpa [Function.iterate_one, flip, Option.bind] using h

/-- Dividend preparation has exactly |bits|+1 transitions even when entered
with the external minFac state produced by the public-input prelude. -/
theorem quotientPrepareDividend_evalsTo_from_global_state
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (bits : List Bool)
    (hCofactor :
      S (persistentCofactor M) = quotientCofactorWord M bits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareDividendLabel)
        var := state
        stk := S }
      (some
        { l := some (Sum.inl M.machine.tm.main)
          var := Sum.inl M.machine.tm.initialState
          stk := quotientPrepareDividendRunStacks M S bits }),
      hRun.steps = bits.length + 1 := by
  classical
  cases bits with
  | nil =>
      have hAux₀ :=
        quotientPrepareDividendStmt_empty_step M S none hCofactor
      have hAux :=
        (quotientPrepareDividend_stepAux_state_irrel M S state).trans hAux₀
      have hTable :
          Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientPrepareDividendLabel))
            state S =
          { l := some (Sum.inl M.machine.tm.main)
            var := Sum.inl M.machine.tm.initialState
            stk := quotientPrepareDividendRunStacks M S [] } := by
        change Turing.TM2.stepAux (quotientPrepareDividendStmt M)
          state S = _
        simpa [quotientPrepareDividendRunStacks] using hAux
      have hStep :
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientPrepareDividendLabel)
              var := state
              stk := S } =
          some
            { l := some (Sum.inl M.machine.tm.main)
              var := Sum.inl M.machine.tm.initialState
              stk := quotientPrepareDividendRunStacks M S [] } := by
        change some (Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientPrepareDividendLabel)) state S) = _
        rw [hTable]
      exact ⟨evalsTo_of_step
        (Turing.TM2.step (highBandMinFacQuotientProgram M)) _ _ hStep, by rfl⟩
  | cons bit bits =>
      let S' := quotientPrepareDividendPushStacks M S bit bits
      have hAux₀ :=
        quotientPrepareDividendStmt_present_step M S none bit bits hCofactor
      have hAux :=
        (quotientPrepareDividend_stepAux_state_irrel M S state).trans hAux₀
      have hTable :
          Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientPrepareDividendLabel))
            state S =
          { l := some (Sum.inr quotientPrepareDividendLabel)
            var := quotientEmbedState M (some bit)
            stk := S' } := by
        change Turing.TM2.stepAux (quotientPrepareDividendStmt M)
          state S = _
        simpa [S'] using hAux
      have hStep :
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientPrepareDividendLabel)
              var := state
              stk := S } =
          some
            { l := some (Sum.inr quotientPrepareDividendLabel)
              var := quotientEmbedState M (some bit)
              stk := S' } := by
        change some (Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientPrepareDividendLabel)) state S) = _
        rw [hTable]
      have hCofactor' :
          S' (persistentCofactor M) = quotientCofactorWord M bits := by
        simpa [S'] using
          quotientPrepareDividendPushStacks_cofactor M S bit bits
      obtain ⟨hTail, hTailSteps⟩ :=
        quotientPrepareDividend_evalsTo M S' (some bit) bits hCofactor'
      let hHead := evalsTo_of_step
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        _ _ hStep
      have hStacks :
          quotientPrepareDividendRunStacks M S (bit :: bits) =
            quotientPrepareDividendRunStacks M S' bits := by
        rfl
      rw [hStacks]
      refine ⟨StateTransition.EvalsTo.trans
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        _ _ _ hHead hTail, ?_⟩
      change hTail.steps + 1 = (bit :: bits).length + 1
      rw [hTailSteps]
      rfl

/-- From the actual public finite-machine input, run the persistent input
prelude, prepare the quotient dividend, and execute the real minFac machine.
The endpoint is the actual combined-table minFac-return configuration.  If
the public encoding has length L, the total time is bounded by the supplied
single-call minFac time plus 3L+3 controller transitions. -/
theorem quotientInitialToMinFacReturn_evalsInTime
    (M : HighBandMinFacMachine) (n : ℕ) :
    ∃ base : QuotientAuxStackFamily M,
      Nonempty (StateTransition.EvalsToInTime
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n))
        (some (quotientMinFacCfgOver M base
          (highBandMinFacHaltConfig M n)))
        (M.machine.time (Computability.encodeNat n).length +
          3 * (Computability.encodeNat n).length + 3)) := by
  classical
  let bits := Computability.encodeNat n
  obtain ⟨Sfinal, hPrelude, hPreludeSteps, hInput, hCofactor,
    _hScratch, _hNext, _hAccumulator, hOtherMinFac⟩ :=
    quotientInitialPrelude_evalsTo M n
  let S₀ : QuotientControllerGadgetStacks M :=
    persistentControllerLiftStacks M Sfinal
  have hCofactor₀ :
      S₀ (persistentCofactor M) = quotientCofactorWord M bits := by
    change cast (congrArg List
      (persistentControllerStackAlphabet M (.inr (true, false))))
      (Sfinal (.inr (true, false))) = quotientCofactorWord M bits
    rw [hCofactor]
    change List.map some
        (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n)) =
      List.map (fun bit => some (M.machine.inputAlphabet.invFun bit))
        (Computability.encodeNat n)
    rw [List.map_map]
    rfl

  have hEnd :
      persistentControllerLiftCfgRouted M true
        (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
          (Sum.inl M.machine.tm.initialState) Sfinal) =
      { l := some (Sum.inr quotientPrepareDividendLabel)
        var := Sum.inl M.machine.tm.initialState
        stk := S₀ } := by
    apply tm2Cfg_ext
    · first
        | rfl
        | simp [persistentControllerLiftCfgRouted,
            persistentControllerTargetLabel, highBandMinFacPersistentCfg]
    · rfl
    · intro k
      rfl

  obtain ⟨hPrep, hPrepSteps⟩ :=
    quotientPrepareDividend_evalsTo_from_global_state
      M S₀ (Sum.inl M.machine.tm.initialState) bits hCofactor₀
  obtain ⟨hPrepCast, hPrepCastSteps⟩ :=
    evalsTo_cast_start hPrep hEnd.symm

  let S₁ : QuotientControllerGadgetStacks M :=
    quotientPrepareDividendRunStacks M S₀ bits
  let base : QuotientAuxStackFamily M := fun i => S₁ (Sum.inr i)
  let c₀ := Turing.initList M.machine.tm
    (List.map M.machine.inputAlphabet.invFun bits)
  let prepEnd : Turing.TM2.Cfg
      (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M)
      (QuotientLiftGlobalState M) :=
    { l := some (Sum.inl M.machine.tm.main)
      var := Sum.inl M.machine.tm.initialState
      stk := S₁ }

  have hS₁MinFac :
      ∀ k : M.machine.tm.K,
        S₁ (.inl k) = (c₀.stk k).map some := by
    intro k
    show quotientPrepareDividendRunStacks M S₀ bits (Sum.inl k) =
      List.map some (c₀.stk k)
    rw [quotientPrepareDividendRunStacks_preserves_minFac M S₀ bits k]
    by_cases hk : k = M.machine.tm.k₀
    · subst k
      change Sfinal (.inl M.machine.tm.k₀) =
        (c₀.stk M.machine.tm.k₀).map some
      rw [hInput, show c₀.stk M.machine.tm.k₀ =
        List.map M.machine.inputAlphabet.invFun bits from
          quotientInitList_input M.machine.tm _]
      first
        | rfl
        | simp [highBandMinFacQuotientInput, bits]
    · have hEmpty : Sfinal (.inl k) = [] := hOtherMinFac k hk
      have hInit : c₀.stk k = [] :=
        quotientInitList_other M.machine.tm
          (List.map M.machine.inputAlphabet.invFun bits) k hk
      change Sfinal (.inl k) = (c₀.stk k).map some
      rw [hEmpty, hInit]
      rfl

  have hMainCfg :
      prepEnd = quotientMinFacCfgOver M base c₀ := by
    apply tm2Cfg_ext
    · rfl
    · rfl
    · intro k
      cases k with
      | inl k =>
          exact hS₁MinFac k
      | inr i =>
          rfl

  have hMinFacTime :=
    quotientMinFacCall_evals_in_time_over M base n
  let hMinFacEvals :
      StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        (quotientMinFacCfgOver M base c₀)
        (some (quotientMinFacCfgOver M base
          (highBandMinFacHaltConfig M n))) :=
    ⟨hMinFacTime.steps, hMinFacTime.evals_in_steps⟩
  obtain ⟨hMinFacCast, hMinFacCastSteps⟩ :=
    evalsTo_cast_start hMinFacEvals hMainCfg.symm

  let hPrePrep := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    (Turing.initList (highBandMinFacQuotientFinTM2 M)
      (highBandMinFacQuotientInput M n))
    (persistentControllerLiftCfgRouted M true
      (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
        (Sum.inl M.machine.tm.initialState) Sfinal))
    (some prepEnd)
    hPrelude hPrepCast
  let hAll := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    (Turing.initList (highBandMinFacQuotientFinTM2 M)
      (highBandMinFacQuotientInput M n))
    prepEnd
    (some (quotientMinFacCfgOver M base
      (highBandMinFacHaltConfig M n)))
    hPrePrep hMinFacCast

  have hAllSteps :
      hAll.steps =
        hMinFacTime.steps + (bits.length + 1) +
          (2 * (highBandMinFacQuotientInput M n).length + 2) := by
    change hMinFacCast.steps + (hPrepCast.steps + hPrelude.steps) = _
    have hEv : hMinFacEvals.steps = hMinFacTime.steps := rfl
    rw [hMinFacCastSteps, hPrepCastSteps, hPrepSteps, hPreludeSteps, hEv]
    first | omega | skip

  have hInputLength :
      (highBandMinFacQuotientInput M n).length = bits.length := by
    simp [highBandMinFacQuotientInput, bits]

  have hAllBound :
      hAll.steps ≤
        M.machine.time (Computability.encodeNat n).length +
          3 * (Computability.encodeNat n).length + 3 := by
    have hTime := hMinFacTime.steps_le_m
    have hb : bits.length = (Computability.encodeNat n).length := rfl
    rw [hAllSteps]
    omega

  refine ⟨base, ?_⟩
  exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩

end HighBandBinaryQuotientTM2InitialCallTime
end ThreeTen
end DirichletDivisor
