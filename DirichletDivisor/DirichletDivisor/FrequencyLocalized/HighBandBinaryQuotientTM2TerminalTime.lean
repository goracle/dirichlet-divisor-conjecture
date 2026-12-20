module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTerminalBranch
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTime

@[expose] public section

/-!
# Exact timing for the quotient-one terminal branch

The terminal quotient branch performs one output-dispatch transition, clears
six quotient work stacks, drains the temporary next-input symbol, restores
the designated wrapper state, and halts. This module counts every transition
in that concrete combined-table path.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2TerminalTime

open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2ControllerTime

private def evalsTo_of_step
    {σ : Type*} (step : σ → Option σ) (a b : σ)
    (h : step a = some b) :
    StateTransition.EvalsTo step a (some b) := by
  refine ⟨1, ?_⟩
  first
    | exact h
    | simpa [Function.iterate_one, flip, Option.bind] using h

/-- Generic exact timing for a finite stack loop over any symbol alphabet.
The loop consumes one symbol per transition and makes one final transition
when the stack is empty. -/
private theorem listLoopAny_evalsTo
    {α S C : Type*}
    (step : C → Option C)
    (active : S → Option Bool → List α → C)
    (finish : S → C)
    (pushState : S → α → List α → S)
    (runState : S → List α → S)
    (Inv : S → List α → Prop)
    (hDone : ∀ s state, Inv s [] →
      step (active s state []) = some (finish (runState s [])))
    (hCons : ∀ s state head bits, Inv s (head :: bits) →
      step (active s state (head :: bits)) =
          some (active (pushState s head bits) (some true) bits)
        ∧ Inv (pushState s head bits) bits)
    (hRun : ∀ s head bits,
      runState s (head :: bits) = runState (pushState s head bits) bits) :
    ∀ s state bits, Inv s bits →
      ∃ hRun : StateTransition.EvalsTo step
        (active s state bits) (some (finish (runState s bits))),
        hRun.steps = bits.length + 1 := by
  intro s state bits
  induction bits generalizing s state with
  | nil =>
      intro hInv
      exact ⟨evalsTo_of_step step _ _ (hDone s state hInv), rfl⟩
  | cons head bits ih =>
      intro hInv
      obtain ⟨hHeadEq, hInv'⟩ := hCons s state head bits hInv
      let hHead := evalsTo_of_step step _ _ hHeadEq
      obtain ⟨hTail, hTailSteps⟩ :=
        ih (pushState s head bits) (some true) hInv'
      rw [hRun s head bits]
      refine ⟨StateTransition.EvalsTo.trans step
        (active s state (head :: bits))
        (active (pushState s head bits) (some true) bits)
        (some (finish (runState (pushState s head bits) bits)))
        hHead hTail, ?_⟩
      change hTail.steps + 1 = (head :: bits).length + 1
      rw [hTailSteps]
      simp

/-- Re-index an `EvalsTo` witness along an equality of end configurations,
keeping the step count. -/
private theorem evalsTo_cast_end
    {C : Type*} {step : C → Option C} {a b b' : C}
    (h : StateTransition.EvalsTo step a (some b)) (hb : b = b') :
    ∃ h' : StateTransition.EvalsTo step a (some b'), h'.steps = h.steps := by
  subst hb
  exact ⟨h, rfl⟩

/-- Time the terminal next-input drain for an arbitrary buffer word. It
takes exactly one transition per symbol plus the final empty-buffer halt. -/
theorem quotientTerminalBuffer_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (state : Option Bool)
    (bits : List (QuotientLiftGlobalAlphabet M (nextInputBuffer M)))
    (hBuffer : S (nextInputBuffer M) = bits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientTerminalClearNextInputLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := none
          var := Sum.inr (.inl (.inr none))
          stk := Function.update S (nextInputBuffer M) [] }),
      hRun.steps = bits.length + 1 := by
  let active : QuotientTerminalCleanupStacks M →
      Option Bool → List (QuotientLiftGlobalAlphabet M (nextInputBuffer M)) →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S state _ =>
      { l := some (Sum.inr quotientTerminalClearNextInputLabel)
        var := quotientEmbedState M state
        stk := S }
  let finish : QuotientTerminalCleanupStacks M →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S =>
      { l := none
        var := Sum.inr (.inl (.inr none))
        stk := Function.update S (nextInputBuffer M) [] }
  let pushState := fun
      (S : QuotientTerminalCleanupStacks M)
      (_head : QuotientLiftGlobalAlphabet M (nextInputBuffer M))
      (tail : List (QuotientLiftGlobalAlphabet M (nextInputBuffer M))) =>
        Function.update S (nextInputBuffer M) tail
  let runState := fun
      (S : QuotientTerminalCleanupStacks M)
      (_bits : List (QuotientLiftGlobalAlphabet M (nextInputBuffer M))) =>
        Function.update S (nextInputBuffer M) []
  let Inv : QuotientTerminalCleanupStacks M →
      List (QuotientLiftGlobalAlphabet M (nextInputBuffer M)) → Prop :=
    fun S bits => S (nextInputBuffer M) = bits

  have hPopEq :
      ∀ (S : QuotientTerminalCleanupStacks M)
        (l : List (QuotientLiftGlobalAlphabet M (nextInputBuffer M))),
        S (nextInputBuffer M) = l →
        quotientTerminalClearNextInputBufferPopStacks M S =
          Function.update S (nextInputBuffer M) l.tail := by
    intro S l h
    funext k
    by_cases hk : k = nextInputBuffer M
    · subst k
      rw [quotientTerminalClearNextInputBufferPopStacks_at, h]
      simp [Function.update]
    · have hother :
          quotientTerminalClearNextInputBufferPopStacks M S k = S k :=
        quotientTerminalClearNextInputBufferPopStacks_of_ne
          M S k (Ne.symm hk)
      rw [hother]
      exact (Function.update_of_ne hk l.tail S).symm

  have hDone : ∀ S state, Inv S [] →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state []) =
        some (finish (runState S [])) := by
    intro S state hInv
    have hAux :=
      quotientClearNextInputBufferStmt_empty_step M S state hInv
    have hPop : quotientTerminalClearNextInputBufferPopStacks M S =
        Function.update S (nextInputBuffer M) [] := hPopEq S [] hInv
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientTerminalClearNextInputLabel))
          (quotientEmbedState M state) S =
          finish (runState S []) := by
      rw [highBandMinFacQuotientProgram_terminalClearNextInput]
      simpa [finish, runState, hPop] using hAux
    simpa [active, Turing.TM2.step] using congrArg some hTable

  have hCons : ∀ S state head bits, Inv S (head :: bits) →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state (head :: bits)) =
          some (active (pushState S head bits) (some true) bits)
        ∧ Inv (pushState S head bits) bits := by
    intro S state head bits hInv
    have hAux :=
      quotientClearNextInputBufferStmt_present_step M S state head bits hInv
    have hPop : quotientTerminalClearNextInputBufferPopStacks M S =
        Function.update S (nextInputBuffer M) bits := hPopEq S (head :: bits) hInv
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientTerminalClearNextInputLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientTerminalClearNextInputLabel)
            var := quotientEmbedState M (some true)
            stk := pushState S head bits } := by
      rw [highBandMinFacQuotientProgram_terminalClearNextInput]
      simpa [pushState, hPop] using hAux
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state (head :: bits)) =
            some (active (pushState S head bits) (some true) bits) := by
      simpa [active, Turing.TM2.step] using congrArg some hTable
    have hInv' : Inv (pushState S head bits) bits := by
      simp [Inv, pushState, Function.update]
    exact ⟨hStep, hInv'⟩

  have hRun : ∀ S head bits,
      runState S (head :: bits) = runState (pushState S head bits) bits := by
    intro S head bits
    change Function.update S (nextInputBuffer M) [] =
      Function.update
        (Function.update S (nextInputBuffer M) bits)
        (nextInputBuffer M) []
    funext k
    by_cases hk : k = nextInputBuffer M
    · subst k
      simp [Function.update]
    · simp [Function.update, hk]

  obtain ⟨hRun, hSteps⟩ :=
    listLoopAny_evalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      active finish pushState runState Inv hDone hCons hRun
      S state bits hBuffer
  have hEnd : finish (runState S bits) =
      { l := none
        var := Sum.inr (.inl (.inr none))
        stk := Function.update S (nextInputBuffer M) [] } := by
    have hU : runState S bits = Function.update S (nextInputBuffer M) [] := rfl
    simp only [finish, hU, Function.update_idem]
  obtain ⟨hRun', hRunSteps⟩ := evalsTo_cast_end hRun hEnd
  exact ⟨hRun', by rw [hRunSteps]; exact hSteps⟩

private theorem quotientTerminalTime_update_stack_ne
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (i j : Fin nStacks) (bits : List Bool)
    (h : i ≠ j) :
    Function.update S (quotientStack M i) bits (quotientStack M j) =
      S (quotientStack M j) := by
  have hstack : quotientStack M i ≠ quotientStack M j := by
    intro hij
    exact h (quotientStack_injective M hij)
  exact Function.update_of_ne (Ne.symm hstack) bits S

private theorem quotientTerminalTime_update_next_ne
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (i : Fin nStacks) (bits : List Bool) :
    Function.update S (quotientStack M i) bits (nextInputBuffer M) =
      S (nextInputBuffer M) :=
  Function.update_of_ne
    (Ne.symm (quotientStack_ne_nextInput M i)) bits S

/-- Time the six quotient-stack clearing phases and the final next-input
buffer drain in the actual terminal branch. Every loop costs its current
stack length plus one. -/
theorem quotientTerminalCleanup_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (state : Option Bool)
    (nrBits wBits dBits rBits seenBits qBits : List Bool)
    (bufferBits : List (QuotientLiftGlobalAlphabet M (nextInputBuffer M)))
    (hNR : S (quotientStack M ⟨sNR, by decide⟩) = nrBits)
    (hW : S (quotientStack M ⟨sW, by decide⟩) = wBits)
    (hD : S (quotientStack M ⟨sD, by decide⟩) = dBits)
    (hR : S (quotientStack M ⟨sR, by decide⟩) = rBits)
    (hSeen : S (quotientStack M ⟨sSEEN, by decide⟩) = seenBits)
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = qBits)
    (hBuffer : S (nextInputBuffer M) = bufferBits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientTerminalClearDividendLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := none
          var := Sum.inr (.inl (.inr none))
          stk :=
            Function.update
              (Function.update
                (Function.update
                  (Function.update
                    (Function.update
                      (Function.update
                        (Function.update S
                          (quotientStack M ⟨sNR, by decide⟩) [])
                        (quotientStack M ⟨sW, by decide⟩) [])
                      (quotientStack M ⟨sD, by decide⟩) [])
                    (quotientStack M ⟨sR, by decide⟩) [])
                  (quotientStack M ⟨sSEEN, by decide⟩) [])
                (quotientStack M ⟨sQ, by decide⟩) [])
              (nextInputBuffer M) [] }),
      hRun.steps =
        (nrBits.length + 1) +
          ((wBits.length + 1) +
            ((dBits.length + 1) +
              ((rBits.length + 1) +
                ((seenBits.length + 1) +
                  ((qBits.length + 1) + (bufferBits.length + 1)))))) := by
  let iNR : Fin nStacks := ⟨sNR, by decide⟩
  let iW : Fin nStacks := ⟨sW, by decide⟩
  let iD : Fin nStacks := ⟨sD, by decide⟩
  let iR : Fin nStacks := ⟨sR, by decide⟩
  let iSeen : Fin nStacks := ⟨sSEEN, by decide⟩
  let iQ : Fin nStacks := ⟨sQ, by decide⟩

  have hNRW : iNR ≠ iW := by decide
  have hNRD : iNR ≠ iD := by decide
  have hNRR : iNR ≠ iR := by decide
  have hNRSeen : iNR ≠ iSeen := by decide
  have hNRQ : iNR ≠ iQ := by decide
  have hWD : iW ≠ iD := by decide
  have hWR : iW ≠ iR := by decide
  have hWSeen : iW ≠ iSeen := by decide
  have hWQ : iW ≠ iQ := by decide
  have hDR : iD ≠ iR := by decide
  have hDSeen : iD ≠ iSeen := by decide
  have hDQ : iD ≠ iQ := by decide
  have hRSeen : iR ≠ iSeen := by decide
  have hRQ : iR ≠ iQ := by decide
  have hSeenQ : iSeen ≠ iQ := by decide

  let S₁ : QuotientTerminalCleanupStacks M :=
    Function.update S (quotientStack M iNR) []
  let S₂ : QuotientTerminalCleanupStacks M :=
    Function.update S₁ (quotientStack M iW) []
  let S₃ : QuotientTerminalCleanupStacks M :=
    Function.update S₂ (quotientStack M iD) []
  let S₄ : QuotientTerminalCleanupStacks M :=
    Function.update S₃ (quotientStack M iR) []
  let S₅ : QuotientTerminalCleanupStacks M :=
    Function.update S₄ (quotientStack M iSeen) []
  let S₆ : QuotientTerminalCleanupStacks M :=
    Function.update S₅ (quotientStack M iQ) []

  have hW₁ : S₁ (quotientStack M iW) = wBits :=
    (quotientTerminalTime_update_stack_ne M S iNR iW [] hNRW).trans hW
  have hD₁ : S₁ (quotientStack M iD) = dBits :=
    (quotientTerminalTime_update_stack_ne M S iNR iD [] hNRD).trans hD
  have hR₁ : S₁ (quotientStack M iR) = rBits :=
    (quotientTerminalTime_update_stack_ne M S iNR iR [] hNRR).trans hR
  have hSeen₁ : S₁ (quotientStack M iSeen) = seenBits :=
    (quotientTerminalTime_update_stack_ne M S iNR iSeen [] hNRSeen).trans hSeen
  have hQ₁ : S₁ (quotientStack M iQ) = qBits :=
    (quotientTerminalTime_update_stack_ne M S iNR iQ [] hNRQ).trans hQ
  have hBuffer₁ : S₁ (nextInputBuffer M) = bufferBits :=
    (quotientTerminalTime_update_next_ne M S iNR []).trans hBuffer

  have hD₂ : S₂ (quotientStack M iD) = dBits :=
    (quotientTerminalTime_update_stack_ne M S₁ iW iD [] hWD).trans hD₁
  have hR₂ : S₂ (quotientStack M iR) = rBits :=
    (quotientTerminalTime_update_stack_ne M S₁ iW iR [] hWR).trans hR₁
  have hSeen₂ : S₂ (quotientStack M iSeen) = seenBits :=
    (quotientTerminalTime_update_stack_ne M S₁ iW iSeen [] hWSeen).trans hSeen₁
  have hQ₂ : S₂ (quotientStack M iQ) = qBits :=
    (quotientTerminalTime_update_stack_ne M S₁ iW iQ [] hWQ).trans hQ₁
  have hBuffer₂ : S₂ (nextInputBuffer M) = bufferBits :=
    (quotientTerminalTime_update_next_ne M S₁ iW []).trans hBuffer₁

  have hR₃ : S₃ (quotientStack M iR) = rBits :=
    (quotientTerminalTime_update_stack_ne M S₂ iD iR [] hDR).trans hR₂
  have hSeen₃ : S₃ (quotientStack M iSeen) = seenBits :=
    (quotientTerminalTime_update_stack_ne M S₂ iD iSeen [] hDSeen).trans hSeen₂
  have hQ₃ : S₃ (quotientStack M iQ) = qBits :=
    (quotientTerminalTime_update_stack_ne M S₂ iD iQ [] hDQ).trans hQ₂
  have hBuffer₃ : S₃ (nextInputBuffer M) = bufferBits :=
    (quotientTerminalTime_update_next_ne M S₂ iD []).trans hBuffer₂

  have hSeen₄ : S₄ (quotientStack M iSeen) = seenBits :=
    (quotientTerminalTime_update_stack_ne M S₃ iR iSeen [] hRSeen).trans hSeen₃
  have hQ₄ : S₄ (quotientStack M iQ) = qBits :=
    (quotientTerminalTime_update_stack_ne M S₃ iR iQ [] hRQ).trans hQ₃
  have hBuffer₄ : S₄ (nextInputBuffer M) = bufferBits :=
    (quotientTerminalTime_update_next_ne M S₃ iR []).trans hBuffer₃

  have hQ₅ : S₅ (quotientStack M iQ) = qBits :=
    (quotientTerminalTime_update_stack_ne M S₄ iSeen iQ [] hSeenQ).trans hQ₄
  have hBuffer₅ : S₅ (nextInputBuffer M) = bufferBits :=
    (quotientTerminalTime_update_next_ne M S₄ iSeen []).trans hBuffer₄
  have hBuffer₆ : S₆ (nextInputBuffer M) = bufferBits :=
    (quotientTerminalTime_update_next_ne M S₅ iQ []).trans hBuffer₅

  obtain ⟨hNRRun, hNRSteps⟩ :=
    quotientClearStack_evalsTo M
      (highBandMinFacQuotientProgram M) iNR
      quotientTerminalClearDividendLabel (Sum.inr quotientTerminalClearWidthLabel)
      S state nrBits hNR (by rfl)
  obtain ⟨hWRun, hWSteps⟩ :=
    quotientClearStack_evalsTo M
      (highBandMinFacQuotientProgram M) iW
      quotientTerminalClearWidthLabel (Sum.inr quotientTerminalClearDivisorLabel)
      S₁ none wBits hW₁ (by rfl)
  obtain ⟨hDRun, hDSteps⟩ :=
    quotientClearStack_evalsTo M
      (highBandMinFacQuotientProgram M) iD
      quotientTerminalClearDivisorLabel (Sum.inr quotientTerminalClearRemainderLabel)
      S₂ none dBits hD₂ (by rfl)
  obtain ⟨hRRun, hRSteps⟩ :=
    quotientClearStack_evalsTo M
      (highBandMinFacQuotientProgram M) iR
      quotientTerminalClearRemainderLabel (Sum.inr quotientTerminalClearSeenLabel)
      S₃ none rBits hR₃ (by rfl)
  obtain ⟨hSeenRun, hSeenSteps⟩ :=
    quotientClearStack_evalsTo M
      (highBandMinFacQuotientProgram M) iSeen
      quotientTerminalClearSeenLabel (Sum.inr quotientTerminalClearBufferLabel)
      S₄ none seenBits hSeen₄ (by rfl)
  obtain ⟨hQRun, hQSteps⟩ :=
    quotientClearStack_evalsTo M
      (highBandMinFacQuotientProgram M) iQ
      quotientTerminalClearBufferLabel (Sum.inr quotientTerminalClearNextInputLabel)
      S₅ none qBits hQ₅ (by rfl)
  obtain ⟨hBufferRun, hBufferSteps⟩ :=
    quotientTerminalBuffer_evalsTo M S₆ none bufferBits hBuffer₆

  let hAll := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr quotientTerminalClearDividendLabel)
      var := quotientEmbedState M state
      stk := S }
    { l := some (Sum.inr quotientTerminalClearWidthLabel)
      var := quotientEmbedState M none
      stk := S₁ }
    (some
      { l := none
        var := Sum.inr (.inl (.inr none))
        stk := Function.update S₆ (nextInputBuffer M) [] })
    hNRRun
    (StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientTerminalClearWidthLabel)
        var := quotientEmbedState M none
        stk := S₁ }
      { l := some (Sum.inr quotientTerminalClearDivisorLabel)
        var := quotientEmbedState M none
        stk := S₂ }
      (some
        { l := none
          var := Sum.inr (.inl (.inr none))
          stk := Function.update S₆ (nextInputBuffer M) [] })
      hWRun
      (StateTransition.EvalsTo.trans
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr quotientTerminalClearDivisorLabel)
          var := quotientEmbedState M none
          stk := S₂ }
        { l := some (Sum.inr quotientTerminalClearRemainderLabel)
          var := quotientEmbedState M none
          stk := S₃ }
        (some
          { l := none
            var := Sum.inr (.inl (.inr none))
            stk := Function.update S₆ (nextInputBuffer M) [] })
        hDRun
        (StateTransition.EvalsTo.trans
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          { l := some (Sum.inr quotientTerminalClearRemainderLabel)
            var := quotientEmbedState M none
            stk := S₃ }
          { l := some (Sum.inr quotientTerminalClearSeenLabel)
            var := quotientEmbedState M none
            stk := S₄ }
          (some
            { l := none
              var := Sum.inr (.inl (.inr none))
              stk := Function.update S₆ (nextInputBuffer M) [] })
          hRRun
          (StateTransition.EvalsTo.trans
            (Turing.TM2.step (highBandMinFacQuotientProgram M))
            { l := some (Sum.inr quotientTerminalClearSeenLabel)
              var := quotientEmbedState M none
              stk := S₄ }
            { l := some (Sum.inr quotientTerminalClearBufferLabel)
              var := quotientEmbedState M none
              stk := S₅ }
            (some
              { l := none
                var := Sum.inr (.inl (.inr none))
                stk := Function.update S₆ (nextInputBuffer M) [] })
            hSeenRun
            (StateTransition.EvalsTo.trans
              (Turing.TM2.step (highBandMinFacQuotientProgram M))
              { l := some (Sum.inr quotientTerminalClearBufferLabel)
                var := quotientEmbedState M none
                stk := S₅ }
              { l := some (Sum.inr quotientTerminalClearNextInputLabel)
                var := quotientEmbedState M none
                stk := S₆ }
              (some
                { l := none
                  var := Sum.inr (.inl (.inr none))
                  stk := Function.update S₆ (nextInputBuffer M) [] })
              hQRun hBufferRun)))))

  refine ⟨hAll, ?_⟩
  calc
    hAll.steps =
        hNRRun.steps +
          (hWRun.steps +
            (hDRun.steps +
              (hRRun.steps + (hSeenRun.steps + (hQRun.steps + hBufferRun.steps))))) := rfl
    _ =
        (nrBits.length + 1) +
          ((wBits.length + 1) +
            ((dBits.length + 1) +
              ((rBits.length + 1) +
                ((seenBits.length + 1) +
                  ((qBits.length + 1) + (bufferBits.length + 1)))))) := by
      rw [hNRSteps, hWSteps, hDSteps, hRSteps, hSeenSteps, hQSteps, hBufferSteps]

private theorem quotientOneTerminalDispatch_preserves_other
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (i : Fin nStacks)
    (hOut : (⟨sOUT, by decide⟩ : Fin nStacks) ≠ i)
    (hQ : (⟨sQ, by decide⟩ : Fin nStacks) ≠ i) :
    quotientOneTerminalDispatchStacks M S (quotientStack M i) =
      S (quotientStack M i) := by
  let iOut : Fin nStacks := ⟨sOUT, by decide⟩
  let iQ : Fin nStacks := ⟨sQ, by decide⟩
  have hout : quotientStack M iOut ≠ quotientStack M i := by
    intro hij
    exact hOut (quotientStack_injective M hij)
  have hq : quotientStack M iQ ≠ quotientStack M i := by
    intro hij
    exact hQ (quotientStack_injective M hij)
  unfold quotientOneTerminalDispatchStacks
  let A : QuotientTerminalCleanupStacks M := Function.update S (quotientStack M iOut) []
  let B : QuotientTerminalCleanupStacks M :=
    Function.update A (nextInputBuffer M) [some (M.machine.inputAlphabet.invFun true)]
  let C : QuotientTerminalCleanupStacks M := Function.update B (quotientStack M iQ) [true]
  let D : QuotientTerminalCleanupStacks M := Function.update C (quotientStack M iOut) []
  have h1 : D (quotientStack M i) = C (quotientStack M i) :=
    Function.update_of_ne (Ne.symm hout) [] C
  have h2 : C (quotientStack M i) = B (quotientStack M i) :=
    Function.update_of_ne (Ne.symm hq) [true] B
  have h3 : B (quotientStack M i) = A (quotientStack M i) :=
    Function.update_of_ne (quotientStack_ne_nextInput M i)
      [some (M.machine.inputAlphabet.invFun true)] A
  have h4 : A (quotientStack M i) = S (quotientStack M i) :=
    Function.update_of_ne (Ne.symm hout) [] S
  exact h1.trans (h2.trans (h3.trans h4))

/-- Time the complete quotient-one terminal branch from the real post-
division dispatcher. The dispatcher costs one transition; the six quotient
stack clears and the temporary buffer drain are all timed exactly. -/
theorem quotientTerminalBranch_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (state : QuotientLiftGlobalState M)
    (nrBits wBits dBits rBits seenBits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = [true])
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = [])
    (hNR : S (quotientStack M ⟨sNR, by decide⟩) = nrBits)
    (hW : S (quotientStack M ⟨sW, by decide⟩) = wBits)
    (hD : S (quotientStack M ⟨sD, by decide⟩) = dBits)
    (hR : S (quotientStack M ⟨sR, by decide⟩) = rBits)
    (hSeen : S (quotientStack M ⟨sSEEN, by decide⟩) = seenBits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := state
        stk := S }
      (some
        { l := none
          var := Sum.inr (.inl (.inr none))
          stk :=
            Function.update
              (Function.update
                (Function.update
                  (Function.update
                    (Function.update
                      (Function.update
                        (Function.update
                          (quotientOneTerminalDispatchStacks M S)
                          (quotientStack M ⟨sNR, by decide⟩) [])
                        (quotientStack M ⟨sW, by decide⟩) [])
                      (quotientStack M ⟨sD, by decide⟩) [])
                    (quotientStack M ⟨sR, by decide⟩) [])
                  (quotientStack M ⟨sSEEN, by decide⟩) [])
                (quotientStack M ⟨sQ, by decide⟩) [])
              (nextInputBuffer M) [] }),
      hRun.steps =
        1 +
          ((nrBits.length + 1) +
            ((wBits.length + 1) +
              ((dBits.length + 1) +
                ((rBits.length + 1) +
                  ((seenBits.length + 1) + (2 + 2)))))) := by
  let Sdispatch := quotientOneTerminalDispatchStacks M S
  have hNR' :
      Sdispatch (quotientStack M ⟨sNR, by decide⟩) = nrBits :=
    (quotientOneTerminalDispatch_preserves_other M S ⟨sNR, by decide⟩
      (by decide) (by decide)).trans hNR
  have hW' :
      Sdispatch (quotientStack M ⟨sW, by decide⟩) = wBits :=
    (quotientOneTerminalDispatch_preserves_other M S ⟨sW, by decide⟩
      (by decide) (by decide)).trans hW
  have hD' :
      Sdispatch (quotientStack M ⟨sD, by decide⟩) = dBits :=
    (quotientOneTerminalDispatch_preserves_other M S ⟨sD, by decide⟩
      (by decide) (by decide)).trans hD
  have hR' :
      Sdispatch (quotientStack M ⟨sR, by decide⟩) = rBits :=
    (quotientOneTerminalDispatch_preserves_other M S ⟨sR, by decide⟩
      (by decide) (by decide)).trans hR
  have hSeen' :
      Sdispatch (quotientStack M ⟨sSEEN, by decide⟩) = seenBits :=
    (quotientOneTerminalDispatch_preserves_other M S ⟨sSEEN, by decide⟩
      (by decide) (by decide)).trans hSeen
  have hQ' := quotientOneTerminalDispatchStacks_q M S
  have hBuffer' := quotientOneTerminalDispatchStacks_nextInput M S

  have hDispatchStep0 :=
    quotientPrepareNextInputStmt_one_step M S hOut hNext hQ
  have hDispatchStep :
      Turing.TM2.stepAux (quotientPrepareNextInputStmt M) state S =
        { l := some (Sum.inr quotientTerminalClearDividendLabel)
          var := quotientEmbedState M none
          stk := Sdispatch } := by
    rw [quotientPrepareNextInputStmt_stepAux_state_irrelevant
      M state (quotientEmbedState M (some true)) S]
    exact hDispatchStep0
  have hDispatchTable :
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientPrepareNextInputLabel)
          var := state
          stk := S } =
      some
        { l := some (Sum.inr quotientTerminalClearDividendLabel)
          var := quotientEmbedState M none
          stk := Sdispatch } := by
    change
      some (Turing.TM2.stepAux
        (highBandMinFacQuotientProgram M
          (Sum.inr quotientPrepareNextInputLabel))
        state S) = _
    rw [show highBandMinFacQuotientProgram M
      (Sum.inr quotientPrepareNextInputLabel) =
        quotientPrepareNextInputStmt M from rfl, hDispatchStep]
  let hDispatchRun := evalsTo_of_step
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr quotientPrepareNextInputLabel)
      var := state
      stk := S }
    { l := some (Sum.inr quotientTerminalClearDividendLabel)
      var := quotientEmbedState M none
      stk := Sdispatch }
    hDispatchTable

  obtain ⟨hCleanup, hCleanupSteps⟩ :=
    quotientTerminalCleanup_evalsTo M Sdispatch none
      nrBits wBits dBits rBits seenBits [true]
      [some (M.machine.inputAlphabet.invFun true)]
      hNR' hW' hD' hR' hSeen' hQ' hBuffer'

  let hAll := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr quotientPrepareNextInputLabel)
      var := state
      stk := S }
    { l := some (Sum.inr quotientTerminalClearDividendLabel)
      var := quotientEmbedState M none
      stk := Sdispatch }
    (some
      { l := none
        var := Sum.inr (.inl (.inr none))
        stk :=
          Function.update
            (Function.update
              (Function.update
                (Function.update
                  (Function.update
                    (Function.update
                      (Function.update Sdispatch
                        (quotientStack M ⟨sNR, by decide⟩) [])
                      (quotientStack M ⟨sW, by decide⟩) [])
                    (quotientStack M ⟨sD, by decide⟩) [])
                  (quotientStack M ⟨sR, by decide⟩) [])
                (quotientStack M ⟨sSEEN, by decide⟩) [])
              (quotientStack M ⟨sQ, by decide⟩) [])
            (nextInputBuffer M) [] })
    hDispatchRun hCleanup

  refine ⟨hAll, ?_⟩
  have hCleanupExact :
      hCleanup.steps =
        (nrBits.length + 1) +
          ((wBits.length + 1) +
            ((dBits.length + 1) +
              ((rBits.length + 1) +
                ((seenBits.length + 1) + (2 + 2))))) := by
    rw [hCleanupSteps] <;> rfl
  calc
    hAll.steps = hCleanup.steps + hDispatchRun.steps := rfl
    _ = 1 + ((nrBits.length + 1) +
          ((wBits.length + 1) +
            ((dBits.length + 1) +
              ((rBits.length + 1) +
                ((seenBits.length + 1) + (2 + 2)))))) := by
      have h1 : hDispatchRun.steps = 1 := rfl
      rw [hCleanupExact, h1]
      omega

end HighBandBinaryQuotientTM2TerminalTime
end ThreeTen
end DirichletDivisor
