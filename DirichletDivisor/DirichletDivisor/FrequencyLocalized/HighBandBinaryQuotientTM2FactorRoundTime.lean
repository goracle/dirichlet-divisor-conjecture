module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2FactorRound
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2CompileTimeCost

@[expose] public section

/-!
# Timed factor setup and compiled quotient execution

The minFac-return controller path consists of four finite TM2 loops:
factor capture, divisor alignment, width restoration, and divisor transfer.
Their exact costs are respectively e+1, w+1, w+1, and e+1, where e is the
factor-word length and w is the prepared dividend width.

The first factor-capture pop discards the external minFac state and creates
the quotient-local bit state. This module first extends the factor-capture
timer to that real global entry state, then composes all four loops with the
compiled quotient timer over the live wrapper stacks.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2FactorRoundTime

open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2ControllerTime
open HighBandBinaryQuotientTM2ControllerFactorSaveRun
open HighBandBinaryQuotientTM2ControllerAlignTrace
open HighBandBinaryQuotientTM2ControllerRestoreWidthTrace
open HighBandBinaryQuotientTM2ControllerTransferDivisorTrace
open HighBandBinaryQuotientTM2SetupSourceInput
open HighBandBinaryQuotientTM2FactorRound
open HighBandBinaryQuotientTM2CompileTimeCost
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2CompileTimeLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientComposition

/-- A concrete transition is a one-step EvalsTo witness. -/
private def evalsTo_of_step
    {σ : Type*} (step : σ → Option σ) (a b : σ)
    (h : step a = some b) :
    StateTransition.EvalsTo step a (some b) := by
  refine ⟨1, ?_⟩
  first
    | exact h
    | simpa [Function.iterate_one, flip, Option.bind] using h

/-- The factor-save statement's first pop ignores the incoming global
control state: the handler replaces it using only the popped output symbol. -/
private theorem quotientSaveFactor_stepAux_state_irrel
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M) :
    Turing.TM2.stepAux (quotientSaveFactorStmt M) state S =
      Turing.TM2.stepAux (quotientSaveFactorStmt M)
        (quotientEmbedState M none) S := by
  simp [quotientSaveFactorStmt, Turing.TM2.stepAux]

/-- Exact factor-capture timing from the actual global minFac-return state.
The first pop normalizes that state; the remaining iterations use the
ordinary quotient-local timing theorem. -/
theorem quotientSaveFactor_evalsTo_from_global_state
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (bits : List Bool)
    (hOutput :
      S (quotientFactorOutputStack M) =
        quotientFactorOutputWord M bits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientControllerMinFacReturnLabel)
        var := state
        stk := S }
      (some
        { l := some (Sum.inr quotientAlignDivisorLabel)
          var := quotientEmbedState M none
          stk := quotientSaveFactorRunStacks M S bits }),
      hRun.steps = bits.length + 1 := by
  classical
  have hProgram :
      highBandMinFacQuotientProgram M
        (Sum.inr quotientControllerMinFacReturnLabel) =
          quotientSaveFactorStmt M :=
    highBandMinFacQuotientProgram_controller_factorSave M
  cases bits with
  | nil =>
      have hAux₀ :=
        quotientSaveFactorStmt_empty_step M S none hOutput
      have hAux :=
        (quotientSaveFactor_stepAux_state_irrel M S state).trans hAux₀
      have hTable :
          Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientControllerMinFacReturnLabel))
            state S =
          { l := some (Sum.inr quotientAlignDivisorLabel)
            var := quotientEmbedState M none
            stk := quotientSaveFactorRunStacks M S [] } := by
        rw [hProgram]
        change Turing.TM2.stepAux (quotientSaveFactorStmt M) state S = _
        simpa [quotientSaveFactorRunStacks] using hAux
      have hStep :
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientControllerMinFacReturnLabel)
              var := state
              stk := S } =
          some
            { l := some (Sum.inr quotientAlignDivisorLabel)
              var := quotientEmbedState M none
              stk := quotientSaveFactorRunStacks M S [] } := by
        change some (Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientControllerMinFacReturnLabel)) state S) = _
        rw [hTable]
      exact
        ⟨evalsTo_of_step
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          _ _ hStep, by rfl⟩
  | cons bit bits =>
      let S' := quotientSaveFactorPushStacks M S bit bits
      have hAux₀ :=
        quotientSaveFactorStmt_present_step M S none bit bits hOutput
      have hAux :=
        (quotientSaveFactor_stepAux_state_irrel M S state).trans hAux₀
      have hTable :
          Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientControllerMinFacReturnLabel))
            state S =
          { l := some (Sum.inr quotientControllerMinFacReturnLabel)
            var := quotientEmbedState M (some bit)
            stk := S' } := by
        rw [hProgram]
        change Turing.TM2.stepAux (quotientSaveFactorStmt M) state S = _
        simpa [S'] using hAux
      have hStep :
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientControllerMinFacReturnLabel)
              var := state
              stk := S } =
          some
            { l := some (Sum.inr quotientControllerMinFacReturnLabel)
              var := quotientEmbedState M (some bit)
              stk := S' } := by
        change some (Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientControllerMinFacReturnLabel)) state S) = _
        rw [hTable]
      have hOutput' :
          S' (quotientFactorOutputStack M) =
            quotientFactorOutputWord M bits := by
        simpa [S'] using quotientSaveFactorPushStacks_output M S bit bits
      obtain ⟨hTail, hTailSteps⟩ :=
        quotientSaveFactor_evalsTo M S' (some bit) bits hOutput'
      let hHead := evalsTo_of_step
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        _ _ hStep
      have hStacks :
          quotientSaveFactorRunStacks M S (bit :: bits) =
            quotientSaveFactorRunStacks M S' bits := by
        rfl
      rw [hStacks]
      refine ⟨StateTransition.EvalsTo.trans
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        _ _ _ hHead hTail, ?_⟩
      change hTail.steps + 1 = (bit :: bits).length + 1
      rw [hTailSteps]
      rfl

/-- The four controller setup phases have an exact combined TM2 transition
count and reach the actual compiled quotient root over the live stack family. -/
theorem quotientSetupAtDivision_evalsTo_quotientRoot
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (cofactorBits factorBits : List Bool)
    (h : HighBandBinaryQuotientSetupStart M cofactorBits factorBits S) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientControllerMinFacReturnLabel)
        var := state
        stk := S }
      (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel
        (quotientSetupAtDivision M S factorBits (cofactorBits.length + 1))
        (quotientConfig binaryQuotientProgram
          (some (progNodeEntry binaryQuotientProgram)) none
          (quotientControllerSourceStackView M
            (quotientSetupAtDivision M S factorBits
              (cofactorBits.length + 1)))))),
      hRun.steps =
        2 * factorBits.length + 2 * (cofactorBits.length + 1) + 4 := by
  classical
  let w := cofactorBits.length + 1
  let e := factorBits.length
  let S₁ := quotientSaveFactorRunStacks M S factorBits
  let S₂ := quotientAlignRunStacks M S₁ w e
  let S₃ := quotientRestoreWidthRunStacks M w S₂
  let S₄ := quotientTransferDivisorRunStacks M S₃ factorBits.reverse

  have he : e ≤ w := by
    dsimp [e, w]
    have := h.factorFits
    omega

  obtain ⟨hSave, hSaveSteps⟩ :=
    quotientSaveFactor_evalsTo_from_global_state
      M S state factorBits h.factorOutput

  have hS₁Width :
      S₁ (quotientStack M quotientDividendWidthIndex) =
        List.replicate w true := by
    refine
      (quotientSaveFactorRunStacks_preserves M S factorBits
        (quotientStack M quotientDividendWidthIndex)
        (by intro heq; cases heq)
        (quotientStack_ne_factorAccumulator M quotientDividendWidthIndex)
        (quotientSourceStack_ne M quotientDividendWidthIndex
          quotientFactorQIndex (by decide))
        (quotientSourceStack_ne M quotientDividendWidthIndex
          quotientFactorCountIndex (by decide))).trans ?_
    simpa [w] using h.width

  have hS₁Count :
      S₁ (quotientStack M quotientFactorCountIndex) =
        List.replicate e true := by
    have hcount :=
      quotientSaveFactorRunStacks_count M S factorBits
    rw [h.factorCountEmpty, List.append_nil] at hcount
    first
      | exact hcount
      | simpa [S₁, e, quotientFactorCountWord] using hcount

  have hS₁Stash :
      S₁ (quotientAlignStashStack M) = [] :=
    (quotientSaveFactorRunStacks_preserves M S factorBits
      (quotientAlignStashStack M)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M quotientAlignStashIndex)
      (quotientSourceStack_ne M quotientAlignStashIndex
        quotientFactorQIndex (by decide))
      (quotientSourceStack_ne M quotientAlignStashIndex
        quotientFactorCountIndex (by decide))).trans h.stashEmpty

  have hS₁Q :
      S₁ (quotientStack M quotientFactorQIndex) = factorBits.reverse := by
    have hq := quotientSaveFactorRunStacks_q M S factorBits
    rw [h.factorBufferEmpty, List.append_nil] at hq
    exact hq

  have hAlignWidth :
      S₁ (quotientAlignWidthStack M) = List.replicate w true := by
    simpa [quotientAlignWidthStack, quotientDividendWidthIndex] using hS₁Width

  have hAlignCount :
      S₁ (quotientAlignCountStack M) = List.replicate e true := by
    simpa [quotientAlignCountStack, quotientFactorCountIndex] using hS₁Count

  obtain ⟨hAlign, hAlignSteps⟩ :=
    quotientAlignDivisor_evalsTo M S₁ none w e he
      hAlignWidth hAlignCount

  have hS₂Stash :
      S₂ (quotientAlignStashStack M) = List.replicate w true := by
    have hstash := quotientAlignRunStacks_stash M S₁ w e he
    rw [hS₁Stash, List.append_nil] at hstash
    exact hstash

  obtain ⟨hRestore, hRestoreSteps⟩ :=
    quotientRestoreWidth_evalsTo M S₂ none w hS₂Stash

  have hS₂Q :
      S₂ (quotientStack M quotientFactorQIndex) = factorBits.reverse :=
    (quotientAlignRunStacks_preserves M S₁ w e
      (quotientStack M quotientFactorQIndex)
      (quotientSourceStack_ne M quotientFactorQIndex quotientAlignWidthIndex
        (by decide))
      (quotientSourceStack_ne M quotientFactorQIndex quotientAlignCountIndex
        (by decide))
      (quotientSourceStack_ne M quotientFactorQIndex quotientAlignDivisorIndex
        (by decide))
      (quotientSourceStack_ne M quotientFactorQIndex quotientAlignStashIndex
        (by decide))).trans hS₁Q

  have hS₃Q :
      S₃ (quotientTransferQStack M) = factorBits.reverse := by
    have hq :=
      quotientRestoreWidthRunStacks_preserves M S₂ w
        (quotientStack M quotientFactorQIndex)
        (quotientSourceStack_ne M quotientFactorQIndex
          quotientAlignStashIndex (by decide))
        (quotientSourceStack_ne M quotientFactorQIndex
          quotientAlignWidthIndex (by decide))
    simpa [S₃, quotientTransferQStack, quotientFactorQIndex] using
      hq.trans hS₂Q

  obtain ⟨hTransfer, hTransferSteps⟩ :=
    quotientTransferDivisor_evalsTo M S₃ none factorBits.reverse hS₃Q

  let h12 := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    _ _ _ hSave hAlign
  let h123 := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    _ _ _ h12 hRestore
  let hSetupRaw := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    _ _ _ h123 hTransfer

  have hSetupSteps :
      hSetupRaw.steps =
        2 * factorBits.length + 2 * (cofactorBits.length + 1) + 4 := by
    change hTransfer.steps + (hRestore.steps + (hAlign.steps + hSave.steps)) = _
    rw [hTransferSteps, hRestoreSteps, hAlignSteps, hSaveSteps]
    dsimp [w, e]
    rw [List.length_reverse]
    omega

  have hView :
      quotientLiftStacksOver M S₄
        (quotientStackView (quotientControllerSourceStackView M S₄)) = S₄ :=
    quotientControllerSourceStackView_lift M S₄

  have hRoot :
      ({ l := some (Sum.inr
          (quotientProgramNodeLabel (progNodeEntry binaryQuotientProgram)))
         var := quotientEmbedState M none
         stk := S₄ } :
        Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) =
      quotientLiftCfgOver M quotientControllerDivisionReturnLabel S₄
        (quotientConfig binaryQuotientProgram
          (some (progNodeEntry binaryQuotientProgram)) none
          (quotientControllerSourceStackView M S₄)) := by
    simp [quotientLiftCfgOver, quotientConfig, hView]

  have hSetup :
      StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel S₄
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) none
            (quotientControllerSourceStackView M S₄))) := by
    rw [← hRoot]
    exact hSetupRaw

  simpa [w, e, S₁, S₂, S₃, S₄, quotientSetupAtDivision] using
    (show
      (∃ hRun : StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel
          (quotientSetupAtDivision M S factorBits (cofactorBits.length + 1))
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) none
            (quotientControllerSourceStackView M
              (quotientSetupAtDivision M S factorBits
                (cofactorBits.length + 1)))))),
        hRun.steps =
          2 * factorBits.length + 2 * (cofactorBits.length + 1) + 4)
      from ⟨hSetup, hSetupSteps⟩)

/-- Time the factor-save/alignment/restore/transfer setup and the complete
compiled quotient call, starting at the actual minFac-return control state.
The setup cost is exactly 2e+2w+4; the compiler adds its syntax-tree
majorant for restoring division. -/
theorem quotientSetupAndDivision_evalsInTime
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (cofactorBits factorBits : List Bool)
    (h : HighBandBinaryQuotientSetupStart M cofactorBits factorBits S) :
    ∃ finalState : Option Bool,
      Nonempty (StateTransition.EvalsToInTime
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel
          (quotientSetupAtDivision M S factorBits (cofactorBits.length + 1))
          (quotientConfig binaryQuotientProgram none finalState
            (Prog.exec binaryQuotientProgram
              (quotientControllerSourceStackView M
                (quotientSetupAtDivision M S factorBits
                  (cofactorBits.length + 1)))))))
        ((2 * factorBits.length +
            2 * (cofactorBits.length + 1) + 4) +
          progNodeCount binaryQuotientProgram *
            ((false :: cofactorBits.reverse).length *
              (14 * (cofactorBits.length + 1) + 21) +
              7 * (cofactorBits.length + 1) + 8))) := by
  classical
  let w := cofactorBits.length + 1
  let divisor := highBandBinaryValueLSB factorBits
  let marks := List.replicate w true
  let dividend := false :: cofactorBits.reverse
  let S₄ := quotientSetupAtDivision M S factorBits w
  let source := quotientControllerSourceStackView M S₄

  obtain ⟨hSetup, hSetupSteps⟩ :=
    quotientSetupAtDivision_evalsTo_quotientRoot M S state
      cofactorBits factorBits h

  have hInput :=
    quotientSetupAtDivision_sourceInput M S cofactorBits factorBits h

  obtain ⟨finalState, hQuotientNonempty⟩ :=
    binaryQuotientTM2Program_evalsInTime_in_wrapper_over
      M S₄ none w divisor marks dividend source hInput
  obtain ⟨hQuotientTime⟩ := hQuotientNonempty

  let hQuotientRun :
      StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel S₄
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) none source))
        (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel S₄
          (quotientConfig binaryQuotientProgram none finalState
            (Prog.exec binaryQuotientProgram source)))) :=
    ⟨hQuotientTime.steps, hQuotientTime.evals_in_steps⟩

  let hAll := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr quotientControllerMinFacReturnLabel)
      var := state
      stk := S }
    (quotientLiftCfgOver M quotientControllerDivisionReturnLabel S₄
      (quotientConfig binaryQuotientProgram
        (some (progNodeEntry binaryQuotientProgram)) none source))
    (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel S₄
      (quotientConfig binaryQuotientProgram none finalState
        (Prog.exec binaryQuotientProgram source))))
    hSetup hQuotientRun

  have hSetupCost :
      hSetup.steps =
        2 * factorBits.length + 2 * (cofactorBits.length + 1) + 4 :=
    hSetupSteps

  have hAllBound :
      hAll.steps ≤
        (2 * factorBits.length + 2 * (cofactorBits.length + 1) + 4) +
          progNodeCount binaryQuotientProgram *
            (dividend.length * (14 * w + 21) + 7 * w + 8) := by
    change hQuotientRun.steps + hSetup.steps ≤ _
    have hQuotientSteps :
        hQuotientRun.steps = hQuotientTime.steps := rfl
    rw [hQuotientSteps, hSetupCost]
    exact Nat.add_le_add_left hQuotientTime.steps_le_m _

  refine ⟨finalState, ?_⟩
  have hBoundEq :
      (2 * factorBits.length + 2 * (cofactorBits.length + 1) + 4) +
          progNodeCount binaryQuotientProgram *
            (dividend.length * (14 * w + 21) + 7 * w + 8) =
        (2 * factorBits.length + 2 * (cofactorBits.length + 1) + 4) +
          progNodeCount binaryQuotientProgram *
            ((false :: cofactorBits.reverse).length *
              (14 * (cofactorBits.length + 1) + 21) +
              7 * (cofactorBits.length + 1) + 8) := by
    simp [dividend, w]
  refine ⟨⟨hAll.steps, hAll.evals_in_steps⟩, ?_⟩
  rw [hBoundEq] at hAllBound
  exact hAllBound

end HighBandBinaryQuotientTM2FactorRoundTime
end ThreeTen
end DirichletDivisor
