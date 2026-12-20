module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerFactorSaveRun
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerDividendRun
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTransferDivisorTrace
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerRestartRun
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerStackClearRun
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerRestoreWidthTrace
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerAlignTrace
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2CompileTime

@[expose] public section

/-!
# Exact transition counts for one-symbol controller loops

The combined wrapper is built from finite-control TM2 statements.  Each
controller iteration consumes one stack symbol in one TM2 transition; the
empty-stack branch consumes one final transition.  This generic lemma turns
that explicit loop shape into an exact EvalsTo witness.

The first applications cover the minFac factor-capture loop, dividend
preparation, and transfer of the saved factor into the quotient divisor
stack.  Each is counted in the actual combined finite table.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerTime

open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2CompileTime

/-- A single concrete transition is an EvalsTo witness with one step. -/
private def evalsTo_of_step
    {σ : Type*} (step : σ → Option σ) (a b : σ)
    (h : step a = some b) :
    StateTransition.EvalsTo step a (some b) := by
  refine ⟨1, ?_⟩
  first
    | exact h
    | simpa [Function.iterate_one, flip, Option.bind] using h

/-- Generic timing theorem for a loop that consumes one Boolean symbol at
each iteration and takes one final transition at exhaustion.  The invariant
records that the input stack still contains exactly the unconsumed suffix.
-/
theorem listLoop_evalsTo
    {S C : Type*}
    (step : C → Option C)
    (active : S → Option Bool → List Bool → C)
    (finish : S → C)
    (pushState : S → Bool → List Bool → S)
    (runState : S → List Bool → S)
    (Inv : S → List Bool → Prop)
    (hDone : ∀ s state, Inv s [] →
      step (active s state []) = some (finish (runState s [])))
    (hCons : ∀ s state bit bits, Inv s (bit :: bits) →
      step (active s state (bit :: bits)) =
          some (active (pushState s bit bits) (some bit) bits)
        ∧ Inv (pushState s bit bits) bits)
    (hRun : ∀ s bit bits,
      runState s (bit :: bits) = runState (pushState s bit bits) bits) :
    ∀ s state bits, Inv s bits →
      ∃ hRun : StateTransition.EvalsTo step
        (active s state bits) (some (finish (runState s bits))),
        hRun.steps = bits.length + 1 := by
  intro s state bits
  induction bits generalizing s state with
  | nil =>
      intro hInv
      exact ⟨evalsTo_of_step step _ _ (hDone s state hInv), rfl⟩
  | cons bit bits ih =>
      intro hInv
      obtain ⟨hHeadEq, hInv'⟩ := hCons s state bit bits hInv
      let hHead := evalsTo_of_step step _ _ hHeadEq
      obtain ⟨hTail, hTailSteps⟩ :=
        ih (pushState s bit bits) (some bit) hInv'
      rw [hRun s bit bits]
      refine ⟨StateTransition.EvalsTo.trans step
        (active s state (bit :: bits))
        (active (pushState s bit bits) (some bit) bits)
        (some (finish (runState (pushState s bit bits) bits)))
        hHead hTail, ?_⟩
      change hTail.steps + 1 = (bit :: bits).length + 1
      rw [hTailSteps]
      simp

/-- The combined table takes one transition for every saved minFac output
bit and one final transition to write the factor delimiter and enter
divisor alignment. -/
theorem quotientSaveFactor_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (bits : List Bool)
    (hOutput :
      S (quotientFactorOutputStack M) =
        quotientFactorOutputWord M bits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientControllerMinFacReturnLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := some (Sum.inr quotientAlignDivisorLabel)
          var := quotientEmbedState M none
          stk := quotientSaveFactorRunStacks M S bits }),
      hRun.steps = bits.length + 1 := by
  let active : QuotientControllerGadgetStacks M →
      Option Bool → List Bool →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S state _ =>
      { l := some (Sum.inr quotientControllerMinFacReturnLabel)
        var := quotientEmbedState M state
        stk := S }
  let finish : QuotientControllerGadgetStacks M →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S =>
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M none
        stk := S }
  let pushState := quotientSaveFactorPushStacks M
  let runState := quotientSaveFactorRunStacks M
  let Inv : QuotientControllerGadgetStacks M → List Bool → Prop := fun S bits =>
    S (quotientFactorOutputStack M) = quotientFactorOutputWord M bits
  have hDone : ∀ S state, Inv S [] →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state []) =
        some (finish (runState S [])) := by
    intro S state hInv
    have hOutput' : S (quotientFactorOutputStack M) = [] := by
      simpa [Inv, quotientFactorOutputWord] using hInv
    have hAux := quotientSaveFactorStmt_empty_step M S state hOutput'
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientControllerMinFacReturnLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientAlignDivisorLabel)
            var := quotientEmbedState M none
            stk := quotientSaveFactorDoneStacks M S } := by
      first
        | exact hAux
        | simpa using hAux
        | (simp only [highBandMinFacQuotientProgram]; exact hAux)
    show Turing.TM2.step (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel),
          var := quotientEmbedState M state, stk := S } =
        some (finish (runState S []))
    simp [Turing.TM2.step, hTable, finish, runState, quotientSaveFactorRunStacks]
  have hCons : ∀ S state bit bits, Inv S (bit :: bits) →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state (bit :: bits)) =
          some (active (pushState S bit bits) (some bit) bits)
        ∧ Inv (pushState S bit bits) bits := by
    intro S state bit bits hInv
    have hAux := quotientSaveFactorStmt_present_step M S state bit bits hInv
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientControllerMinFacReturnLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientControllerMinFacReturnLabel)
            var := quotientEmbedState M (some bit)
            stk := quotientSaveFactorPushStacks M S bit bits } := by
      first
        | exact hAux
        | simpa using hAux
        | (simp only [highBandMinFacQuotientProgram]; exact hAux)
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state (bit :: bits)) =
            some (active (pushState S bit bits) (some bit) bits) := by
      simpa [active, Turing.TM2.step] using congrArg some hTable
    have hInv' : Inv (pushState S bit bits) bits := by
      exact quotientSaveFactorPushStacks_output M S bit bits
    exact ⟨hStep, hInv'⟩
  have hRun : ∀ S bit bits,
      runState S (bit :: bits) = runState (pushState S bit bits) bits := by
    intro S bit bits
    rfl
  obtain ⟨hRun, hSteps⟩ :=
    listLoop_evalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      active finish pushState runState Inv hDone hCons hRun
      S state bits hOutput
  exact ⟨hRun, hSteps⟩

/-- Transfer of the saved factor bits into the quotient divisor stack takes
one TM2 transition per factor bit plus the final transition into the quotient
syntax-tree root. -/
theorem quotientTransferDivisor_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (word : List Bool)
    (hQ : S (quotientTransferQStack M) = word) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientTransferDivisorLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := some (Sum.inr
            (quotientProgramNodeLabel (progNodeEntry binaryQuotientProgram)))
          var := quotientEmbedState M none
          stk := quotientTransferDivisorRunStacks M S word }),
      hRun.steps = word.length + 1 := by
  let active : QuotientControllerGadgetStacks M →
      Option Bool → List Bool →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S state _ =>
      { l := some (Sum.inr quotientTransferDivisorLabel)
        var := quotientEmbedState M state
        stk := S }
  let finish : QuotientControllerGadgetStacks M →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S =>
      { l := some (Sum.inr
          (quotientProgramNodeLabel (progNodeEntry binaryQuotientProgram)))
        var := quotientEmbedState M none
        stk := S }
  let pushState := quotientTransferDivisorPushStacks M
  let runState := quotientTransferDivisorRunStacks M
  let Inv : QuotientControllerGadgetStacks M → List Bool → Prop :=
    fun S bits => S (quotientTransferQStack M) = bits
  have hDone : ∀ S state, Inv S [] →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state []) =
        some (finish (runState S [])) := by
    intro S state hInv
    have hAux := quotientTransferDivisorStmt_empty_step M S state hInv
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M (Sum.inr quotientTransferDivisorLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inr
              (quotientProgramNodeLabel (progNodeEntry binaryQuotientProgram)))
            var := quotientEmbedState M none
            stk := quotientTransferDivisorDoneStacks M S } := by
      change Turing.TM2.stepAux (quotientTransferDivisorStmt M)
        (quotientEmbedState M state) S = _
      exact hAux
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state []) = some (finish (runState S [])) := by
      simpa [active, finish, runState, quotientTransferDivisorRunStacks,
        Turing.TM2.step] using congrArg some hTable
    exact hStep
  have hCons : ∀ S state bit bits, Inv S (bit :: bits) →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state (bit :: bits)) =
          some (active (pushState S bit bits) (some bit) bits)
        ∧ Inv (pushState S bit bits) bits := by
    intro S state bit bits hInv
    have hAux := quotientTransferDivisorStmt_present_step M S state bit bits hInv
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M (Sum.inr quotientTransferDivisorLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientTransferDivisorLabel)
            var := quotientEmbedState M (some bit)
            stk := quotientTransferDivisorPushStacks M S bit bits } := by
      change Turing.TM2.stepAux (quotientTransferDivisorStmt M)
        (quotientEmbedState M state) S = _
      exact hAux
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state (bit :: bits)) =
            some (active (pushState S bit bits) (some bit) bits) := by
      simpa [active, Turing.TM2.step] using congrArg some hTable
    have hInv' : Inv (pushState S bit bits) bits := by
      exact quotientTransferDivisorPushStacks_q M S bit bits
    exact ⟨hStep, hInv'⟩
  have hRun : ∀ S bit bits,
      runState S (bit :: bits) = runState (pushState S bit bits) bits := by
    intro S bit bits
    rfl
  obtain ⟨hRun, hSteps⟩ :=
    listLoop_evalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      active finish pushState runState Inv hDone hCons hRun
      S state word hQ
  exact ⟨hRun, hSteps⟩

/-- Dividend preparation over the persistent cofactor has exact transition
count equal to its bit length plus one final handoff into the minFac table. -/
theorem quotientPrepareDividend_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (bits : List Bool)
    (hCofactor :
      S (persistentCofactor M) = quotientCofactorWord M bits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareDividendLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := some (Sum.inl M.machine.tm.main)
          var := Sum.inl M.machine.tm.initialState
          stk := quotientPrepareDividendRunStacks M S bits }),
      hRun.steps = bits.length + 1 := by
  let active : QuotientControllerGadgetStacks M →
      Option Bool → List Bool →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S state _ =>
      { l := some (Sum.inr quotientPrepareDividendLabel)
        var := quotientEmbedState M state
        stk := S }
  let finish : QuotientControllerGadgetStacks M →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S =>
      { l := some (Sum.inl M.machine.tm.main)
        var := Sum.inl M.machine.tm.initialState
        stk := S }
  let pushState := quotientPrepareDividendPushStacks M
  let runState := quotientPrepareDividendRunStacks M
  let Inv : QuotientControllerGadgetStacks M → List Bool → Prop := fun S bits =>
    S (persistentCofactor M) = quotientCofactorWord M bits
  have hDone : ∀ S state, Inv S [] →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state []) =
        some (finish (runState S [])) := by
    intro S state hInv
    have hAux := quotientPrepareDividendStmt_empty_step M S state hInv
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M (Sum.inr quotientPrepareDividendLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inl M.machine.tm.main)
            var := Sum.inl M.machine.tm.initialState
            stk := quotientPrepareDividendRunStacks M S [] } := by
      change Turing.TM2.stepAux (quotientPrepareDividendStmt M)
        (quotientEmbedState M state) S = _
      exact hAux
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state []) = some (finish (runState S [])) := by
      simpa [active, finish, runState, Turing.TM2.step] using congrArg some hTable
    exact hStep
  have hCons : ∀ S state bit bits, Inv S (bit :: bits) →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state (bit :: bits)) =
          some (active (pushState S bit bits) (some bit) bits)
        ∧ Inv (pushState S bit bits) bits := by
    intro S state bit bits hInv
    have hAux := quotientPrepareDividendStmt_present_step M S state bit bits hInv
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M (Sum.inr quotientPrepareDividendLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientPrepareDividendLabel)
            var := quotientEmbedState M (some bit)
            stk := quotientPrepareDividendPushStacks M S bit bits } := by
      change Turing.TM2.stepAux (quotientPrepareDividendStmt M)
        (quotientEmbedState M state) S = _
      exact hAux
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state (bit :: bits)) =
            some (active (pushState S bit bits) (some bit) bits) := by
      simpa [active, Turing.TM2.step] using congrArg some hTable
    have hInv' : Inv (pushState S bit bits) bits := by
      exact quotientPrepareDividendPushStacks_cofactor M S bit bits
    exact ⟨hStep, hInv'⟩
  have hRun : ∀ S bit bits,
      runState S (bit :: bits) = runState (pushState S bit bits) bits := by
    intro S bit bits
    rfl
  obtain ⟨hRun, hSteps⟩ :=
    listLoop_evalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      active finish pushState runState Inv hDone hCons hRun
      S state bits hCofactor
  exact ⟨hRun, hSteps⟩



/-- The quotient-output stream loop copies each remaining bit into the
next-input buffer and scratch stack. It takes exactly one transition per
output bit plus the final empty-stack transition. -/
theorem quotientPrepareNextInputLoop_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (state : Option Bool) (bits : List Bool)
    (hOut : S (quotientStreamOutStack M) = bits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := some (Sum.inr quotientRestoreCofactorLabel)
          var := quotientEmbedState M none
          stk := quotientPrepareNextInputLoopRunStacks M S bits }),
      hRun.steps = bits.length + 1 := by
  let active : QuotientControllerStreamStacks M →
      Option Bool → List Bool →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S state _ =>
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M state
        stk := S }
  let finish : QuotientControllerStreamStacks M →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S =>
      { l := some (Sum.inr quotientRestoreCofactorLabel)
        var := quotientEmbedState M none
        stk := S }
  let pushState := quotientPrepareNextInputLoopPushStacks M
  let runState := quotientPrepareNextInputLoopRunStacks M
  let Inv : QuotientControllerStreamStacks M → List Bool → Prop :=
    fun S bits => S (quotientStreamOutStack M) = bits
  have hDone : ∀ S state, Inv S [] →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state []) =
        some (finish (runState S [])) := by
    intro S state hInv
    have hAux := quotientPrepareNextInputLoopStmt_empty_step M S hInv
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientPrepareNextInputLoopLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientRestoreCofactorLabel)
            var := quotientEmbedState M none
            stk := Function.update S (quotientStreamOutStack M) [] } := by
      rw [show highBandMinFacQuotientProgram M
        (Sum.inr quotientPrepareNextInputLoopLabel) =
          quotientPrepareNextInputLoopStmt M by rfl]
      cases state <;> simpa [quotientPrepareNextInputLoopStmt] using hAux
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state []) = some (finish (runState S [])) := by
      simpa [active, finish, runState, quotientPrepareNextInputLoopRunStacks,
        Turing.TM2.step] using congrArg some hTable
    exact hStep
  have hCons : ∀ S state bit bits, Inv S (bit :: bits) →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state (bit :: bits)) =
          some (active (pushState S bit bits) (some bit) bits)
        ∧ Inv (pushState S bit bits) bits := by
    intro S state bit bits hInv
    have hAux := quotientPrepareNextInputLoopStmt_present_step M S bit bits hInv
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientPrepareNextInputLoopLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
            var := quotientEmbedState M (some bit)
            stk := quotientPrepareNextInputLoopPushStacks M S bit bits } := by
      rw [show highBandMinFacQuotientProgram M
        (Sum.inr quotientPrepareNextInputLoopLabel) =
          quotientPrepareNextInputLoopStmt M by rfl]
      cases state <;> simpa [quotientPrepareNextInputLoopStmt] using hAux
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state (bit :: bits)) =
            some (active (pushState S bit bits) (some bit) bits) := by
      simpa [active, Turing.TM2.step] using congrArg some hTable
    exact ⟨hStep, quotientPrepareNextInputLoopPushStacks_out M S bit bits⟩
  have hRun : ∀ S bit bits,
      runState S (bit :: bits) = runState (pushState S bit bits) bits := by
    intro S bit bits
    rfl
  obtain ⟨hRun, hSteps⟩ :=
    listLoop_evalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      active finish pushState runState Inv hDone hCons hRun
      S state bits hOut
  exact ⟨hRun, hSteps⟩

/-- Restoring the persistent cofactor from its scratch copy has exactly one
TM2 transition per bit and one final transition into ordinary cleanup. -/
theorem quotientRestoreCofactor_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (state : Option Bool) (bits : List Bool)
    (hScratch : S (quotientRestoreScratchStack M) = bits) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientRestoreCofactorLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := some (Sum.inr quotientClearDividendLabel)
          var := quotientEmbedState M none
          stk := quotientRestoreCofactorRunStacks M S bits }),
      hRun.steps = bits.length + 1 := by
  let active : QuotientRestoreCofactorStacks M →
      Option Bool → List Bool →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S state _ =>
      { l := some (Sum.inr quotientRestoreCofactorLabel)
        var := quotientEmbedState M state
        stk := S }
  let finish : QuotientRestoreCofactorStacks M →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S =>
      { l := some (Sum.inr quotientClearDividendLabel)
        var := quotientEmbedState M none
        stk := S }
  let pushState := quotientRestoreCofactorPushStacks M
  let runState := quotientRestoreCofactorRunStacks M
  let Inv : QuotientRestoreCofactorStacks M → List Bool → Prop :=
    fun S bits => S (quotientRestoreScratchStack M) = bits
  have hDone : ∀ S state, Inv S [] →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state []) =
        some (finish (runState S [])) := by
    intro S state hInv
    have hAux := quotientRestoreCofactorStmt_empty_step M S hInv
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientRestoreCofactorLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientClearDividendLabel)
            var := quotientEmbedState M none
            stk := Function.update S (quotientRestoreScratchStack M) [] } := by
      rw [show highBandMinFacQuotientProgram M
        (Sum.inr quotientRestoreCofactorLabel) =
          quotientRestoreCofactorStmt M by rfl]
      cases state <;> simpa [quotientRestoreCofactorStmt] using hAux
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state []) = some (finish (runState S [])) := by
      simpa [active, finish, runState, quotientRestoreCofactorRunStacks,
        Turing.TM2.step] using congrArg some hTable
    exact hStep
  have hCons : ∀ S state bit bits, Inv S (bit :: bits) →
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (active S state (bit :: bits)) =
          some (active (pushState S bit bits) (some bit) bits)
        ∧ Inv (pushState S bit bits) bits := by
    intro S state bit bits hInv
    have hAux := quotientRestoreCofactorStmt_present_step M S bit bits hInv
    have hTable :
        Turing.TM2.stepAux
          (highBandMinFacQuotientProgram M
            (Sum.inr quotientRestoreCofactorLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inr quotientRestoreCofactorLabel)
            var := quotientEmbedState M (some bit)
            stk := quotientRestoreCofactorPushStacks M S bit bits } := by
      rw [show highBandMinFacQuotientProgram M
        (Sum.inr quotientRestoreCofactorLabel) =
          quotientRestoreCofactorStmt M by rfl]
      cases state <;> simpa [quotientRestoreCofactorStmt] using hAux
    have hStep :
        Turing.TM2.step (highBandMinFacQuotientProgram M)
          (active S state (bit :: bits)) =
            some (active (pushState S bit bits) (some bit) bits) := by
      simpa [active, Turing.TM2.step] using congrArg some hTable
    exact ⟨hStep, quotientRestoreCofactorPushStacks_scratch M S bit bits⟩
  have hRun : ∀ S bit bits,
      runState S (bit :: bits) = runState (pushState S bit bits) bits := by
    intro S bit bits
    rfl
  obtain ⟨hRun, hSteps⟩ :=
    listLoop_evalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      active finish pushState runState Inv hDone hCons hRun
      S state bits hScratch
  exact ⟨hRun, hSteps⟩

/-- Clear any selected quotient work stack in exactly its word length plus
one transitions, for any combined finite-machine table that dispatches the
loop label to the corresponding clearing statement. -/
theorem quotientClearStack_evalsTo
    (M : HighBandMinFacMachine)
    (P : QuotientLiftGlobalLabel M →
      Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M))
    (i : Fin nStacks)
    (loopLabel : QuotientLiftLabel)
    (nextLabel : QuotientLiftGlobalLabel M)
    (S : QuotientCleanupStacks M)
    (state : Option Bool) (bits : List Bool)
    (hStack : S (quotientStack M i) = bits)
    (hLoop : P (Sum.inr loopLabel) =
      quotientClearStackStmt M i loopLabel nextLabel) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step P)
      { l := some (Sum.inr loopLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := some nextLabel
          var := quotientEmbedState M none
          stk := Function.update S (quotientStack M i) [] }),
      hRun.steps = bits.length + 1 := by
  let active : QuotientCleanupStacks M →
      Option Bool → List Bool →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S state _ =>
      { l := some (Sum.inr loopLabel)
        var := quotientEmbedState M state
        stk := S }
  let finish : QuotientCleanupStacks M →
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
    fun S =>
      { l := some nextLabel
        var := quotientEmbedState M none
        stk := Function.update S (quotientStack M i) [] }
  let pushState := fun (S : QuotientCleanupStacks M) (_ : Bool) (bits : List Bool) =>
    quotientClearStackPopStacks M S i bits
  let runState := fun (S : QuotientCleanupStacks M) (_ : List Bool) =>
    Function.update S (quotientStack M i) []
  let Inv : QuotientCleanupStacks M → List Bool → Prop :=
    fun S bits => S (quotientStack M i) = bits
  have hSnap : ∀ (S : QuotientCleanupStacks M) (bits : List Bool),
      quotientClearStackPopStacks M S i bits =
        Function.update S (quotientStack M i) bits := by
    intro S bits
    classical
    unfold quotientClearStackPopStacks
    cases quotientLiftStackAlphabet M i
    rfl
  have hDone : ∀ S state, Inv S [] →
      Turing.TM2.step P (active S state []) =
        some (finish (runState S [])) := by
    intro S state hInv
    have hAux := quotientClearStackStmt_empty_step M S i loopLabel nextLabel hInv
    have hTable :
        Turing.TM2.stepAux (P (Sum.inr loopLabel))
          (quotientEmbedState M state) S =
          { l := some nextLabel
            var := quotientEmbedState M none
            stk := quotientClearStackPopStacks M S i [] } := by
      rw [hLoop]
      cases state <;> simpa [quotientClearStackStmt] using hAux
    have hStep :
        Turing.TM2.step P (active S state []) =
          some (finish (runState S [])) := by
      rw [hSnap] at hTable
      first
        | (change some (Turing.TM2.stepAux (P (Sum.inr loopLabel))
              (quotientEmbedState M state) S) = some (finish (runState S []))
           rw [hTable]
           refine congrArg some ?_
           change (_ : Turing.TM2.Cfg _ _ _) = _
           congr 1
           funext j
           by_cases hj : j = quotientStack M i
           · subst hj; simp [runState, Function.update]
           · simp [runState, Function.update, hj])
        | (simp only [active, finish, runState, Turing.TM2.step]
           rw [hTable]
           congr 2
           funext j
           by_cases hj : j = quotientStack M i
           · subst hj; simp [Function.update]
           · simp [Function.update, hj])
        | (simp [active, finish, runState, Turing.TM2.step]
           rw [hTable]
           congr 1
           funext j
           by_cases hj : j = quotientStack M i
           · subst hj; simp [Function.update]
           · simp [Function.update, hj])
        | simpa [active, finish, runState, Turing.TM2.step] using congrArg some hTable
    exact hStep
  have hCons : ∀ S state bit bits, Inv S (bit :: bits) →
      Turing.TM2.step P (active S state (bit :: bits)) =
        some (active (pushState S bit bits) (some bit) bits)
        ∧ Inv (pushState S bit bits) bits := by
    intro S state bit bits hInv
    have hAux :=
      quotientClearStackStmt_present_step M S i loopLabel nextLabel bit bits hInv
    have hTable :
        Turing.TM2.stepAux (P (Sum.inr loopLabel))
          (quotientEmbedState M state) S =
          { l := some (Sum.inr loopLabel)
            var := quotientEmbedState M (some bit)
            stk := quotientClearStackPopStacks M S i bits } := by
      rw [hLoop]
      cases state <;> simpa [quotientClearStackStmt] using hAux
    have hStep :
        Turing.TM2.step P (active S state (bit :: bits)) =
          some (active (pushState S bit bits) (some bit) bits) := by
      cases state <;> simpa [active, Turing.TM2.step] using congrArg some hTable
    have hInv' : Inv (pushState S bit bits) bits := by
      exact quotientClearStackPopStacks_at M S i bits
    exact ⟨hStep, hInv'⟩
  have hRun : ∀ S bit bits,
      runState S (bit :: bits) = runState (pushState S bit bits) bits := by
    intro S bit bits
    have hSnapshot :
        quotientClearStackPopStacks M S i bits =
          Function.update S (quotientStack M i) bits := by
      classical
      unfold quotientClearStackPopStacks
      cases quotientLiftStackAlphabet M i
      rfl
    change Function.update S (quotientStack M i) [] =
      Function.update
        (quotientClearStackPopStacks M S i bits)
        (quotientStack M i) []
    rw [hSnapshot]
    funext j
    by_cases hj : j = quotientStack M i
    · subst j
      simp [Function.update]
    · simp [Function.update, hj]
  obtain ⟨hRun, hSteps⟩ :=
    listLoop_evalsTo
      (Turing.TM2.step P) active finish pushState runState Inv
      hDone hCons hRun S state bits hStack
  have hU : (Function.update S (quotientStack M i) [] : QuotientCleanupStacks M) =
      Function.update (runState S bits) (quotientStack M i) [] := by
    funext j
    by_cases hj : j = quotientStack M i
    · subst hj; simp [runState, Function.update]
    · simp [runState, Function.update, hj]
  first
    | exact ⟨hRun, hSteps⟩
    | (rw [hU]; exact ⟨hRun, hSteps⟩)

/-- A genuine global-table step at the divisor-alignment label. -/
private theorem quotientAlignDivisor_step
    (M : HighBandMinFacMachine)
    (state : Option Bool)
    (S : QuotientControllerGadgetStacks M)
    (c : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M))
    (hStep : Turing.TM2.stepAux (quotientAlignDivisorStmt M)
      (quotientEmbedState M state) S = c) :
    Turing.TM2.step (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M state
        stk := S } = some c := by
  change some (Turing.TM2.stepAux
    (highBandMinFacQuotientProgram M (Sum.inr quotientAlignDivisorLabel))
    (quotientEmbedState M state) S) = some c
  rw [show highBandMinFacQuotientProgram M
    (Sum.inr quotientAlignDivisorLabel) = quotientAlignDivisorStmt M by rfl,
    hStep]

/-- Divisor alignment consumes exactly one transition per dividend-width
marker, plus one final transition into width restoration. Matched positions
consume a factor marker; remaining positions pad the divisor with zeroes. -/
theorem quotientAlignDivisor_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (w e : ℕ) (he : e ≤ w)
    (hWidth : S (quotientAlignWidthStack M) = List.replicate w true)
    (hCount : S (quotientAlignCountStack M) = List.replicate e true) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := some (Sum.inr quotientRestoreWidthLabel)
          var := quotientEmbedState M none
          stk := quotientAlignRunStacks M S w e }),
      hRun.steps = w + 1 := by
  induction w generalizing e S state with
  | zero =>
      have he0 : e = 0 := by omega
      subst e
      have hWidth0 : S (quotientAlignWidthStack M) = [] := by
        first | exact hWidth | simpa using hWidth
      have hCount0 : S (quotientAlignCountStack M) = [] := by
        first | exact hCount | simpa using hCount
      have hAux := quotientAlignDivisorStmt_done_step M S state hWidth0 hCount0
      have hStep := quotientAlignDivisor_step M state S _ hAux
      let hRun := evalsTo_of_step
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        _ _ hStep
      refine ⟨hRun, ?_⟩
      first | rfl | simp [quotientAlignRunStacks, quotientAlignRunStacksAux]
  | succ w ih =>
      cases e with
      | zero =>
          have hWidth' :
              S (quotientAlignWidthStack M) =
                true :: List.replicate w true := by
            first | exact hWidth | simpa using hWidth
          have hCount' : S (quotientAlignCountStack M) = [] := by
            first | exact hCount | simpa using hCount
          have hAux :=
            quotientAlignDivisorStmt_pad_step M S state
              (List.replicate w true) hWidth' hCount'
          have hStep := quotientAlignDivisor_step M state S _ hAux
          let S' := quotientAlignPadStacks M S (List.replicate w true)
          have hWidthNext :
              S' (quotientAlignWidthStack M) = List.replicate w true := by
            simpa [S'] using quotientAlignPadStacks_width M S _
          have hCountNext : S' (quotientAlignCountStack M) = [] := by
            simpa [S'] using quotientAlignPadStacks_count M S _
          obtain ⟨hTail, hTailSteps⟩ :=
            ih (e := 0) (S := S') (state := none) (by omega)
              hWidthNext hCountNext
          let hHead := evalsTo_of_step
            (Turing.TM2.step (highBandMinFacQuotientProgram M))
            _ _ hStep
          have hTrans := StateTransition.EvalsTo.trans
            (Turing.TM2.step (highBandMinFacQuotientProgram M))
            _ _ _ hHead hTail
          have hEq : quotientAlignRunStacks M S (w + 1) 0 =
              quotientAlignRunStacks M S' w 0 := by
            first | rfl | simp [S', quotientAlignRunStacks, quotientAlignRunStacksAux]
          rw [hEq]
          refine ⟨StateTransition.EvalsTo.trans _ _ _ _ hHead hTail, ?_⟩
          change hTail.steps + 1 = (w + 1) + 1
          rw [hTailSteps]
      | succ e =>
          have he' : e ≤ w := by omega
          have hWidth' :
              S (quotientAlignWidthStack M) =
                true :: List.replicate w true := by
            first | exact hWidth | simpa using hWidth
          have hCount' :
              S (quotientAlignCountStack M) =
                true :: List.replicate e true := by
            first | exact hCount | simpa using hCount
          have hAux :=
            quotientAlignDivisorStmt_matched_step M S state
              (List.replicate w true) (List.replicate e true)
              hWidth' hCount'
          have hStep := quotientAlignDivisor_step M state S _ hAux
          let S' := quotientAlignMatchedStacks M S
            (List.replicate w true) (List.replicate e true)
          have hWidthNext :
              S' (quotientAlignWidthStack M) = List.replicate w true := by
            simpa [S'] using quotientAlignMatchedStacks_width M S _ _
          have hCountNext :
              S' (quotientAlignCountStack M) = List.replicate e true := by
            simpa [S'] using quotientAlignMatchedStacks_count M S _ _
          obtain ⟨hTail, hTailSteps⟩ :=
            ih (e := e) (S := S') (state := some true) he'
              hWidthNext hCountNext
          let hHead := evalsTo_of_step
            (Turing.TM2.step (highBandMinFacQuotientProgram M))
            _ _ hStep
          have hTrans := StateTransition.EvalsTo.trans
            (Turing.TM2.step (highBandMinFacQuotientProgram M))
            _ _ _ hHead hTail
          have hEq : quotientAlignRunStacks M S (w + 1) (e + 1) =
              quotientAlignRunStacks M S' w e := by
            first | rfl | simp [S', quotientAlignRunStacks, quotientAlignRunStacksAux]
          rw [hEq]
          refine ⟨StateTransition.EvalsTo.trans _ _ _ _ hHead hTail, ?_⟩
          change hTail.steps + 1 = (w + 1) + 1
          rw [hTailSteps]

/-- A genuine global-table step at the width-restoration label. -/
private theorem quotientRestoreWidth_step
    (M : HighBandMinFacMachine)
    (state : Option Bool)
    (S : QuotientControllerGadgetStacks M)
    (c : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M))
    (hStep : Turing.TM2.stepAux (quotientRestoreWidthStmt M)
      (quotientEmbedState M state) S = c) :
    Turing.TM2.step (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientRestoreWidthLabel)
        var := quotientEmbedState M state
        stk := S } = some c := by
  change some (Turing.TM2.stepAux
    (highBandMinFacQuotientProgram M (Sum.inr quotientRestoreWidthLabel))
    (quotientEmbedState M state) S) = some c
  rw [show highBandMinFacQuotientProgram M
    (Sum.inr quotientRestoreWidthLabel) = quotientRestoreWidthStmt M by rfl,
    hStep]

/-- Restoring the width markers to sW takes exactly one transition per
marker and one final empty-stash transition into divisor transfer. -/
theorem quotientRestoreWidth_evalsTo
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (w : ℕ)
    (hStash :
      S (quotientAlignStashStack M) = List.replicate w true) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientRestoreWidthLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := some (Sum.inr quotientTransferDivisorLabel)
          var := quotientEmbedState M none
          stk := quotientRestoreWidthRunStacks M w S }),
      hRun.steps = w + 1 := by
  induction w generalizing S state with
  | zero =>
      have hEmpty : S (quotientAlignStashStack M) = [] := by
        first | exact hStash | simpa using hStash
      have hAux := quotientRestoreWidthStmt_empty_step M S state hEmpty
      have hStep := quotientRestoreWidth_step M state S _ hAux
      let hRun := evalsTo_of_step
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        _ _ hStep
      refine ⟨hRun, ?_⟩
      first | rfl | simp [quotientRestoreWidthRunStacks]
  | succ w ih =>
      have hHead :
          S (quotientAlignStashStack M) =
            true :: List.replicate w true := by
        first | exact hStash | simpa using hStash
      have hAux := quotientRestoreWidthStmt_present_step M S state
        (List.replicate w true) hHead
      have hStep := quotientRestoreWidth_step M state S _ hAux
      let S' := quotientRestoreWidthPushStacks M S (List.replicate w true)
      have hStash' :
          S' (quotientAlignStashStack M) = List.replicate w true := by
        simpa [S'] using quotientRestoreWidthPushStacks_stash M S _
      obtain ⟨hTail, hTailSteps⟩ :=
        ih (S := S') (state := some true) hStash'
      let hHeadRun := evalsTo_of_step
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        _ _ hStep
      have hTrans := StateTransition.EvalsTo.trans
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        _ _ _ hHeadRun hTail
      have hEq : quotientRestoreWidthRunStacks M (w + 1) S =
          quotientRestoreWidthRunStacks M w S' := by
        first | rfl | simp [S', quotientRestoreWidthRunStacks]
      rw [hEq]
      refine ⟨StateTransition.EvalsTo.trans _ _ _ _ hHeadRun hTail, ?_⟩
      change hTail.steps + 1 = (w + 1) + 1
      rw [hTailSteps]

end HighBandBinaryQuotientTM2ControllerTime
end ThreeTen
end DirichletDivisor
