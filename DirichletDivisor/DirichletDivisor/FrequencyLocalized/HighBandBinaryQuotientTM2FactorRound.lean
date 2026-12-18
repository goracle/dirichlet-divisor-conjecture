module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2SetupSourceInput

@[expose] public section

/-!
# A complete minFac-return to quotient-dispatch factor round

The four controller setup loops are now composed as actual TM2 reachability
traces, not merely as recursive stack snapshots.  Their endpoint is identified
with the source quotient configuration over the live wrapper stacks, so the
arithmetic quotient theorem can be applied without replacing the controller
state by a synthetic input.

The theorem starts at the minFac-return boundary described by
`HighBandBinaryQuotientSetupStart`.  Deriving that boundary from an actual
minFac run, proving the global factor/cofactor invariant, and charging the
combined transitions are deliberately separate obligations.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2FactorRound

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2SetupSourceInput
open HighBandBinaryQuotientTM2PostDivisionArithmetic
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2PostDivision
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2Compiler

/-- Installing the source-stack view over the same live wrapper stack family
is the identity after restricting its natural-number indices to the finite
quotient stack range.  This is the bridge that lets the quotient trace run
over the real factor accumulator and controller buffers. -/
theorem quotientControllerSourceStackView_lift
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientLiftStacksOver M S
      (quotientStackView (quotientControllerSourceStackView M S)) = S := by
  funext k
  cases k with
  | inl k =>
      rfl
  | inr k =>
      cases k with
      | inl phase =>
          rfl
      | inr i =>
          have hsource :
              quotientStackView (quotientControllerSourceStackView M S) i =
                S (quotientStack M i) := by
            simpa [quotientStackView] using
              quotientControllerSourceStackView_apply M S i
          simpa [quotientLiftStacksOver, quotientStack] using hsource

/-- The factor-save statement ignores its incoming global control state:
its first pop replaces that state with the quotient-local bit state. This
generalized trace theorem therefore starts directly from the actual minFac
return state \`Sum.inl M.machine.tm.initialState\`, rather than assuming the
quotient subroutine has already initialized its local state. -/
theorem quotientSaveFactor_reaches_from_global_state
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (bits : List Bool)
    (hOutput :
      S (quotientFactorOutputStack M) =
        quotientFactorOutputWord M bits) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientControllerMinFacReturnLabel)
        var := state
        stk := S }
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M none
        stk := quotientSaveFactorRunStacks M S bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S state with
  | nil =>
      have hOutput' :
          S (quotientFactorOutputStack M) = [] := by
        simpa [quotientFactorOutputWord] using hOutput
      have hStep :=
        quotientSaveFactorStmt_empty_step M S none hOutput'
      have hStep' :
          Turing.TM2.stepAux (quotientSaveFactorStmt M) state S =
            { l := some (Sum.inr quotientAlignDivisorLabel)
              var := quotientEmbedState M none
              stk := quotientSaveFactorRunStacks M S [] } := by
        simpa [quotientSaveFactorStmt, Turing.TM2.stepAux,
          quotientSaveFactorRunStacks] using hStep
      have hedge :
          ({ l := some (Sum.inr quotientAlignDivisorLabel)
             var := quotientEmbedState M none
             stk := quotientSaveFactorRunStacks M S [] } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientControllerMinFacReturnLabel)
              var := state
              stk := S } := by
        change
          ({ l := some (Sum.inr quotientAlignDivisorLabel)
             var := quotientEmbedState M none
             stk := quotientSaveFactorRunStacks M S [] } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientControllerMinFacReturnLabel))
            state S)
        have hprog : highBandMinFacQuotientProgram M
            (Sum.inr quotientControllerMinFacReturnLabel) = quotientSaveFactorStmt M :=
          highBandMinFacQuotientProgram_controller_factorSave M
        rw [hprog, hStep']
        rfl
      exact Relation.ReflTransGen.single hedge
  | cons bit bits ih =>
      let S' := quotientSaveFactorPushStacks M S bit bits
      have hOutput' :
          S' (quotientFactorOutputStack M) =
            quotientFactorOutputWord M bits := by
        simpa [S'] using
          quotientSaveFactorPushStacks_output M S bit bits
      have hStep :=
        quotientSaveFactorStmt_present_step M S none bit bits hOutput
      have hStep' :
          Turing.TM2.stepAux (quotientSaveFactorStmt M) state S =
            { l := some (Sum.inr quotientControllerMinFacReturnLabel)
              var := quotientEmbedState M (some bit)
              stk := S' } := by
        simpa [quotientSaveFactorStmt, Turing.TM2.stepAux, S'] using hStep
      have hedge :
          ({ l := some (Sum.inr quotientControllerMinFacReturnLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientControllerMinFacReturnLabel)
              var := state
              stk := S } := by
        change
          ({ l := some (Sum.inr quotientControllerMinFacReturnLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientControllerMinFacReturnLabel))
            state S)
        have hprog : highBandMinFacQuotientProgram M
            (Sum.inr quotientControllerMinFacReturnLabel) = quotientSaveFactorStmt M :=
          highBandMinFacQuotientProgram_controller_factorSave M
        rw [hprog, hStep']
        rfl
      have hrest := ih S' (quotientEmbedState M (some bit)) hOutput'
      exact Relation.ReflTransGen.head hedge hrest

/-- Execute factor-save, divisor alignment, width restoration, and divisor
transfer in the combined finite table.  The endpoint is the actual quotient
syntax-tree root, with the source-stack view satisfying
`HighBandBinaryQuotientInput` by the companion snapshot theorem. -/
theorem quotientSetupAtDivision_reaches_quotientRoot
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (cofactorBits factorBits : List Bool)
    (h : HighBandBinaryQuotientSetupStart M cofactorBits factorBits S) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientControllerMinFacReturnLabel)
        var := state
        stk := S }
      (quotientLiftCfgOver M quotientControllerDivisionReturnLabel
        (quotientSetupAtDivision M S factorBits (cofactorBits.length + 1))
        (quotientConfig binaryQuotientProgram
          (some (progNodeEntry binaryQuotientProgram)) none
          (quotientControllerSourceStackView M
            (quotientSetupAtDivision M S factorBits (cofactorBits.length + 1))))) := by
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

  have hSave :=
    quotientSaveFactor_reaches_from_global_state M S state factorBits h.factorOutput

  have hS₁Width :
      S₁ (quotientStack M quotientDividendWidthIndex) =
        List.replicate w true := by
    refine
      (quotientSaveFactorRunStacks_preserves M S factorBits
        (quotientStack M quotientDividendWidthIndex)
        (by intro heq; cases heq)
        (quotientStack_ne_factorAccumulator M quotientDividendWidthIndex)
        (quotientSourceStack_ne M quotientDividendWidthIndex quotientFactorQIndex
          (by decide))
        (quotientSourceStack_ne M quotientDividendWidthIndex quotientFactorCountIndex
          (by decide))).trans ?_
    simpa [w] using h.width

  have hS₁Count :
      S₁ (quotientStack M quotientFactorCountIndex) =
        List.replicate e true := by
    have hcount := quotientSaveFactorRunStacks_count M S factorBits
    rw [h.factorCountEmpty, List.append_nil] at hcount
    first
      | exact hcount
      | simpa [S₁, e, quotientFactorCountWord] using hcount

  have hAlignWidth :
      S₁ (quotientAlignWidthStack M) = List.replicate w true := by
    simpa [quotientAlignWidthStack, quotientDividendWidthIndex] using hS₁Width

  have hAlignCount :
      S₁ (quotientAlignCountStack M) = List.replicate e true := by
    simpa [quotientAlignCountStack, quotientFactorCountIndex] using hS₁Count

  have hS₁Stash :
      S₁ (quotientAlignStashStack M) = [] :=
    (quotientSaveFactorRunStacks_preserves M S factorBits
      (quotientAlignStashStack M)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M quotientAlignStashIndex)
      (quotientSourceStack_ne M quotientAlignStashIndex quotientFactorQIndex
        (by decide))
      (quotientSourceStack_ne M quotientAlignStashIndex quotientFactorCountIndex
        (by decide))).trans h.stashEmpty

  have hAlign :=
    quotientAlignDivisor_reaches M S₁ none w e he hAlignWidth hAlignCount

  have hS₂Stash :
      S₂ (quotientAlignStashStack M) = List.replicate w true := by
    have hstash := quotientAlignRunStacks_stash M S₁ w e he
    rw [hS₁Stash, List.append_nil] at hstash
    exact hstash

  have hRestore :=
    quotientRestoreWidth_reaches M S₂ none w hS₂Stash

  have hS₁Q :
      S₁ (quotientStack M quotientFactorQIndex) = factorBits.reverse := by
    have hq := quotientSaveFactorRunStacks_q M S factorBits
    rw [h.factorBufferEmpty, List.append_nil] at hq
    exact hq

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
        (quotientSourceStack_ne M quotientFactorQIndex quotientAlignStashIndex
          (by decide))
        (quotientSourceStack_ne M quotientFactorQIndex quotientAlignWidthIndex
          (by decide))
    simpa [S₃, quotientTransferQStack, quotientFactorQIndex] using hq.trans hS₂Q

  have hTransfer :=
    quotientTransferDivisor_factor_reaches M S₃ none factorBits hS₃Q

  have hTrace :
      Turing.TM2.Reaches
        (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        { l := some (Sum.inr
            (quotientProgramNodeLabel (progNodeEntry binaryQuotientProgram)))
          var := quotientEmbedState M none
          stk := S₄ } :=
    hSave.trans (hAlign.trans (hRestore.trans hTransfer))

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

  have hTrace' :
      Turing.TM2.Reaches
        (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel S₄
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) none
            (quotientControllerSourceStackView M S₄)) ) := by
    rw [← hRoot]
    exact hTrace

  simpa [S₄, S₃, S₂, S₁, quotientSetupAtDivision] using hTrace'

/-- One complete factor round, from the minFac-return boundary through the
actual quotient TM2 run and the arithmetic output dispatcher.  The three
possible endpoints are: halt when the quotient is one, or the even/odd
persistent-restart ports when the quotient is greater than one.

The factor is required to divide the cofactor, and the quotient is required
to be positive.  The exact quotient encoding and all branch stack contents
are retained in the conclusion. -/
theorem quotientFactorRound_reaches_postdivision_of_dvd
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (cofactorBits factorBits : List Bool)
    (hStart : HighBandBinaryQuotientSetupStart M cofactorBits factorBits S)
    (hdiv :
      highBandBinaryValueLSB factorBits ∣
        highBandBinaryValueLSB cofactorBits)
    (hquotientPos :
      0 < highBandBinaryValueLSB cofactorBits /
        highBandBinaryValueLSB factorBits) :
    (∃ final : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        final
      ∧ final.l = none)
    ∨ (∃ tail : List Bool,
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientEvenNonterminalDispatchStacks M
              (quotientResultWrapperStacks M
                (quotientSetupAtDivision M S factorBits
                  (cofactorBits.length + 1))
                (quotientControllerSourceStackView M
                  (quotientSetupAtDivision M S factorBits
                    (cofactorBits.length + 1))))
            tail) tail [false] })
    ∨ (∃ bit : Bool, ∃ tail : List Bool,
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := state
          stk := S }
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientOddAfterSecondScratchPush M
              (quotientResultWrapperStacks M
                (quotientSetupAtDivision M S factorBits
                  (cofactorBits.length + 1))
                (quotientControllerSourceStackView M
                  (quotientSetupAtDivision M S factorBits
                    (cofactorBits.length + 1))))
              bit tail)
            tail [bit, true] }) := by
  classical
  let w := cofactorBits.length + 1
  let d := highBandBinaryValueLSB factorBits
  let bits := false :: cofactorBits.reverse
  let marks := List.replicate w true
  let S₄ := quotientSetupAtDivision M S factorBits w
  let source := quotientControllerSourceStackView M S₄

  have hSetup :=
    quotientSetupAtDivision_reaches_quotientRoot
      M S state cofactorBits factorBits hStart

  have hInput :=
    quotientSetupAtDivision_sourceInput
      M S cofactorBits factorBits hStart

  have hNext :=
    quotientSetupAtDivision_nextInput
      M S factorBits w hStart.nextInputEmpty

  have hdiv' : d ∣ highBandBinaryValueFrom 0 bits := by
    simpa [d, bits] using
      highBandBinaryPreparedWords_dvd cofactorBits factorBits hdiv

  have hquotientPos' :
      0 < highBandBinaryValueFrom 0 bits / d := by
    simpa [d, bits, highBandBinaryValueFrom_preparedDividend] using
      hquotientPos

  have hPost :=
    binaryQuotientTM2Program_reaches_postdivision_of_dvd
      M S₄ none w d marks bits source hInput hdiv' hquotientPos' hNext

  rcases hPost with hterminal | heven | hodd
  · rcases hterminal with ⟨final, hrun, hhalt⟩
    exact Or.inl ⟨final, hSetup.trans hrun, hhalt⟩
  · rcases heven with ⟨tail, hrun⟩
    exact Or.inr (Or.inl ⟨tail, hSetup.trans hrun⟩)
  · rcases hodd with ⟨bit, tail, hrun⟩
    exact Or.inr (Or.inr ⟨bit, tail, hSetup.trans hrun⟩)

end HighBandBinaryQuotientTM2FactorRound
end ThreeTen
end DirichletDivisor
