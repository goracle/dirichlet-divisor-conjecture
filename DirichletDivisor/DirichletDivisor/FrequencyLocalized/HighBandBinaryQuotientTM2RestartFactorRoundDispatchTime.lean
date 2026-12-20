module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2RestartFactorRoundTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2PostDivisionArithmetic
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2DispatchTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2TerminalTime

@[expose] public section

/-!
# Timed restart factor-round plus actual quotient dispatch

The timed factor-round theorem exposes the exact setup contract at the
compiled quotient root. This module uses that same snapshot to derive the
canonical quotient output from the source arithmetic theorem, identify the
real post-division dispatcher configuration, and append the exact timed
terminal/even/odd branch.

The result is one timed combined-table execution from a clean nonterminal
restart port through division and the actual branch endpoint. The even and
odd endpoints are the next persistent restart port; the quotient-one endpoint
is the actual halt configuration.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2RestartFactorRoundDispatchTime

open Computability
open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2MinFacCall
open HighBandBinaryQuotientTM2RestartIteration
open HighBandBinaryQuotientTM2SetupSourceInput
open HighBandBinaryQuotientTM2PostDivision
open HighBandBinaryQuotientTM2PostDivisionArithmetic
open HighBandBinaryQuotientComposition
open HighBandBinaryQuotientTM2RestartFactorRoundTime
open HighBandBinaryQuotientTM2DispatchTime
open HighBandBinaryQuotientTM2TerminalTime

private theorem evalsTo_cast_end
    {C : Type*} {step : C → Option C} {a b b' : C}
    (h : StateTransition.EvalsTo step a (some b)) (hb : b = b') :
    ∃ h' : StateTransition.EvalsTo step a (some b'), h'.steps = h.steps := by
  subst hb
  exact ⟨h, rfl⟩

/-- A clean restart port executes the complete timed factor round, then
executes the real quotient-one / even / odd post-division branch.

The result contains one EvalsToInTime witness for the entire combined
finite-table execution. Its time allowance is the factor-round majorant plus
the exact number of additional branch transitions. In the terminal case the
endpoint is halt; in the nonterminal cases the endpoint is the persistent
restart port. -/
theorem quotientRestartFactorRoundAndDispatch_evalsInTime
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (q : ℕ) (loadBits : List Bool)
    (hQ : ∀ i : Fin nStacks, S (quotientStack M i) = [])
    (hMinFac : ∀ k : M.machine.tm.K, S (Sum.inl k) = [])
    (hNext : S (nextInputBuffer M) = quotientNextWord M loadBits)
    (hCofactor :
      S (persistentCofactor M) = quotientCofactorWord M (Computability.encodeNat q))
    (hLoadOrder : loadBits.reverse = Computability.encodeNat q)
    (hq : 0 < q) :
    ∃ final : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M),
      ∃ extraSteps : ℕ,
        Nonempty (StateTransition.EvalsToInTime
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          { l := some (Sum.inr (.inl (true, true)))
            var := state
            stk := S }
          (some final)
          (quotientRestartFactorRoundTimeBound M q loadBits + extraSteps))
        ∧ (final.l = none ∨
            final.l = some (Sum.inr (.inl (true, true)))) := by
  classical
  let cofactorBits := Computability.encodeNat q
  let factorBits := Computability.encodeNat (Nat.minFac q)
  let S₀ : PersistentStacks M := persistentStacksOfQuotient M S
  let loadWord :
      List (PersistentControllerAlphabet M (persistentInputStack M)) :=
    quotientNextWord M loadBits
  let S₁ : PersistentStacks M :=
    persistentLoadInputRunStacks M S₀ loadWord
  let SLoaded : QuotientControllerGadgetStacks M :=
    persistentControllerLiftStacks M S₁
  let SPrepared : QuotientControllerGadgetStacks M :=
    quotientPrepareDividendRunStacks M SLoaded cofactorBits
  let base : QuotientAuxStackFamily M :=
    fun i => SPrepared (Sum.inr i)
  let c₁ := highBandMinFacHaltConfig M q
  let Sret : QuotientControllerGadgetStacks M :=
    quotientMinFacStacksOver M base c₁.stk
  let S₄ : QuotientControllerGadgetStacks M :=
    quotientSetupAtDivision M Sret factorBits (cofactorBits.length + 1)
  let source : Stacks :=
    quotientControllerSourceStackView M S₄
  let SPost : QuotientControllerGadgetStacks M :=
    quotientResultWrapperStacks M S₄ source

  obtain ⟨finalState, hFactorNonempty, hSetupRaw⟩ :=
    quotientRestartFactorRound_evalsInTime
      M S state q loadBits hQ hMinFac hNext hCofactor hLoadOrder hq
  have hSetup :
      HighBandBinaryQuotientSetupStart M cofactorBits factorBits Sret := by
    simpa [Sret, base, SPrepared, SLoaded, S₁, S₀, loadWord,
      cofactorBits, factorBits, c₁] using hSetupRaw

  obtain ⟨hFactorTime⟩ := hFactorNonempty
  let hFactorRun :
      StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr (.inl (true, true)))
          var := state
          stk := S }
        (some
          (quotientLiftCfgOver M quotientControllerDivisionReturnLabel
            S₄
            (quotientConfig binaryQuotientProgram none finalState
              (Prog.exec binaryQuotientProgram source)))) :=
    ⟨hFactorTime.steps, hFactorTime.evals_in_steps⟩

  have hDispatcherEq :
      quotientLiftCfgOver M quotientControllerDivisionReturnLabel S₄
          (quotientConfig binaryQuotientProgram none finalState
            (Prog.exec binaryQuotientProgram source)) =
        { l := some (Sum.inr quotientPrepareNextInputLabel)
          var := quotientReturnState M
          stk := SPost } := by
    simpa [S₄, source, SPost] using
      quotientTrace_endpoint_is_dispatcher M S₄ source finalState

  obtain ⟨hFactorDispatcher, hFactorCastSteps⟩ :=
    evalsTo_cast_end hFactorRun hDispatcherEq

  have hInput :=
    quotientSetupAtDivision_sourceInput M Sret cofactorBits factorBits hSetup

  have hDividendValue :
      highBandBinaryValueFrom 0 (false :: cofactorBits.reverse) = q := by
    rw [highBandBinaryValueFrom_preparedDividend]
    simp [cofactorBits, highBandBinaryValueLSB_encodeNat]

  have hDivisorValue :
      highBandBinaryValueLSB factorBits = Nat.minFac q := by
    simp [factorBits, highBandBinaryValueLSB_encodeNat]

  have hdiv :
      highBandBinaryValueLSB factorBits ∣
        highBandBinaryValueFrom 0 (false :: cofactorBits.reverse) := by
    calc
      highBandBinaryValueLSB factorBits = Nat.minFac q := hDivisorValue
      _ ∣ q := Nat.minFac_dvd q
      _ = highBandBinaryValueFrom 0 (false :: cofactorBits.reverse) :=
        hDividendValue.symm

  have hSourceExec :=
    highBandBinaryQuotient_binaryQuotientProgram_exec_of_dvd
      (cofactorBits.length + 1)
      (highBandBinaryValueLSB factorBits)
      (List.replicate (cofactorBits.length + 1) true)
      (false :: cofactorBits.reverse)
      source hInput hdiv

  have hSourceQEmpty :=
    highBandBinaryQuotient_binaryQuotientProgram_exec_sQ_empty
      (cofactorBits.length + 1)
      (highBandBinaryValueLSB factorBits)
      (List.replicate (cofactorBits.length + 1) true)
      (false :: cofactorBits.reverse)
      source hInput

  have hOut :
      SPost (quotientStack M ⟨sOUT, by decide⟩) =
        Computability.encodeNat (q / Nat.minFac q) := by
    change (Prog.exec binaryQuotientProgram source) sOUT = _
    calc
      (Prog.exec binaryQuotientProgram source) sOUT =
          encodeNat
            (highBandBinaryValueFrom 0 (false :: cofactorBits.reverse) /
              highBandBinaryValueLSB factorBits) := hSourceExec.1
      _ = Computability.encodeNat (q / Nat.minFac q) := by
        rw [hDividendValue, hDivisorValue]

  have hNextAtDivision : S₄ (nextInputBuffer M) = [] := by
    exact quotientSetupAtDivision_nextInput
      M Sret factorBits (cofactorBits.length + 1) hSetup.nextInputEmpty

  have hNextPost : SPost (nextInputBuffer M) = [] := by
    change S₄ (nextInputBuffer M) = []
    exact hNextAtDivision

  have hQPost :
      SPost (quotientStack M ⟨sQ, by decide⟩) = [] := by
    change (Prog.exec binaryQuotientProgram source) sQ = []
    exact hSourceQEmpty

  have hquotientPos : 0 < q / Nat.minFac q :=
    Nat.div_pos (Nat.minFac_le hq) (Nat.minFac_pos q)

  have hcases :=
    highBand_encodeNat_positive_dispatch_cases
      (q / Nat.minFac q) hquotientPos
  rcases hcases with hterminal | heven | hodd
  · have hOutTerminal :
        SPost (quotientStack M ⟨sOUT, by decide⟩) = [true] := by
      rw [hOut, hterminal]
    let nrBits := SPost (quotientStack M ⟨sNR, by decide⟩)
    let wBits := SPost (quotientStack M ⟨sW, by decide⟩)
    let dBits := SPost (quotientStack M ⟨sD, by decide⟩)
    let rBits := SPost (quotientStack M ⟨sR, by decide⟩)
    let seenBits := SPost (quotientStack M ⟨sSEEN, by decide⟩)
    obtain ⟨hBranch, hBranchSteps⟩ :=
      quotientTerminalBranch_evalsTo M SPost (quotientReturnState M)
        nrBits wBits dBits rBits seenBits
        hOutTerminal hNextPost hQPost rfl rfl rfl rfl rfl

    let terminalFinal : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M) :=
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
                        (quotientOneTerminalDispatchStacks M SPost)
                        (quotientStack M ⟨sNR, by decide⟩) [])
                      (quotientStack M ⟨sW, by decide⟩) [])
                    (quotientStack M ⟨sD, by decide⟩) [])
                  (quotientStack M ⟨sR, by decide⟩) [])
                (quotientStack M ⟨sSEEN, by decide⟩) [])
              (quotientStack M ⟨sQ, by decide⟩) [])
            (nextInputBuffer M) [] }

    have hBranch' :
        StateTransition.EvalsTo
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          { l := some (Sum.inr quotientPrepareNextInputLabel)
            var := quotientReturnState M
            stk := SPost }
          (some terminalFinal) := by
      simpa [terminalFinal] using hBranch

    let hAll := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr (.inl (true, true)))
        var := state
        stk := S }
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientReturnState M
        stk := SPost }
      (some terminalFinal)
      hFactorDispatcher hBranch'

    have hAllBound :
        hAll.steps ≤
          quotientRestartFactorRoundTimeBound M q loadBits + hBranch'.steps := by
      calc
        hAll.steps = hBranch'.steps + hFactorDispatcher.steps := rfl
        _ = hBranch'.steps + hFactorTime.steps := by rw [hFactorCastSteps]
        _ ≤ hBranch'.steps + quotientRestartFactorRoundTimeBound M q loadBits :=
          Nat.add_le_add_left hFactorTime.steps_le_m _
        _ = quotientRestartFactorRoundTimeBound M q loadBits + hBranch'.steps :=
          Nat.add_comm _ _

    refine ⟨terminalFinal, hBranch'.steps, ?_, Or.inl rfl⟩
    exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩

  · rcases heven with ⟨tail, hEncoding⟩
    have hOutEven :
        SPost (quotientStack M ⟨sOUT, by decide⟩) = false :: tail := by
      rw [hOut, hEncoding]
    obtain ⟨hPrefix, hSuffix, hBranch, hBranchFacts⟩ :=
      quotientEvenRestartBranch_evalsTo M (quotientReturnState M)
        SPost tail hOutEven hNextPost hQPost

    let evenFinal : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M) :=
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientEvenNonterminalDispatchStacks M SPost tail) tail [false] }

    have hBranch' :
        StateTransition.EvalsTo
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          { l := some (Sum.inr quotientPrepareNextInputLabel)
            var := quotientReturnState M
            stk := SPost }
          (some evenFinal) := by
      simpa [evenFinal] using hBranch

    let hAll := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr (.inl (true, true)))
        var := state
        stk := S }
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientReturnState M
        stk := SPost }
      (some evenFinal)
      hFactorDispatcher hBranch'

    have hAllBound :
        hAll.steps ≤
          quotientRestartFactorRoundTimeBound M q loadBits + hBranch'.steps := by
      calc
        hAll.steps = hBranch'.steps + hFactorDispatcher.steps := rfl
        _ = hBranch'.steps + hFactorTime.steps := by rw [hFactorCastSteps]
        _ ≤ hBranch'.steps + quotientRestartFactorRoundTimeBound M q loadBits :=
          Nat.add_le_add_left hFactorTime.steps_le_m _
        _ = quotientRestartFactorRoundTimeBound M q loadBits + hBranch'.steps :=
          Nat.add_comm _ _

    refine ⟨evenFinal, hBranch'.steps, ?_, Or.inr rfl⟩
    exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩

  · rcases hodd with ⟨bit, tail, hEncoding⟩
    have hOutOdd :
        SPost (quotientStack M ⟨sOUT, by decide⟩) = true :: bit :: tail := by
      rw [hOut, hEncoding]
    obtain ⟨hPrefix, hSuffix, hBranch, hBranchFacts⟩ :=
      quotientOddRestartBranch_evalsTo M (quotientReturnState M)
        SPost bit tail hOutOdd hNextPost hQPost

    let oddFinal : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M) :=
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientOddAfterSecondScratchPush M SPost bit tail) tail [bit, true] }

    have hBranch' :
        StateTransition.EvalsTo
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          { l := some (Sum.inr quotientPrepareNextInputLabel)
            var := quotientReturnState M
            stk := SPost }
          (some oddFinal) := by
      simpa [oddFinal] using hBranch

    let hAll := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr (.inl (true, true)))
        var := state
        stk := S }
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientReturnState M
        stk := SPost }
      (some oddFinal)
      hFactorDispatcher hBranch'

    have hAllBound :
        hAll.steps ≤
          quotientRestartFactorRoundTimeBound M q loadBits + hBranch'.steps := by
      calc
        hAll.steps = hBranch'.steps + hFactorDispatcher.steps := rfl
        _ = hBranch'.steps + hFactorTime.steps := by rw [hFactorCastSteps]
        _ ≤ hBranch'.steps + quotientRestartFactorRoundTimeBound M q loadBits :=
          Nat.add_le_add_left hFactorTime.steps_le_m _
        _ = quotientRestartFactorRoundTimeBound M q loadBits + hBranch'.steps :=
          Nat.add_comm _ _

    refine ⟨oddFinal, hBranch'.steps, ?_, Or.inr rfl⟩
    exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩

end HighBandBinaryQuotientTM2RestartFactorRoundDispatchTime
end ThreeTen
end DirichletDivisor
