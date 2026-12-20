module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2InitialCallTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2RestartFactorizationTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2PostDivisionScratch

@[expose] public section

/-!
# Timed public first round and repeated factorization

The initial public-input theorem already times the first minFac call and
compiled restoring division. This module adds the actual quotient-one /
even / odd dispatcher suffix, proves that every nonterminal endpoint is a
clean restart snapshot, and composes that first run with the well-founded
timed restart theorem.

The result is a timed public-input-to-halt execution for the fixed combined
TM2 table. Its allowance is explicit for the first round and existentially
accumulated for later rounds. A uniform asymptotic majorant for those
per-round allowances is deliberately not claimed here.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2InitialFactorizationTime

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
open HighBandBinaryQuotientTM2SetupSourceInput
open HighBandBinaryQuotientTM2RestartIteration
open HighBandBinaryQuotientTM2CompileTimeCost
open HighBandBinaryQuotientTM2PostDivision
open HighBandBinaryQuotientTM2PostDivisionArithmetic
open HighBandBinaryQuotientComposition
open HighBandBinaryQuotientTM2FactorRoundTime
open HighBandBinaryQuotientTM2DispatchTime
open HighBandBinaryQuotientTM2TerminalTime
open HighBandBinaryQuotientTM2InitialCallTime
open HighBandBinaryQuotientTM2RestartFactorizationTime
open HighBandBinaryQuotientTM2CleanupLengthBound
open HighBandBinaryQuotientTM2PostDivisionScratch

/-- Closed-form allowance for the timed public-input prelude, first minFac
call, first factor setup, and first compiled quotient execution. -/
noncomputable def quotientInitialDivisionTimeBound
    (M : HighBandMinFacMachine) (n : ℕ) : ℕ :=
  M.machine.time (Computability.encodeNat n).length +
    3 * (Computability.encodeNat n).length + 3 +
    ((2 * (Computability.encodeNat (Nat.minFac n)).length +
        2 * ((Computability.encodeNat n).length + 1) + 4) +
      progNodeCount binaryQuotientProgram *
        ((false :: (Computability.encodeNat n).reverse).length *
            (14 * ((Computability.encodeNat n).length + 1) + 21) +
          7 * ((Computability.encodeNat n).length + 1) + 8))

/-- Re-index a timed execution witness along an equality of its terminal
configuration, preserving its exact number of transitions. -/
private theorem evalsTo_cast_end
    {C : Type*} {step : C → Option C} {a : C} {b b' : C}
    (h : StateTransition.EvalsTo step a (some b)) (hb : b = b') :
    ∃ h' : StateTransition.EvalsTo step a (some b'), h'.steps = h.steps := by
  subst hb
  exact ⟨h, rfl⟩

/-- From the actual public `initList` configuration, execute the first
factor round and its real quotient dispatcher. The result either halts
because the reduced quotient is one, or returns to the normalized restart
port with all minFac/quotient work stacks empty and both persistent buffers
encoding the reduced quotient. -/
theorem quotientInitialFactorRound_successor_evalsInTime
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n) :
    ∃ final : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M),
      ∃ extraSteps : ℕ,
        Nonempty (StateTransition.EvalsToInTime
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          (Turing.initList (highBandMinFacQuotientFinTM2 M)
            (highBandMinFacQuotientInput M n))
          (some final)
          (quotientInitialDivisionTimeBound M n + extraSteps))
        ∧ (
          (final.l = none
            ∧ final.var = (highBandMinFacQuotientFinTM2 M).initialState
            ∧ Computability.encodeNat (n / Nat.minFac n) = [true]
            ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
            ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
            ∧ final.stk (nextInputBuffer M) = []
            ∧ final.stk (persistentCofactor M) = []
            ∧ final.stk (persistentCopyScratch M) = [])
          ∨ (final.l = some (Sum.inr (.inl (true, true)))
            ∧ final.var = quotientEmbedState M none
            ∧ 1 < n / Nat.minFac n
            ∧ QuotientRestartStateInvariant M
                (n / Nat.minFac n) final.stk))
        ∧ extraSteps ≤
          2 * ((Computability.encodeNat n).length + 1) +
            5 * quotientDivisionStackLengthBound
              ((Computability.encodeNat n).length + 1) + 10
        ∧ final.stk (persistentCopyScratch M) = [] := by
  classical
  obtain ⟨base, finalState, hDivisionNonempty, hSetup,
    hCofactorEmpty, hBaseCopyScratch⟩ :=
    quotientInitialToDivisionReturn_evalsInTime M n hn

  let cofactorBits := Computability.encodeNat n
  let factorBits := Computability.encodeNat (Nat.minFac n)
  let c₁ := highBandMinFacHaltConfig M n
  let Sret : QuotientControllerGadgetStacks M :=
    quotientMinFacStacksOver M base c₁.stk
  let width := cofactorBits.length + 1
  let S₄ : QuotientControllerGadgetStacks M :=
    quotientSetupAtDivision M Sret factorBits width
  let source : Stacks := quotientControllerSourceStackView M S₄
  let SPost : QuotientControllerGadgetStacks M :=
    quotientResultWrapperStacks M S₄ source

  have hSretCopyScratch :
      Sret (persistentCopyScratch M) = [] := by
    change base (.inl (true, true)) = []
    exact hBaseCopyScratch

  have hS₄CopyScratch :
      S₄ (persistentCopyScratch M) = [] := by
    change quotientSetupAtDivision M Sret factorBits width
      (persistentCopyScratch M) = []
    rw [quotientSetupAtDivision_preserves_persistentCopyScratch]
    exact hSretCopyScratch

  have hSPostCopyScratch :
      SPost (persistentCopyScratch M) = [] := by
    change S₄ (persistentCopyScratch M) = []
    exact hS₄CopyScratch

  let divisionFinal : Turing.TM2.Cfg
      (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M)
      (QuotientLiftGlobalState M) :=
    quotientLiftCfgOver M quotientControllerDivisionReturnLabel S₄
      (quotientConfig binaryQuotientProgram none finalState
        (Prog.exec binaryQuotientProgram source))

  have hSetup' :
      HighBandBinaryQuotientSetupStart M cofactorBits factorBits Sret := by
    simpa [Sret, cofactorBits, factorBits, c₁] using hSetup

  have hInput :=
    quotientSetupAtDivision_sourceInput M Sret cofactorBits factorBits hSetup'

  have hDividendValue :
      highBandBinaryValueFrom 0 (false :: cofactorBits.reverse) = n := by
    rw [highBandBinaryValueFrom_preparedDividend]
    simp [cofactorBits, highBandBinaryValueLSB_encodeNat]

  have hDivisorValue :
      highBandBinaryValueLSB factorBits = Nat.minFac n := by
    simp [factorBits, highBandBinaryValueLSB_encodeNat]

  have hdiv :
      highBandBinaryValueLSB factorBits ∣
        highBandBinaryValueFrom 0 (false :: cofactorBits.reverse) := by
    calc
      highBandBinaryValueLSB factorBits = Nat.minFac n := hDivisorValue
      _ ∣ n := Nat.minFac_dvd n
      _ = highBandBinaryValueFrom 0 (false :: cofactorBits.reverse) :=
        hDividendValue.symm

  have hSourceExec :=
    highBandBinaryQuotient_binaryQuotientProgram_exec_of_dvd
      width (highBandBinaryValueLSB factorBits)
      (List.replicate width true)
      (false :: cofactorBits.reverse) source hInput hdiv

  have hSourceQEmpty :=
    highBandBinaryQuotient_binaryQuotientProgram_exec_sQ_empty
      width (highBandBinaryValueLSB factorBits)
      (List.replicate width true)
      (false :: cofactorBits.reverse) source hInput

  have hOut :
      SPost (quotientStack M ⟨sOUT, by decide⟩) =
        Computability.encodeNat (n / Nat.minFac n) := by
    change (Prog.exec binaryQuotientProgram source) sOUT = _
    calc
      (Prog.exec binaryQuotientProgram source) sOUT =
          encodeNat
            (highBandBinaryValueFrom 0 (false :: cofactorBits.reverse) /
              highBandBinaryValueLSB factorBits) := hSourceExec.1
      _ = Computability.encodeNat (n / Nat.minFac n) := by
        rw [hDividendValue, hDivisorValue]

  have hOutputWidth :
      (Computability.encodeNat (n / Nat.minFac n)).length ≤ width := by
    calc
      (Computability.encodeNat (n / Nat.minFac n)).length =
          (SPost (quotientStack M ⟨sOUT, by decide⟩)).length := by
            exact congrArg List.length hOut.symm
      _ = ((binaryQuotientProgram.exec source) sOUT).length := by
            exact congrArg List.length
              (quotientResultWrapperStacks_at_quotient
                M S₄ source ⟨sOUT, by decide⟩)
      _ ≤ (false :: cofactorBits.reverse).length :=
        binaryQuotientProgram_output_length_le
          width (highBandBinaryValueLSB factorBits)
          (List.replicate width true)
          (false :: cofactorBits.reverse) source hInput
      _ = width := by simp [width]

  have hNextAtDivision : S₄ (nextInputBuffer M) = [] := by
    exact quotientSetupAtDivision_nextInput
      M Sret factorBits width hSetup'.nextInputEmpty

  have hNextPost : SPost (nextInputBuffer M) = [] := by
    change S₄ (nextInputBuffer M) = []
    exact hNextAtDivision

  have hQPost :
      SPost (quotientStack M ⟨sQ, by decide⟩) = [] := by
    change (Prog.exec binaryQuotientProgram source) sQ = []
    exact hSourceQEmpty

  have hSretCofactor : Sret (persistentCofactor M) = [] := by
    have h := hCofactorEmpty
    simp only [Sret, c₁] at h ⊢
    first | exact h | exact h.1 | (simp at h; exact h.1) | simpa using h

  have hCofactorSetup : S₄ (persistentCofactor M) = [] := by
    calc
      S₄ (persistentCofactor M) =
          Sret (persistentCofactor M) :=
        quotientSetupAtDivision_preserves_persistentCofactor
          M Sret factorBits width
      _ = [] := hSretCofactor

  have hOther :
      ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₁ →
        Sret (Sum.inl k) = [] := by
    intro k hk
    have h := highBand_minFac_halt_other_stack_empty M n k hk
    first
      | (show quotientMinFacStacksOver M base c₁.stk (Sum.inl k) = []
         simp only [quotientMinFacStacksOver]
         exact h)
      | (simp [Sret, quotientMinFacStacksOver]
         exact h)
      | simp [Sret, quotientMinFacStacksOver, c₁, h]

  have hQuotientPositive : 0 < n / Nat.minFac n :=
    Nat.div_pos (Nat.minFac_le hn) (Nat.minFac_pos n)
  have hcases :=
    highBand_encodeNat_positive_dispatch_cases
      (n / Nat.minFac n) hQuotientPositive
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

    have hTerminalCleanupBounds :=
      quotientResultWrapperStacks_fiveCleanupStackLengths_le
        M S₄ source width (highBandBinaryValueLSB factorBits)
        (List.replicate width true) (false :: cofactorBits.reverse) hInput
        (by simp [width])
    have hNRBound : nrBits.length ≤ quotientDivisionStackLengthBound width := by
      simpa [nrBits, SPost] using hTerminalCleanupBounds.1
    have hWBound : wBits.length ≤ quotientDivisionStackLengthBound width := by
      simpa [wBits, SPost] using hTerminalCleanupBounds.2.1
    have hDBound : dBits.length ≤ quotientDivisionStackLengthBound width := by
      simpa [dBits, SPost] using hTerminalCleanupBounds.2.2.1
    have hRBound : rBits.length ≤ quotientDivisionStackLengthBound width := by
      simpa [rBits, SPost] using hTerminalCleanupBounds.2.2.2.1
    have hSeenBound : seenBits.length ≤ quotientDivisionStackLengthBound width := by
      simpa [seenBits, SPost] using hTerminalCleanupBounds.2.2.2.2
    have hBranchBound :
        hBranch.steps ≤
          5 * quotientDivisionStackLengthBound width + 10 := by
      have hBranchSteps' :
          hBranch.steps =
            1 + (nrBits.length + 1 + (wBits.length + 1 + (dBits.length + 1 +
              (rBits.length + 1 + (seenBits.length + 1 + (2 + 2)))))) :=
        hBranchSteps
      rw [hBranchSteps']
      omega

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

    obtain ⟨hBranch', hBranchCastSteps⟩ :
        ∃ h' : StateTransition.EvalsTo
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          { l := some (Sum.inr quotientPrepareNextInputLabel)
            var := quotientReturnState M
            stk := SPost }
          (some terminalFinal), h'.steps = hBranch.steps :=
      evalsTo_cast_end hBranch (by first | rfl | simp [terminalFinal])

    obtain ⟨hDivisionTimed⟩ := hDivisionNonempty
    let hDivisionRun :
        StateTransition.EvalsTo
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          (Turing.initList (highBandMinFacQuotientFinTM2 M)
            (highBandMinFacQuotientInput M n))
          (some divisionFinal) :=
      ⟨hDivisionTimed.steps, hDivisionTimed.evals_in_steps⟩

    have hDispatcherEq :
        divisionFinal =
          { l := some (Sum.inr quotientPrepareNextInputLabel)
            var := quotientReturnState M
            stk := SPost } := by
      simpa [divisionFinal, S₄, source, SPost] using
        quotientTrace_endpoint_is_dispatcher M S₄ source finalState

    obtain ⟨hDivisionDispatcher, hDivisionSteps⟩ :=
      evalsTo_cast_end hDivisionRun hDispatcherEq

    let hAll := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      (Turing.initList (highBandMinFacQuotientFinTM2 M)
        (highBandMinFacQuotientInput M n))
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientReturnState M
        stk := SPost }
      (some terminalFinal) hDivisionDispatcher hBranch'

    have hDivisionBound :
        hDivisionTimed.steps ≤ quotientInitialDivisionTimeBound M n := by
      simpa [quotientInitialDivisionTimeBound] using hDivisionTimed.steps_le_m

    have hAllBound :
        hAll.steps ≤
          quotientInitialDivisionTimeBound M n + hBranch'.steps := by
      calc
        hAll.steps = hBranch'.steps + hDivisionDispatcher.steps := rfl
        _ ≤ hBranch'.steps + quotientInitialDivisionTimeBound M n := by
          rw [hDivisionSteps]
          exact Nat.add_le_add_left hDivisionBound _
        _ = quotientInitialDivisionTimeBound M n + hBranch'.steps :=
          Nat.add_comm _ _

    have hSourceScratch :=
      quotientPostDivision_scratchStacks_empty
        M SPost source width d marks dividend hInput
        (by
          intro i
          exact quotientResultWrapperStacks_at_quotient M S₄ source i)
    rcases hSourceScratch with
      ⟨hCNT, hTMP, hNT, hPREV, hBOR, hDT, hS, hX, hQ, hQMSB⟩

    have hQuotientFinalEmpty :
        ∀ i : Fin nStacks, terminalFinal.stk (quotientStack M i) = [] := by
      intro i
      fin_cases i <;>
        simp [terminalFinal, quotientOneTerminalDispatchStacks,
          quotientStack, sW, sCNT, sNR, sD, sR, sNT, sPREV,
          sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN,
          hCNT, hTMP, hNT, hPREV, hBOR, hDT, hS, hX, hQ, hQMSB]

    have hMinFacPostEmpty :
        ∀ k : M.machine.tm.K, SPost (Sum.inl k) = [] := by
      intro k
      by_cases hk : k = M.machine.tm.k₁
      · subst k
        change S₄ (Sum.inl M.machine.tm.k₁) = []
        simpa [quotientFactorOutputStack] using
          quotientSetupAtDivision_factorOutput_empty M Sret factorBits width
      · change S₄ (Sum.inl k) = []
        rw [quotientSetupAtDivision_preserves_minFacStack
          M Sret factorBits width k hk]
        exact hOther k hk

    have hMinFacFinalEmpty :
        ∀ k : M.machine.tm.K, terminalFinal.stk (Sum.inl k) = [] := by
      intro k
      have hPreserves :
          terminalFinal.stk (Sum.inl k) = SPost (Sum.inl k) := by
        simp [terminalFinal, quotientOneTerminalDispatchStacks,
          Function.update_of_ne, quotientStack_ne_minFacStack,
          nextInputBuffer]
      rw [hPreserves]
      exact hMinFacPostEmpty k

    have hCofactorPostEmpty :
        SPost (persistentCofactor M) = [] := by
      change S₄ (persistentCofactor M) = []
      exact hCofactorSetup

    have hCofactorFinalEmpty :
        terminalFinal.stk (persistentCofactor M) = [] := by
      simp [terminalFinal, quotientOneTerminalDispatchStacks,
        Function.update_of_ne, quotientStack_ne_persistentCofactor,
        nextInputBuffer, persistentCofactor, hCofactorPostEmpty]

    have hNextFinalEmpty :
        terminalFinal.stk (nextInputBuffer M) = [] := by
      simp [terminalFinal, hNextPost, nextInputBuffer]

    have hTerminalCopy :
        terminalFinal.stk (persistentCopyScratch M) = [] := by
      have hBranchCopy :
          terminalFinal.stk (persistentCopyScratch M) =
            SPost (persistentCopyScratch M) := by
        simp only [terminalFinal, quotientOneTerminalDispatchStacks]
        repeat
          first
            | (refine (Function.update_of_ne ?_ _ _).trans ?_
               · simp [persistentCopyScratch, quotientStack, nextInputBuffer])
            | rfl
      rw [hBranchCopy]
      exact hSPostCopyScratch
    refine ⟨terminalFinal, hBranch'.steps, ?_,
      Or.inl ⟨rfl, rfl, hterminal, hQuotientFinalEmpty, hMinFacFinalEmpty,
        hNextFinalEmpty, hCofactorFinalEmpty, hTerminalCopy⟩,
      ?_, hTerminalCopy⟩
    · exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩
    · show hBranch'.steps ≤
        2 * width + 5 * quotientDivisionStackLengthBound width + 10
      rw [hBranchCastSteps]
      omega

  · rcases heven with ⟨tail, hEncoding⟩
    have hOutEven :
        SPost (quotientStack M ⟨sOUT, by decide⟩) = false :: tail := by
      rw [hOut, hEncoding]
    have hTailLe : tail.length ≤ width := by
      have h := hOutputWidth
      rw [hEncoding] at h
      simp only [List.length_cons] at h
      omega
    obtain ⟨hPrefix, hPrefixSteps⟩ :=
      quotientEvenDispatch_evalsTo M (quotientReturnState M)
        SPost tail hOutEven hNextPost hQPost
    obtain ⟨hSuffix, hSuffixBound⟩ :=
      quotientEvenDispatch_suffix_steps_le M S₄ source width
        (highBandBinaryValueLSB factorBits) (List.replicate width true)
        (false :: cofactorBits.reverse) tail hInput (by simp [width]) hTailLe
    let hBranch := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientReturnState M
        stk := SPost }
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some false)
        stk := quotientEvenNonterminalDispatchStacks M SPost tail }
      (some
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientEvenNonterminalDispatchStacks M SPost tail) tail [false] })
      hPrefix hSuffix
    have hBranchBound :
        hBranch.steps ≤
          2 * width + 5 * quotientDivisionStackLengthBound width + 10 := by
      have h : hBranch.steps = hSuffix.steps + hPrefix.steps := rfl
      rw [h, hPrefixSteps]
      omega

    let evenFinal : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M) :=
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientEvenNonterminalDispatchStacks M SPost tail) tail [false] }

    obtain ⟨hBranch', hBranchCastSteps⟩ :
        ∃ h' : StateTransition.EvalsTo
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          { l := some (Sum.inr quotientPrepareNextInputLabel)
            var := quotientReturnState M
            stk := SPost }
          (some evenFinal), h'.steps = hBranch.steps :=
      evalsTo_cast_end hBranch rfl

    obtain ⟨hDivisionTimed⟩ := hDivisionNonempty
    let hDivisionRun :
        StateTransition.EvalsTo
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          (Turing.initList (highBandMinFacQuotientFinTM2 M)
            (highBandMinFacQuotientInput M n))
          (some divisionFinal) :=
      ⟨hDivisionTimed.steps, hDivisionTimed.evals_in_steps⟩

    have hDispatcherEq :
        divisionFinal =
          { l := some (Sum.inr quotientPrepareNextInputLabel)
            var := quotientReturnState M
            stk := SPost } := by
      simpa [divisionFinal, S₄, source, SPost] using
        quotientTrace_endpoint_is_dispatcher M S₄ source finalState

    obtain ⟨hDivisionDispatcher, hDivisionSteps⟩ :=
      evalsTo_cast_end hDivisionRun hDispatcherEq

    let hAll := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      (Turing.initList (highBandMinFacQuotientFinTM2 M)
        (highBandMinFacQuotientInput M n))
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientReturnState M
        stk := SPost }
      (some evenFinal) hDivisionDispatcher hBranch'

    have hDivisionBound :
        hDivisionTimed.steps ≤ quotientInitialDivisionTimeBound M n := by
      simpa [quotientInitialDivisionTimeBound] using hDivisionTimed.steps_le_m

    have hAllBound :
        hAll.steps ≤
          quotientInitialDivisionTimeBound M n + hBranch'.steps := by
      calc
        hAll.steps = hBranch'.steps + hDivisionDispatcher.steps := rfl
        _ ≤ hBranch'.steps + quotientInitialDivisionTimeBound M n := by
          rw [hDivisionSteps]
          exact Nat.add_le_add_left hDivisionBound _
        _ = quotientInitialDivisionTimeBound M n + hBranch'.steps :=
          Nat.add_comm _ _

    have hFull :=
      quotientEvenNonterminalRestartResultStacks_allMachineWorkEmpty
        M Sret factorBits width
        (highBandBinaryValueLSB factorBits)
        (List.replicate width true)
        (false :: cofactorBits.reverse) tail hInput hOther
    have hBuffers :=
      quotientEvenRestartEndpoint_buffers
        M Sret cofactorBits factorBits tail hCofactorSetup
    have hEvenQuotientEmpty :
        ∀ i : Fin nStacks, evenFinal.stk (quotientStack M i) = [] := by
      intro i
      simpa [evenFinal, quotientEvenRestartEndpoint, S₄, source] using hFull.1 i
    have hEvenMinFacEmpty :
        ∀ k : M.machine.tm.K, evenFinal.stk (Sum.inl k) = [] := by
      intro k
      simpa [evenFinal, quotientEvenRestartEndpoint, S₄, source] using hFull.2 k
    have hEvenNext :
        evenFinal.stk (nextInputBuffer M) =
          quotientNextWord M (tail.reverse ++ [false]) := by
      simpa [evenFinal, quotientEvenRestartEndpoint, S₄, source] using hBuffers.1
    have hEvenCofactor :
        evenFinal.stk (persistentCofactor M) =
          quotientCofactorWord M (false :: tail) := by
      simpa [evenFinal, quotientEvenRestartEndpoint, S₄, source] using hBuffers.2

    have hOneEncoding : Computability.encodeNat (1 : ℕ) = [true] := by
      first | rfl | decide | simp [Computability.encodeNat, Computability.encodeNum]
    have hQuotientNeOne : n / Nat.minFac n ≠ 1 := by
      intro hOne
      rw [hOne, hOneEncoding] at hEncoding
      cases hEncoding
    have hQuotientGtOne : 1 < n / Nat.minFac n := by
      omega
    have hLoadOrder :
        (Computability.encodeNat (n / Nat.minFac n)).reverse =
          tail.reverse ++ [false] := by
      rw [hEncoding]
      simp
    have hNext' :
        evenFinal.stk (nextInputBuffer M) =
          quotientNextWord M
            (Computability.encodeNat (n / Nat.minFac n)).reverse := by
      rw [hLoadOrder]
      exact hEvenNext
    have hCofactor' :
        evenFinal.stk (persistentCofactor M) =
          quotientCofactorWord M
            (Computability.encodeNat (n / Nat.minFac n)) := by
      rw [hEncoding]
      exact hEvenCofactor
    have hEvenCopy :
        evenFinal.stk (persistentCopyScratch M) = [] := by
      calc
        evenFinal.stk (persistentCopyScratch M) =
            quotientNonterminalRestartResultStacks M
              (quotientEvenNonterminalDispatchStacks M SPost tail) tail [false]
              (persistentCopyScratch M) := rfl
        _ = quotientEvenNonterminalDispatchStacks M SPost tail
              (persistentCopyScratch M) :=
          quotientNonterminalRestartResultStacks_preserves_copyScratch
            M (quotientEvenNonterminalDispatchStacks M SPost tail) tail [false]
        _ = SPost (persistentCopyScratch M) :=
          quotientEvenNonterminalDispatchStacks_preserves_copyScratch M SPost tail
        _ = [] := hSPostCopyScratch
    have hInv : QuotientRestartStateInvariant M
        (n / Nat.minFac n) evenFinal.stk :=
      ⟨hEvenQuotientEmpty, hEvenMinFacEmpty, hEvenCopy, hNext', hCofactor'⟩

    refine ⟨evenFinal, hBranch'.steps, ?_,
      Or.inr ⟨rfl, rfl, hQuotientGtOne, hInv⟩, ?_, hEvenCopy⟩
    · exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩
    · show hBranch'.steps ≤
        2 * width + 5 * quotientDivisionStackLengthBound width + 10
      rw [hBranchCastSteps]
      exact hBranchBound

  · rcases hodd with ⟨bit, tail, hEncoding⟩
    have hOutOdd :
        SPost (quotientStack M ⟨sOUT, by decide⟩) = true :: bit :: tail := by
      rw [hOut, hEncoding]
    have hTailLe : tail.length ≤ width := by
      have h := hOutputWidth
      rw [hEncoding] at h
      simp only [List.length_cons] at h
      omega
    obtain ⟨hPrefix, hPrefixSteps⟩ :=
      quotientOddDispatch_evalsTo M (quotientReturnState M)
        SPost bit tail hOutOdd hNextPost hQPost
    obtain ⟨hSuffix, hSuffixBound⟩ :=
      quotientOddDispatch_suffix_steps_le M S₄ source width
        (highBandBinaryValueLSB factorBits) (List.replicate width true)
        (false :: cofactorBits.reverse) hInput (by simp [width]) hQPost
        bit tail hTailLe
    let hBranch := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientReturnState M
        stk := SPost }
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientOddAfterSecondScratchPush M SPost bit tail }
      (some
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientOddAfterSecondScratchPush M SPost bit tail)
            tail [bit, true] })
      hPrefix hSuffix
    have hBranchBound :
        hBranch.steps ≤
          2 * width + 5 * quotientDivisionStackLengthBound width + 10 := by
      have h : hBranch.steps = hSuffix.steps + hPrefix.steps := rfl
      rw [h, hPrefixSteps]
      omega

    let oddFinal : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M) :=
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientOddAfterSecondScratchPush M SPost bit tail)
          tail [bit, true] }

    obtain ⟨hBranch', hBranchCastSteps⟩ :
        ∃ h' : StateTransition.EvalsTo
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          { l := some (Sum.inr quotientPrepareNextInputLabel)
            var := quotientReturnState M
            stk := SPost }
          (some oddFinal), h'.steps = hBranch.steps :=
      evalsTo_cast_end hBranch rfl

    obtain ⟨hDivisionTimed⟩ := hDivisionNonempty
    let hDivisionRun :
        StateTransition.EvalsTo
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          (Turing.initList (highBandMinFacQuotientFinTM2 M)
            (highBandMinFacQuotientInput M n))
          (some divisionFinal) :=
      ⟨hDivisionTimed.steps, hDivisionTimed.evals_in_steps⟩

    have hDispatcherEq :
        divisionFinal =
          { l := some (Sum.inr quotientPrepareNextInputLabel)
            var := quotientReturnState M
            stk := SPost } := by
      simpa [divisionFinal, S₄, source, SPost] using
        quotientTrace_endpoint_is_dispatcher M S₄ source finalState

    obtain ⟨hDivisionDispatcher, hDivisionSteps⟩ :=
      evalsTo_cast_end hDivisionRun hDispatcherEq

    let hAll := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      (Turing.initList (highBandMinFacQuotientFinTM2 M)
        (highBandMinFacQuotientInput M n))
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientReturnState M
        stk := SPost }
      (some oddFinal) hDivisionDispatcher hBranch'

    have hDivisionBound :
        hDivisionTimed.steps ≤ quotientInitialDivisionTimeBound M n := by
      simpa [quotientInitialDivisionTimeBound] using hDivisionTimed.steps_le_m

    have hAllBound :
        hAll.steps ≤
          quotientInitialDivisionTimeBound M n + hBranch'.steps := by
      calc
        hAll.steps = hBranch'.steps + hDivisionDispatcher.steps := rfl
        _ ≤ hBranch'.steps + quotientInitialDivisionTimeBound M n := by
          rw [hDivisionSteps]
          exact Nat.add_le_add_left hDivisionBound _
        _ = quotientInitialDivisionTimeBound M n + hBranch'.steps :=
          Nat.add_comm _ _

    have hFull :=
      quotientOddNonterminalRestartResultStacks_allMachineWorkEmpty
        M Sret factorBits width
        (highBandBinaryValueLSB factorBits)
        (List.replicate width true)
        (false :: cofactorBits.reverse) bit tail hInput hOther
    have hBuffers :=
      quotientOddRestartEndpoint_buffers
        M Sret cofactorBits factorBits bit tail hCofactorSetup hNextAtDivision
    have hOddQuotientEmpty :
        ∀ i : Fin nStacks, oddFinal.stk (quotientStack M i) = [] := by
      intro i
      simpa [oddFinal, quotientOddRestartEndpoint, S₄, source] using hFull.1 i
    have hOddMinFacEmpty :
        ∀ k : M.machine.tm.K, oddFinal.stk (Sum.inl k) = [] := by
      intro k
      simpa [oddFinal, quotientOddRestartEndpoint, S₄, source] using hFull.2 k
    have hOddNext :
        oddFinal.stk (nextInputBuffer M) =
          quotientNextWord M (tail.reverse ++ [bit, true]) := by
      simpa [oddFinal, quotientOddRestartEndpoint, S₄, source] using hBuffers.1
    have hOddCofactor :
        oddFinal.stk (persistentCofactor M) =
          quotientCofactorWord M (true :: bit :: tail) := by
      simpa [oddFinal, quotientOddRestartEndpoint, S₄, source] using hBuffers.2

    have hOneEncoding : Computability.encodeNat (1 : ℕ) = [true] := by
      first | rfl | decide | simp [Computability.encodeNat, Computability.encodeNum]
    have hQuotientNeOne : n / Nat.minFac n ≠ 1 := by
      intro hOne
      rw [hOne, hOneEncoding] at hEncoding
      cases hEncoding
    have hQuotientGtOne : 1 < n / Nat.minFac n := by
      omega
    have hLoadOrder :
        (Computability.encodeNat (n / Nat.minFac n)).reverse =
          tail.reverse ++ [bit, true] := by
      rw [hEncoding]
      simp
    have hNext' :
        oddFinal.stk (nextInputBuffer M) =
          quotientNextWord M
            (Computability.encodeNat (n / Nat.minFac n)).reverse := by
      rw [hLoadOrder]
      exact hOddNext
    have hCofactor' :
        oddFinal.stk (persistentCofactor M) =
          quotientCofactorWord M
            (Computability.encodeNat (n / Nat.minFac n)) := by
      rw [hEncoding]
      exact hOddCofactor
    have hOddCopy :
        oddFinal.stk (persistentCopyScratch M) = [] := by
      calc
        oddFinal.stk (persistentCopyScratch M) =
            quotientNonterminalRestartResultStacks M
              (quotientOddAfterSecondScratchPush M SPost bit tail)
              tail [bit, true] (persistentCopyScratch M) := rfl
        _ = quotientOddAfterSecondScratchPush M SPost bit tail
              (persistentCopyScratch M) :=
          quotientNonterminalRestartResultStacks_preserves_copyScratch
            M (quotientOddAfterSecondScratchPush M SPost bit tail)
            tail [bit, true]
        _ = SPost (persistentCopyScratch M) :=
          quotientOddAfterSecondScratchPush_preserves_copyScratch
            M SPost bit tail
        _ = [] := hSPostCopyScratch
    have hInv : QuotientRestartStateInvariant M
        (n / Nat.minFac n) oddFinal.stk :=
      ⟨hOddQuotientEmpty, hOddMinFacEmpty, hOddCopy, hNext', hCofactor'⟩

    refine ⟨oddFinal, hBranch'.steps, ?_,
      Or.inr ⟨rfl, rfl, hQuotientGtOne, hInv⟩, ?_, hOddCopy⟩
    · exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩
    · show hBranch'.steps ≤
        2 * width + 5 * quotientDivisionStackLengthBound width + 10
      rw [hBranchCastSteps]
      exact hBranchBound

/-- The timed first public round is followed by the already-proved timed
strong-induction tail. This gives one actual public-input-to-halt execution
for the fixed combined table. The allowance sums the explicit first-round
bound and the existential per-round restart allowances. -/
theorem quotientInitialFactorization_halts_evalsInTime
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n) :
    ∃ final : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M),
      ∃ totalSteps : ℕ,
        Nonempty (StateTransition.EvalsToInTime
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          (Turing.initList (highBandMinFacQuotientFinTM2 M)
            (highBandMinFacQuotientInput M n))
          (some final) totalSteps)
        ∧ final.l = none
        ∧ final.var = (highBandMinFacQuotientFinTM2 M).initialState
        ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
        ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
        ∧ final.stk (nextInputBuffer M) = []
        ∧ final.stk (persistentCofactor M) = []
        ∧ final.stk (persistentCopyScratch M) = [] := by
  classical
  obtain ⟨roundFinal, extraSteps, hRoundTime, hRoundResult⟩ :=
    quotientInitialFactorRound_successor_evalsInTime M n hn
  rcases hRoundResult.1 with hTerminal | hRestart
  · rcases hTerminal with
      ⟨hHalt, hState, _hEncoding, hQuotientEmpty, hMinFacEmpty,
        hNextEmpty, hCofactorEmpty, hCopyEmpty⟩
    exact ⟨roundFinal,
      quotientInitialDivisionTimeBound M n + extraSteps,
      hRoundTime, hHalt, hState, hQuotientEmpty, hMinFacEmpty,
      hNextEmpty, hCofactorEmpty, hCopyEmpty⟩
  · rcases hRestart with
      ⟨hRestartLabel, hRestartState, hNextGtOne, hNextInvariant⟩
    obtain ⟨final, nextSteps, hNextTime, hFinalHalt, hFinalState,
        hFinalQuotientEmpty, hFinalMinFacEmpty, hFinalNextEmpty,
        hFinalCofactorEmpty, hFinalCopyScratch⟩ :=
      quotientRestartFactorization_halts_evalsInTime M
        (n / Nat.minFac n) hNextGtOne
        roundFinal.stk (quotientEmbedState M none) hNextInvariant

    obtain ⟨hRoundTimed⟩ := hRoundTime
    obtain ⟨hNextTimed⟩ := hNextTime
    let startCfg : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M) :=
      Turing.initList (highBandMinFacQuotientFinTM2 M)
        (highBandMinFacQuotientInput M n)
    let nextStart : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M) :=
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := roundFinal.stk }

    have hRoundEnd : roundFinal = nextStart := by
      have key : ∀ (r : Turing.TM2.Cfg
          (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M)
          (QuotientLiftGlobalState M))
          (a : Option (QuotientLiftGlobalLabel M))
          (b : QuotientLiftGlobalState M),
          r.l = a → r.var = b →
            r = { l := a, var := b, stk := r.stk } := by
        intro r a b h1 h2
        rcases r with ⟨l, v, st⟩
        change l = a at h1
        change v = b at h2
        subst h1
        subst h2
        rfl
      exact key roundFinal _ _ hRestartLabel hRestartState

    let hRoundRun : StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        startCfg (some roundFinal) :=
      ⟨hRoundTimed.steps, hRoundTimed.evals_in_steps⟩
    obtain ⟨hRoundRun', hRoundSteps⟩ :=
      evalsTo_cast_end hRoundRun hRoundEnd
    let hNextRun : StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        nextStart (some final) :=
      ⟨hNextTimed.steps, hNextTimed.evals_in_steps⟩
    let hAll := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      startCfg nextStart (some final) hRoundRun' hNextRun
    let roundAllowance :=
      quotientInitialDivisionTimeBound M n + extraSteps
    have hAllBound : hAll.steps ≤ roundAllowance + nextSteps := by
      calc
        hAll.steps = hNextRun.steps + hRoundRun'.steps := rfl
        _ ≤ nextSteps + roundAllowance := by
          rw [hRoundSteps]
          exact Nat.add_le_add hNextTimed.steps_le_m hRoundTimed.steps_le_m
        _ = roundAllowance + nextSteps := Nat.add_comm _ _

    refine ⟨final, roundAllowance + nextSteps, ?_,
      hFinalHalt, hFinalState, hFinalQuotientEmpty, hFinalMinFacEmpty,
      hFinalNextEmpty, hFinalCofactorEmpty, hFinalCopyScratch⟩
    exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩

end HighBandBinaryQuotientTM2InitialFactorizationTime
end ThreeTen
end DirichletDivisor
