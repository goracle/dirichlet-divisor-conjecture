module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2RestartFactorRoundTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2PostDivisionArithmetic
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2DispatchTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2TerminalTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2CleanupLengthBound
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2PostDivisionScratch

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
open HighBandBinaryQuotientTM2CleanupLengthBound
open HighBandBinaryQuotientTM2PostDivisionScratch
open HighBandBinaryQuotientTM2NonterminalCleanupTime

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
the actual number of additional branch transitions. The theorem also bounds
that dispatcher suffix uniformly by
2*L + 5*B(L+1) + 10 = 70*L^2 + 287*L + 260, where
L = (encodeNat q).length and B(w) = 14*w^2 + 29*w + 7. In the terminal
case the endpoint is halt; in the nonterminal cases the endpoint is the
persistent restart port. -/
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
    (hCopyScratch : S (persistentCopyScratch M) = [])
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
            final.l = some (Sum.inr (.inl (true, true))))
        ∧ (
          (final.l = none
            ∧ final.var = (highBandMinFacQuotientFinTM2 M).initialState
            ∧ Computability.encodeNat (q / Nat.minFac q) = [true]
            ∧ final.stk (factorAccumulator M) =
                quotientFactorAccumulatorPush M
                  (Computability.encodeNat (Nat.minFac q)).reverse
                  (S (factorAccumulator M))
            ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
            ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
            ∧ final.stk (nextInputBuffer M) = []
            ∧ final.stk (persistentCofactor M) = []
            ∧ final.stk (persistentCopyScratch M) = [])
          ∨ (∃ tail : List Bool,
            final.l = some (Sum.inr (.inl (true, true)))
            ∧ final.var = quotientEmbedState M none
            ∧ Computability.encodeNat (q / Nat.minFac q) = false :: tail
            ∧ (∀ i : Fin nStacks,
                final.stk (quotientStack M i) = [])
            ∧ (∀ k : M.machine.tm.K,
                final.stk (Sum.inl k) = [])
            ∧ final.stk (nextInputBuffer M) =
                quotientNextWord M (tail.reverse ++ [false])
            ∧ final.stk (persistentCofactor M) =
                quotientCofactorWord M (false :: tail)
            ∧ final.stk (factorAccumulator M) =
                quotientFactorAccumulatorPush M
                  (Computability.encodeNat (Nat.minFac q)).reverse
                  (S (factorAccumulator M)))
          ∨ (∃ bit : Bool, ∃ tail : List Bool,
            final.l = some (Sum.inr (.inl (true, true)))
            ∧ final.var = quotientEmbedState M none
            ∧ Computability.encodeNat (q / Nat.minFac q) = true :: bit :: tail
            ∧ (∀ i : Fin nStacks,
                final.stk (quotientStack M i) = [])
            ∧ (∀ k : M.machine.tm.K,
                final.stk (Sum.inl k) = [])
            ∧ final.stk (nextInputBuffer M) =
                quotientNextWord M (tail.reverse ++ [bit, true])
            ∧ final.stk (persistentCofactor M) =
                quotientCofactorWord M (true :: bit :: tail)
            ∧ final.stk (factorAccumulator M) =
                quotientFactorAccumulatorPush M
                  (Computability.encodeNat (Nat.minFac q)).reverse
                  (S (factorAccumulator M))))
        ∧ extraSteps ≤
          2 * (Computability.encodeNat q).length +
            5 * quotientDivisionStackLengthBound
              ((Computability.encodeNat q).length + 1) + 10
        ∧ final.stk (persistentCopyScratch M) =
            S (persistentCopyScratch M) := by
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

  have hCopyIndexInput :
      (.inr (true, true) : PersistentControllerStackIndex M) ≠
        persistentInputStack M := by
    intro h
    cases h
  have hCopyIndexNext :
      (.inr (true, true) : PersistentControllerStackIndex M) ≠
        persistentNextInputStack M := by
    intro h
    cases h
  have hS₀Copy :
      S₀ (.inr (true, true)) = S (persistentCopyScratch M) := by
    first
      | rfl
      | simp [S₀, persistentStacksOfQuotient,
          persistentCopyScratch, persistentControllerStack]
  have hS₁Copy :
      S₁ (.inr (true, true)) = S (persistentCopyScratch M) :=
    (persistentLoadInputRunStacks_preserves M S₀ loadWord
      (.inr (true, true)) hCopyIndexInput hCopyIndexNext).trans hS₀Copy
  have hSLoadedCopy :
      SLoaded (persistentCopyScratch M) = S (persistentCopyScratch M) := by
    change cast (congrArg List
      (persistentControllerStackAlphabet M (.inr (true, true))))
        (S₁ (.inr (true, true))) = S (persistentCopyScratch M)
    rw [hS₁Copy]
    rfl
  have hSPreparedCopy :
      SPrepared (persistentCopyScratch M) = S (persistentCopyScratch M) :=
    (HighBandBinaryQuotientTM2MinFacCall.quotientPrepareDividendRunStacks_preserves
      M SLoaded cofactorBits (persistentCopyScratch M)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)).trans hSLoadedCopy
  have hSretCopy :
      Sret (persistentCopyScratch M) = S (persistentCopyScratch M) := by
    change base (.inl (true, true)) = S (persistentCopyScratch M)
    first
      | exact hSPreparedCopy
      | simpa [base, SPrepared] using hSPreparedCopy
  have hS₄Copy :
      S₄ (persistentCopyScratch M) = S (persistentCopyScratch M) := by
    change quotientSetupAtDivision M Sret factorBits
      (cofactorBits.length + 1) (persistentCopyScratch M) =
        S (persistentCopyScratch M)
    rw [quotientSetupAtDivision_preserves_persistentCopyScratch]
    exact hSretCopy
  have hSPostCopy :
      SPost (persistentCopyScratch M) = S (persistentCopyScratch M) := by
    change S₄ (persistentCopyScratch M) = S (persistentCopyScratch M)
    exact hS₄Copy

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

  let width := cofactorBits.length + 1
  let d := highBandBinaryValueLSB factorBits
  let marks := List.replicate width true
  let dividend := false :: cofactorBits.reverse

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

  have hOutputWidth :
      (Computability.encodeNat (q / Nat.minFac q)).length ≤ width := by
    calc
      (Computability.encodeNat (q / Nat.minFac q)).length =
          (SPost (quotientStack M ⟨sOUT, by decide⟩)).length := by
            exact congrArg List.length hOut.symm
      _ = ((binaryQuotientProgram.exec source) sOUT).length := by
            exact congrArg List.length
              (quotientResultWrapperStacks_at_quotient
                M S₄ source ⟨sOUT, by decide⟩)
      _ ≤ dividend.length :=
        binaryQuotientProgram_output_length_le
          width d marks dividend source hInput
      _ = width := by simp [dividend, width]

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

  have hSretCofactor :
      Sret (persistentCofactor M) = [] := by
    change quotientPrepareDividendRunStacks M SLoaded cofactorBits
      (persistentCofactor M) = []
    exact quotientPrepareDividendRunStacks_cofactor M SLoaded cofactorBits

  have hAccumulator₀ :
      S₀ (.inr (false, true)) = S (factorAccumulator M) := by
    first
    | rfl
    | simp [S₀, persistentStacksOfQuotient,
        persistentControllerStack, factorAccumulator]

  have hAccumulatorInputNe :
      (.inr (false, true) : PersistentControllerStackIndex M) ≠
        persistentInputStack M := by
    intro h
    cases h

  have hAccumulatorNextNe :
      (.inr (false, true) : PersistentControllerStackIndex M) ≠
        persistentNextInputStack M := by
    intro h
    cases h

  have hAccumulatorLoaded :
      S₁ (.inr (false, true)) = S (factorAccumulator M) :=
    (persistentLoadInputRunStacks_preserves M S₀ loadWord
      (.inr (false, true)) hAccumulatorInputNe hAccumulatorNextNe).trans
      hAccumulator₀

  have hLoadedAccumulator :
      SLoaded (factorAccumulator M) = S (factorAccumulator M) := by
    change cast (congrArg List
      (persistentControllerStackAlphabet M (.inr (false, true))))
      (S₁ (.inr (false, true))) = S (factorAccumulator M)
    rw [hAccumulatorLoaded]
    rfl

  have hPreparedAccumulator :
      SPrepared (factorAccumulator M) = S (factorAccumulator M) := by
    exact
      (HighBandBinaryQuotientTM2MinFacCall.quotientPrepareDividendRunStacks_preserves M SLoaded cofactorBits
        (factorAccumulator M)
        (by intro h; cases h)
        (by intro h; cases h)
        (by intro h; cases h)).trans hLoadedAccumulator

  have hSretAccumulator :
      Sret (factorAccumulator M) = S (factorAccumulator M) := by
    change base (.inl (false, true)) = S (factorAccumulator M)
    first
      | exact hPreparedAccumulator
      | simpa [base, SPrepared] using hPreparedAccumulator

  have hOther :
      ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₁ →
        Sret (Sum.inl k) = [] := by
    intro k hk
    have h := highBand_minFac_halt_other_stack_empty M q k hk
    first
      | (show quotientMinFacStacksOver M base c₁.stk (Sum.inl k) = []
         simp only [quotientMinFacStacksOver]
         exact h)
      | (simp [Sret, quotientMinFacStacksOver]
         exact h)
      | simp [Sret, quotientMinFacStacksOver, c₁, h]

  have hCofactorSetup :
      S₄ (persistentCofactor M) = [] := by
    calc
      S₄ (persistentCofactor M) =
          Sret (persistentCofactor M) :=
        quotientSetupAtDivision_preserves_persistentCofactor
          M Sret factorBits width
      _ = [] := hSretCofactor

  have hAccumulatorSetup :
      S₄ (factorAccumulator M) =
        quotientFactorAccumulatorPush M factorBits.reverse
          (S (factorAccumulator M)) := by
    calc
      S₄ (factorAccumulator M) =
          quotientSaveFactorRunStacks M Sret factorBits
            (factorAccumulator M) :=
        quotientSetupAtDivision_factorAccumulator M Sret factorBits width
      _ = quotientFactorAccumulatorPush M factorBits.reverse
            (Sret (factorAccumulator M)) :=
        quotientSaveFactorRunStacks_accumulator M Sret factorBits
      _ = quotientFactorAccumulatorPush M factorBits.reverse
            (S (factorAccumulator M)) := by
        rw [hSretAccumulator]

  have hSPostAccumulator :
      SPost (factorAccumulator M) = S₄ (factorAccumulator M) := by
    first
      | rfl
      | simp [SPost, quotientResultWrapperStacks, quotientLiftStacksOver,
          factorAccumulator]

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

    have hTerminalCleanupBounds :=
      quotientResultWrapperStacks_fiveCleanupStackLengths_le
        M S₄ source width d marks dividend hInput
        (by simp [dividend, width])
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

    obtain ⟨hBranch', hBranchCastSteps⟩ :=
      evalsTo_cast_end hBranch (by rfl)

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

    have hTerminalAccumulator :
        terminalFinal.stk (factorAccumulator M) =
          quotientFactorAccumulatorPush M factorBits.reverse
            (S (factorAccumulator M)) := by
      calc
        terminalFinal.stk (factorAccumulator M) = SPost (factorAccumulator M) := by
          simpa [terminalFinal] using
            quotientTerminalCleanupSnapshot_preserves_factorAccumulator M SPost
        _ = S₄ (factorAccumulator M) := hSPostAccumulator
        _ = quotientFactorAccumulatorPush M factorBits.reverse
              (S (factorAccumulator M)) := hAccumulatorSetup
    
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
        (simp only [terminalFinal, quotientOneTerminalDispatchStacks]
         repeat
           first
             | exact Function.update_self _ _ _
             | (refine (Function.update_of_ne ?_ _ _).trans ?_
                · first
                    | simp [nextInputBuffer, quotientStack, persistentCopyScratch,
                        persistentCofactor, factorAccumulator]
                    | (intro h; cases h))
         all_goals
           first
             | assumption
             | simp [quotientStack, sW, sCNT, sNR, sD, sR, sNT, sPREV,
                 sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN,
                 hCNT, hTMP, hNT, hPREV, hBOR, hDT, hS, hX, hQ, hQMSB])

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
        simp only [terminalFinal, quotientOneTerminalDispatchStacks]
        repeat
          first
            | exact Function.update_self _ _ _
            | (refine (Function.update_of_ne ?_ _ _).trans ?_
               · first
                  | simp [nextInputBuffer, quotientStack, persistentCopyScratch,
                      persistentCofactor, factorAccumulator]
                  | (intro h; cases h))
        all_goals rfl
      rw [hPreserves]
      exact hMinFacPostEmpty k

    have hCofactorPostEmpty :
        SPost (persistentCofactor M) = [] := by
      change S₄ (persistentCofactor M) = []
      exact hCofactorSetup

    have hCofactorFinalEmpty :
        terminalFinal.stk (persistentCofactor M) = [] := by
      have hPres : terminalFinal.stk (persistentCofactor M) =
          SPost (persistentCofactor M) := by
        simp only [terminalFinal, quotientOneTerminalDispatchStacks]
        repeat
          first
            | exact Function.update_self _ _ _
            | (refine (Function.update_of_ne ?_ _ _).trans ?_
               · first
                  | simp [nextInputBuffer, quotientStack, persistentCopyScratch,
                      persistentCofactor, factorAccumulator]
                  | (intro h; cases h))
        all_goals rfl
      rw [hPres]
      exact hCofactorPostEmpty

    have hNextFinalEmpty :
        terminalFinal.stk (nextInputBuffer M) = [] := by
      first
        | simp [terminalFinal, hNextPost, nextInputBuffer]
        | (simp only [terminalFinal]
           exact Function.update_self _ _ _)

    have hCopyFinalEmpty :
        terminalFinal.stk (persistentCopyScratch M) = [] := by
      have hTerminalCopy :
          terminalFinal.stk (persistentCopyScratch M) =
            SPost (persistentCopyScratch M) := by
        simp only [terminalFinal, quotientOneTerminalDispatchStacks]
        repeat
          first
            | exact Function.update_self _ _ _
            | (refine (Function.update_of_ne ?_ _ _).trans ?_
               · first
                  | simp [nextInputBuffer, quotientStack, persistentCopyScratch,
                      persistentCofactor, factorAccumulator]
                  | (intro h; cases h))
        all_goals rfl
      rw [hTerminalCopy]
      exact hSPostCopyScratch

    have hBranch'Bound :
        hBranch'.steps ≤
          2 * cofactorBits.length +
            5 * quotientDivisionStackLengthBound width + 10 := by
      rw [hBranchCastSteps]
      omega

    refine ⟨terminalFinal, hBranch'.steps, ?_, Or.inl rfl, ?_, ?_⟩
    · exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩
    · exact Or.inl ⟨rfl, rfl, hterminal, hTerminalAccumulator,
        hQuotientFinalEmpty, hMinFacFinalEmpty,
        hNextFinalEmpty, hCofactorFinalEmpty, hCopyFinalEmpty⟩
    · refine ⟨by simpa [cofactorBits, width] using hBranch'Bound, ?_⟩
      have hTerminalCopy :
          terminalFinal.stk (persistentCopyScratch M) =
            SPost (persistentCopyScratch M) := by
        simp only [terminalFinal, quotientOneTerminalDispatchStacks]
        repeat
          first
            | exact Function.update_self _ _ _
            | (refine (Function.update_of_ne ?_ _ _).trans ?_
               · first
                  | simp [nextInputBuffer, quotientStack, persistentCopyScratch,
                      persistentCofactor, factorAccumulator]
                  | (intro h; cases h))
        all_goals rfl
      exact hTerminalCopy.trans hSPostCopy

  · rcases heven with ⟨tail, hEncoding⟩
    have hOutEven :
        SPost (quotientStack M ⟨sOUT, by decide⟩) = false :: tail := by
      rw [hOut, hEncoding]
    let Sdispatch :=
      quotientEvenNonterminalDispatchStacks M SPost tail
    have hOut' :
        Sdispatch (quotientStreamOutStack M) = tail :=
      quotientEvenNonterminalDispatchStacks_out M SPost tail
    have hScratch' :
        Sdispatch (quotientStreamScratchStack M) = [false] :=
      quotientEvenNonterminalDispatchStacks_scratch M SPost tail
    have hTailLength : tail.length ≤ cofactorBits.length := by
      have h := hOutputWidth
      rw [hEncoding] at h
      simp only [List.length_cons] at h
      dsimp [width] at h
      omega
    obtain ⟨hPrefix, hPrefixSteps⟩ :=
      quotientEvenDispatch_evalsTo M (quotientReturnState M)
        SPost tail hOutEven hNextPost hQPost
    obtain ⟨hSuffix, hSuffixSteps⟩ :=
      quotientNonterminalRestartSuffix_evalsTo M Sdispatch (some false)
        tail [false] hOut' hScratch'
    let hBranch := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientReturnState M
        stk := SPost }
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some false)
        stk := Sdispatch }
      (some
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M Sdispatch tail [false] })
      hPrefix hSuffix
    have hBranchFacts :
        hPrefix.steps = 1 ∧ hBranch.steps = hSuffix.steps + hPrefix.steps := by
      exact ⟨hPrefixSteps, rfl⟩
    have hEvenBase :=
      quotientEvenDispatch_fiveCleanupStackLengths_le
        M S₄ source width d marks dividend tail hInput
        (by simp [dividend, width])
    have hEvenCleanup :=
      quotientFiveCleanupStackLengths_stream_restore_of_bounds
        M Sdispatch width tail [false] hEvenBase
    have hSuffixBound :
        hSuffix.steps ≤
          2 * cofactorBits.length +
            5 * quotientDivisionStackLengthBound width + 9 := by
      dsimp at hEvenCleanup
      obtain ⟨hc1, hc2, hc3, hc4, hc5⟩ := hEvenCleanup
      have hl : (tail.reverse ++ [false]).length = tail.length + 1 := by simp
      rw [hSuffixSteps, hl]
      omega
    have hBranchBound :
        hBranch.steps ≤
          2 * cofactorBits.length +
            5 * quotientDivisionStackLengthBound width + 10 := by
      rw [hBranchFacts.2]
      omega

    let evenFinal : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M) :=
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientEvenNonterminalDispatchStacks M SPost tail) tail [false] }

    obtain ⟨hBranch', hBranchCastSteps⟩ :=
      evalsTo_cast_end hBranch (by rfl)
    have hBranch'Bound :
        hBranch'.steps ≤
          2 * cofactorBits.length +
            5 * quotientDivisionStackLengthBound width + 10 := by
      rw [hBranchCastSteps]
      exact hBranchBound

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

    have hFull :=
      quotientEvenNonterminalRestartResultStacks_allMachineWorkEmpty
        M Sret factorBits width d marks dividend tail hInput hOther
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
    have hEvenAccumulator :
        evenFinal.stk (factorAccumulator M) =
          quotientFactorAccumulatorPush M factorBits.reverse
            (S (factorAccumulator M)) := by
      calc
        evenFinal.stk (factorAccumulator M) =
            quotientNonterminalRestartResultStacks M
              (quotientEvenNonterminalDispatchStacks M SPost tail)
              tail [false] (factorAccumulator M) := rfl
        _ = quotientEvenNonterminalDispatchStacks M SPost tail
              (factorAccumulator M) :=
          quotientNonterminalRestartResultStacks_preserves_factorAccumulator
            M (quotientEvenNonterminalDispatchStacks M SPost tail)
              tail [false]
        _ = SPost (factorAccumulator M) :=
          quotientEvenNonterminalDispatchStacks_preserves_factorAccumulator
            M SPost tail
        _ = S₄ (factorAccumulator M) := hSPostAccumulator
        _ = quotientFactorAccumulatorPush M factorBits.reverse
              (S (factorAccumulator M)) := hAccumulatorSetup

    refine ⟨evenFinal, hBranch'.steps, ?_, Or.inr rfl, ?_, ?_⟩
    · exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩
    · exact Or.inr (Or.inl ⟨tail, rfl, rfl, hEncoding,
        hEvenQuotientEmpty, hEvenMinFacEmpty, hEvenNext,
        hEvenCofactor, hEvenAccumulator⟩)
    · refine ⟨by simpa [cofactorBits, width] using hBranch'Bound, ?_⟩
      have hDispatchCopy :=
        quotientEvenNonterminalDispatchStacks_preserves_copyScratch
          M SPost tail
      have hFinalCopy :
          evenFinal.stk (persistentCopyScratch M) =
            SPost (persistentCopyScratch M) := by
        calc
          evenFinal.stk (persistentCopyScratch M) =
              quotientNonterminalRestartResultStacks M Sdispatch tail [false]
                (persistentCopyScratch M) := rfl
          _ = Sdispatch (persistentCopyScratch M) :=
            quotientNonterminalRestartResultStacks_preserves_copyScratch
              M Sdispatch tail [false]
          _ = SPost (persistentCopyScratch M) := hDispatchCopy
      exact hFinalCopy.trans hSPostCopy

  · rcases hodd with ⟨bit, tail, hEncoding⟩
    have hOutOdd :
        SPost (quotientStack M ⟨sOUT, by decide⟩) = true :: bit :: tail := by
      rw [hOut, hEncoding]
    let Sdispatch :=
      quotientOddAfterSecondScratchPush M SPost bit tail
    have hOut' :
        Sdispatch (quotientStreamOutStack M) = tail :=
      quotientOddAfterSecondScratchPush_output M SPost bit tail
    have hScratch' :
        Sdispatch (quotientStreamScratchStack M) = [bit, true] :=
      quotientOddAfterSecondScratchPush_scratch M SPost bit tail hQPost
    have hTailLength : tail.length ≤ cofactorBits.length := by
      have h := hOutputWidth
      rw [hEncoding] at h
      simp only [List.length_cons] at h
      dsimp [width] at h
      omega
    obtain ⟨hPrefix, hPrefixSteps⟩ :=
      quotientOddDispatch_evalsTo M (quotientReturnState M)
        SPost bit tail hOutOdd hNextPost hQPost
    obtain ⟨hSuffix, hSuffixSteps⟩ :=
      quotientNonterminalRestartSuffix_evalsTo M Sdispatch (some bit)
        tail [bit, true] hOut' hScratch'
    let hBranch := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientReturnState M
        stk := SPost }
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := Sdispatch }
      (some
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M Sdispatch tail [bit, true] })
      hPrefix hSuffix
    have hBranchFacts :
        hPrefix.steps = 1 ∧ hBranch.steps = hSuffix.steps + hPrefix.steps := by
      exact ⟨hPrefixSteps, rfl⟩
    have hOddBase :=
      quotientOddDispatch_fiveCleanupStackLengths_le
        M S₄ source width d marks dividend hInput
        (by simp [dividend, width]) bit tail
    have hOddCleanup :=
      quotientFiveCleanupStackLengths_stream_restore_of_bounds
        M Sdispatch width tail [bit, true] hOddBase
    have hSuffixBound :
        hSuffix.steps ≤
          2 * cofactorBits.length +
            5 * quotientDivisionStackLengthBound width + 9 := by
      dsimp at hOddCleanup
      obtain ⟨hc1, hc2, hc3, hc4, hc5⟩ := hOddCleanup
      have hl : (tail.reverse ++ [bit, true]).length = tail.length + 2 := by simp
      rw [hSuffixSteps, hl]
      omega
    have hBranchBound :
        hBranch.steps ≤
          2 * cofactorBits.length +
            5 * quotientDivisionStackLengthBound width + 10 := by
      rw [hBranchFacts.2]
      omega

    let oddFinal : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M) :=
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := quotientNonterminalRestartResultStacks M
          (quotientOddAfterSecondScratchPush M SPost bit tail) tail [bit, true] }

    obtain ⟨hBranch', hBranchCastSteps⟩ :=
      evalsTo_cast_end hBranch (by rfl)
    have hBranch'Bound :
        hBranch'.steps ≤
          2 * cofactorBits.length +
            5 * quotientDivisionStackLengthBound width + 10 := by
      rw [hBranchCastSteps]
      exact hBranchBound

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

    have hFull :=
      quotientOddNonterminalRestartResultStacks_allMachineWorkEmpty
        M Sret factorBits width d marks dividend bit tail hInput hOther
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
    have hOddAccumulator :
        oddFinal.stk (factorAccumulator M) =
          quotientFactorAccumulatorPush M factorBits.reverse
            (S (factorAccumulator M)) := by
      calc
        oddFinal.stk (factorAccumulator M) =
            quotientNonterminalRestartResultStacks M
              (quotientOddAfterSecondScratchPush M SPost bit tail)
              tail [bit, true] (factorAccumulator M) := rfl
        _ = quotientOddAfterSecondScratchPush M SPost bit tail
              (factorAccumulator M) :=
          quotientNonterminalRestartResultStacks_preserves_factorAccumulator
            M (quotientOddAfterSecondScratchPush M SPost bit tail)
              tail [bit, true]
        _ = SPost (factorAccumulator M) :=
          quotientOddAfterSecondScratchPush_preserves_factorAccumulator
            M SPost bit tail
        _ = S₄ (factorAccumulator M) := hSPostAccumulator
        _ = quotientFactorAccumulatorPush M factorBits.reverse
              (S (factorAccumulator M)) := hAccumulatorSetup

    refine ⟨oddFinal, hBranch'.steps, ?_, Or.inr rfl, ?_, ?_⟩
    · exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩
    · exact Or.inr (Or.inr ⟨bit, tail, rfl, rfl, hEncoding,
        hOddQuotientEmpty, hOddMinFacEmpty, hOddNext,
        hOddCofactor, hOddAccumulator⟩)
    · refine ⟨by simpa [cofactorBits, width] using hBranch'Bound, ?_⟩
      have hDispatchCopy :=
        quotientOddAfterSecondScratchPush_preserves_copyScratch
          M SPost bit tail
      have hFinalCopy :
          oddFinal.stk (persistentCopyScratch M) =
            SPost (persistentCopyScratch M) := by
        calc
          oddFinal.stk (persistentCopyScratch M) =
              quotientNonterminalRestartResultStacks M Sdispatch tail [bit, true]
                (persistentCopyScratch M) := rfl
          _ = Sdispatch (persistentCopyScratch M) :=
            quotientNonterminalRestartResultStacks_preserves_copyScratch
              M Sdispatch tail [bit, true]
          _ = SPost (persistentCopyScratch M) := hDispatchCopy
      exact hFinalCopy.trans hSPostCopy

end HighBandBinaryQuotientTM2RestartFactorRoundDispatchTime
end ThreeTen
end DirichletDivisor
