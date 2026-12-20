module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2InitialPreludeTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2MinFacCall
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2FactorRoundTime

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
time bound. Thus the wrapper overhead before the minFac-return port is
exactly 3L+3. For positive n, the same endpoint also carries the complete
factor/dividend setup contract required by the timed restoring-division call.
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
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2FactorRoundTime
open HighBandBinaryQuotientTM2SetupSourceInput
open HighBandBinaryQuotientTM2CompileTimeCost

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
          3 * (Computability.encodeNat n).length + 3))
      ∧ (0 < n → HighBandBinaryQuotientSetupStart M
          (Computability.encodeNat n)
          (Computability.encodeNat (Nat.minFac n))
          (quotientMinFacStacksOver M base
            (highBandMinFacHaltConfig M n).stk))
      ∧ (quotientMinFacStacksOver M base
            (highBandMinFacHaltConfig M n).stk) (persistentCofactor M) = []
      ∧ base (.inl (true, true)) = [] := by
  classical
  let bits := Computability.encodeNat n
  obtain ⟨Sfinal, hPrelude, hPreludeSteps, hInput, hCofactor,
    hScratch, hNextEmpty, _hAccumulator, hOtherMinFac⟩ :=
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

  have hScratch₀ : S₀ (persistentCopyScratch M) = [] := by
    simpa [S₀, persistentControllerLiftStacks,
      persistentCopyScratch] using hScratch
  have hScratchPrepared :
      S₁ (persistentCopyScratch M) = [] := by
    calc
      S₁ (persistentCopyScratch M) = S₀ (persistentCopyScratch M) :=
        HighBandBinaryQuotientTM2MinFacCall.quotientPrepareDividendRunStacks_preserves M S₀ bits
          (persistentCopyScratch M)
          (by intro h; cases h)
          (by intro h; cases h)
          (by intro h; cases h)
      _ = [] := hScratch₀
  have hBaseCopyScratch : base (.inl (true, true)) = [] := by
    change S₁ (Sum.inr (Sum.inl (true, true))) = []
    exact hScratchPrepared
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

  let SLoaded : QuotientControllerGadgetStacks M := S₀
  let SPrepared : QuotientControllerGadgetStacks M :=
    quotientPrepareDividendRunStacks M SLoaded bits
  let factorBits := Computability.encodeNat (Nat.minFac n)
  let c₁ := highBandMinFacHaltConfig M n
  let Sret : QuotientControllerGadgetStacks M :=
    quotientMinFacStacksOver M base c₁.stk

  have hLoadedNext : SLoaded (nextInputBuffer M) = [] := by
    change cast (congrArg List
      (persistentControllerStackAlphabet M (.inr (false, false))))
      (Sfinal (.inr (false, false))) = []
    rw [hNextEmpty]
    rfl

  have hNextPrepared : SPrepared (nextInputBuffer M) = [] := by
    calc
      SPrepared (nextInputBuffer M) = SLoaded (nextInputBuffer M) := by
        exact HighBandBinaryQuotientTM2MinFacCall.quotientPrepareDividendRunStacks_preserves
          M SLoaded bits (nextInputBuffer M)
          (by intro h; cases h)
          (by intro h; cases h)
          (by intro h; cases h)
      _ = [] := hLoadedNext

  have hFactorFits (hn : 0 < n) :
      factorBits.length ≤ bits.length := by
    dsimp [factorBits, bits]
    rw [highBand_minFac_machine_encode_length M (Nat.minFac n),
      highBand_minFac_machine_encode_length M n]
    exact Nat.size_le_size (Nat.minFac_le hn)

  have hFactorPositive :
      0 < highBandBinaryValueLSB factorBits := by
    rw [highBandBinaryValueLSB_encodeNat]
    exact Nat.minFac_pos n

  have hNextSret : Sret (nextInputBuffer M) = [] := by
    change base (.inl (false, false)) = []
    exact hNextPrepared

  have hFactorOutput :
      Sret (quotientFactorOutputStack M) =
        quotientFactorOutputWord M factorBits := by
    calc
      Sret (quotientFactorOutputStack M) =
          (c₁.stk M.machine.tm.k₁).map some := rfl
      _ = (highBandMinFacOutput M n).map some := by
        rw [highBand_minFac_halt_output_stack]
      _ = quotientFactorOutputWord M factorBits := by
        dsimp [factorBits]
        exact (quotientFactorOutputWord_encodeNat M n).symm

  have hDividend :
      Sret (quotientStack M quotientDividendNRIndex) =
        false :: bits.reverse := by
    change SPrepared (quotientStack M quotientDividendNRIndex) =
      false :: bits.reverse
    have h :=
      quotientPrepareDividendRunStacks_dividend M SLoaded bits
    rw [show SLoaded (quotientStack M quotientDividendNRIndex) = [] by
      simp [SLoaded, S₀]] at h
    change quotientPrepareDividendRunStacks M SLoaded bits
        (quotientStack M quotientDividendNRIndex) = false :: bits.reverse
    first
      | exact h
      | (refine h.trans ?_
         first
           | rfl
           | (simp [quotientDividendWord]; done)
           | (simp [quotientDividendWord]
              exact congrArg (List.cons false) (List.append_nil _))
           | (simp [quotientDividendWord]; rfl))

  have hWidth :
      Sret (quotientStack M quotientDividendWidthIndex) =
        List.replicate (bits.length + 1) true := by
    change SPrepared (quotientStack M quotientDividendWidthIndex) =
      List.replicate (bits.length + 1) true
    have h :=
      quotientPrepareDividendRunStacks_width M SLoaded bits
    rw [show SLoaded (quotientStack M quotientDividendWidthIndex) = [] by
      simp [SLoaded, S₀]] at h
    change quotientPrepareDividendRunStacks M SLoaded bits
        (quotientStack M quotientDividendWidthIndex) =
      List.replicate (bits.length + 1) true
    first
      | exact h
      | (refine h.trans ?_
         first
           | rfl
           | (simp [quotientWidthWord]; done)
           | (simp [quotientWidthWord]; rfl))

  have hScratch :
      ∀ i : Fin nStacks,
        i ≠ quotientDividendNRIndex →
        i ≠ quotientDividendWidthIndex →
        Sret (quotientStack M i) = [] := by
    intro i hiNR hiW
    change SPrepared (quotientStack M i) = []
    calc
      SPrepared (quotientStack M i) =
          SLoaded (quotientStack M i) :=
        quotientPrepareDividendRunStacks_preserves_quotientStack
          M SLoaded bits i hiNR hiW
      _ = [] := by simp [SLoaded, S₀]

  have hSetup (hn : 0 < n) :
      HighBandBinaryQuotientSetupStart M bits factorBits Sret := by
    refine
      { factorFits := hFactorFits hn
        factorPositive := hFactorPositive
        nextInputEmpty := hNextSret
        factorOutput := hFactorOutput
        dividend := hDividend
        width := hWidth
        divisorEmpty := hScratch quotientAlignDivisorIndex (by decide) (by decide)
        factorBufferEmpty := hScratch quotientFactorQIndex (by decide) (by decide)
        factorCountEmpty := hScratch quotientFactorCountIndex (by decide) (by decide)
        stashEmpty := hScratch quotientAlignStashIndex (by decide) (by decide)
        remainderEmpty := hScratch ⟨sR, by decide⟩ (by decide) (by decide)
        temporaryEmpty := hScratch ⟨sTMP, by decide⟩ (by decide) (by decide)
        dividendCopyEmpty := hScratch ⟨sNT, by decide⟩ (by decide) (by decide)
        previousBitEmpty := hScratch ⟨sPREV, by decide⟩ (by decide) (by decide)
        borrowEmpty := hScratch ⟨sBOR, by decide⟩ (by decide) (by decide)
        differenceEmpty := hScratch ⟨sDT, by decide⟩ (by decide) (by decide)
        shiftedEmpty := hScratch ⟨sS, by decide⟩ (by decide) (by decide)
        candidateEmpty := hScratch ⟨sX, by decide⟩ (by decide) (by decide)
        quotientMSBEmpty := hScratch ⟨sQMSB, by decide⟩ (by decide) (by decide)
        outputEmpty := hScratch ⟨sOUT, by decide⟩ (by decide) (by decide)
        seenEmpty := hScratch ⟨sSEEN, by decide⟩ (by decide) (by decide) }

  have hSretCofactor : Sret (persistentCofactor M) = [] := by
    change quotientPrepareDividendRunStacks M SLoaded bits
      (persistentCofactor M) = []
    exact quotientPrepareDividendRunStacks_cofactor M SLoaded bits

  refine ⟨base, ?_, ?_, ?_, hBaseCopyScratch⟩
  · exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩
  · intro hn
    simpa [Sret, factorBits, bits, c₁] using hSetup hn
  · exact hSretCofactor

/-- Starting at the actual public finite-machine input, run the initial
persistent-input prelude, dividend preparation, minFac call, factor capture,
divisor setup, and the compiled binary quotient program. This is the first
complete timed quotient execution; the dispatcher suffix and later restart
rounds are separate. -/
theorem quotientInitialToDivisionReturn_evalsInTime
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n) :
    ∃ base : QuotientAuxStackFamily M,
      ∃ finalState : Option Bool,
        Nonempty (StateTransition.EvalsToInTime
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n))
        (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel
          (quotientSetupAtDivision M
            (quotientMinFacStacksOver M
              (base)
              (highBandMinFacHaltConfig M n).stk)
            (Computability.encodeNat (Nat.minFac n))
            ((Computability.encodeNat n).length + 1))
          (quotientConfig binaryQuotientProgram none finalState
            (Prog.exec binaryQuotientProgram
              (quotientControllerSourceStackView M
                (quotientSetupAtDivision M
                  (quotientMinFacStacksOver M
                    (base)
                    (highBandMinFacHaltConfig M n).stk)
                  (Computability.encodeNat (Nat.minFac n))
                  ((Computability.encodeNat n).length + 1)))))))
        ((M.machine.time (Computability.encodeNat n).length +
            3 * (Computability.encodeNat n).length + 3) +
          ((2 * (Computability.encodeNat (Nat.minFac n)).length +
              2 * ((Computability.encodeNat n).length + 1) + 4) +
            progNodeCount binaryQuotientProgram *
              ((false :: (Computability.encodeNat n).reverse).length *
                (14 * ((Computability.encodeNat n).length + 1) + 21) +
                7 * ((Computability.encodeNat n).length + 1) + 8))))
      ∧ HighBandBinaryQuotientSetupStart M
          (Computability.encodeNat n)
          (Computability.encodeNat (Nat.minFac n))
          (quotientMinFacStacksOver M base
            (highBandMinFacHaltConfig M n).stk)
      ∧ quotientMinFacStacksOver M base
          (highBandMinFacHaltConfig M n).stk
          (persistentCofactor M) = []
      ∧ base (.inl (true, true)) = [] := by
  classical
  obtain ⟨base, hInitialNonempty, hSetup, hSretCofactor₀,
    hBaseCopyScratch⟩ :=
    quotientInitialToMinFacReturn_evalsInTime M n
  have hInitialSetup := hSetup hn
  let cofactorBits := Computability.encodeNat n
  let factorBits := Computability.encodeNat (Nat.minFac n)
  let c₁ := highBandMinFacHaltConfig M n
  let Sret : QuotientControllerGadgetStacks M :=
    quotientMinFacStacksOver M base c₁.stk
  let minFacReturn : Turing.TM2.Cfg
      (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M)
      (QuotientLiftGlobalState M) :=
    { l := some (Sum.inr quotientControllerMinFacReturnLabel)
      var := Sum.inl M.machine.tm.initialState
      stk := Sret }

  have hReturnCfg :
      quotientMinFacCfgOver M base c₁ = minFacReturn := by
    apply tm2Cfg_ext
    · simp [quotientMinFacCfgOver, minFacReturn, c₁]
    · simp [quotientMinFacCfgOver, minFacReturn, c₁]
    · intro k
      cases k <;> rfl

  obtain ⟨hInitialTimed⟩ := hInitialNonempty
  let hInitialRun :
      StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n))
        (some minFacReturn) := by
    rw [← hReturnCfg]
    exact ⟨hInitialTimed.steps, hInitialTimed.evals_in_steps⟩

  obtain ⟨finalState, hFactorNonempty⟩ :=
    quotientSetupAndDivision_evalsInTime
      M Sret (Sum.inl M.machine.tm.initialState)
      cofactorBits factorBits hInitialSetup
  obtain ⟨hFactorTimed⟩ := hFactorNonempty

  let divisionFinal : Turing.TM2.Cfg
      (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M)
      (QuotientLiftGlobalState M) :=
    quotientLiftCfgOver M quotientControllerDivisionReturnLabel
      (quotientSetupAtDivision M Sret factorBits (cofactorBits.length + 1))
      (quotientConfig binaryQuotientProgram none finalState
        (Prog.exec binaryQuotientProgram
          (quotientControllerSourceStackView M
            (quotientSetupAtDivision M Sret factorBits
              (cofactorBits.length + 1)))))

  let hFactorRun :
      StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        minFacReturn (some divisionFinal) :=
    ⟨hFactorTimed.steps, hFactorTimed.evals_in_steps⟩

  let hAll := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    (Turing.initList (highBandMinFacQuotientFinTM2 M)
      (highBandMinFacQuotientInput M n))
    minFacReturn (some divisionFinal) hInitialRun hFactorRun

  let factorBound :=
    (2 * factorBits.length + 2 * (cofactorBits.length + 1) + 4) +
      progNodeCount binaryQuotientProgram *
        ((false :: cofactorBits.reverse).length *
          (14 * (cofactorBits.length + 1) + 21) +
          7 * (cofactorBits.length + 1) + 8)
  let initialBound :=
    M.machine.time cofactorBits.length + 3 * cofactorBits.length + 3

  have hAllBound : hAll.steps ≤ initialBound + factorBound := by
    calc
      hAll.steps = hFactorRun.steps + hInitialRun.steps := rfl
      _ ≤ factorBound + initialBound :=
        Nat.add_le_add hFactorTimed.steps_le_m hInitialTimed.steps_le_m
      _ = initialBound + factorBound := Nat.add_comm _ _

  have hInitialBound :
      initialBound =
        M.machine.time (Computability.encodeNat n).length +
          3 * (Computability.encodeNat n).length + 3 := rfl
  have hFactorBound :
      factorBound =
        ((2 * (Computability.encodeNat (Nat.minFac n)).length +
            2 * ((Computability.encodeNat n).length + 1) + 4) +
          progNodeCount binaryQuotientProgram *
            ((false :: (Computability.encodeNat n).reverse).length *
              (14 * ((Computability.encodeNat n).length + 1) + 21) +
              7 * ((Computability.encodeNat n).length + 1) + 8)) := rfl

  have hSretCofactor : Sret (persistentCofactor M) = [] := hSretCofactor₀

  refine ⟨base, finalState, ?_, ?_, ?_, hBaseCopyScratch⟩
  · rw [hInitialBound, hFactorBound] at hAllBound
    exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩
  · simpa [Sret, factorBits, cofactorBits, c₁] using hInitialSetup
  · simpa [Sret, c₁] using hSretCofactor

end HighBandBinaryQuotientTM2InitialCallTime
end ThreeTen
end DirichletDivisor
