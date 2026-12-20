module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2RestartPrepareTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2MinFacCall
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2FactorRoundTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerDividendRun

@[expose] public section

/-!
# Exact timed restart-to-factor-round bridge

Starting from a clean nonterminal restart port, this module composes:
1. the exact next-input reload and dividend-preparation trace;
2. the supplied minFac machine's actual runtime, lifted over the live
   quotient/controller stack family;
3. factor capture, alignment, width restoration, divisor transfer, and the
   compiled binary quotient execution.

The minFac return snapshot is constructed explicitly from the auxiliary
stack family present at the timed minFac input. This keeps the timed run and
the factor-round setup contract on exactly the same dependent stack family.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2RestartFactorRoundTime

open Computability
open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2MinFacCall
open HighBandBinaryQuotientTM2RestartIteration
open HighBandBinaryQuotientTM2RestartPrepareTime
open HighBandBinaryQuotientTM2FactorRoundTime
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2CompileTimeCost
open HighBandBinaryQuotientTM2SetupSourceInput

/-- Extensionality for a dependent-stack TM2 configuration. -/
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
configurations, preserving the transition count. -/
private theorem evalsTo_cast_start
    {C : Type*} {step : C → Option C} {a a' : C} {b : Option C}
    (h : StateTransition.EvalsTo step a b) (ha : a = a') :
    ∃ h' : StateTransition.EvalsTo step a' b, h'.steps = h.steps := by
  subst ha
  exact ⟨h, rfl⟩

/-- Re-index a timed execution witness along an equality of its terminal
configurations, preserving the transition count. -/
private theorem evalsTo_cast_end
    {C : Type*} {step : C → Option C} {a : C} {b b' : C}
    (h : StateTransition.EvalsTo step a (some b)) (hb : b = b') :
    ∃ h' : StateTransition.EvalsTo step a (some b'), h'.steps = h.steps := by
  subst hb
  exact ⟨h, rfl⟩

/-- Closed-form upper bound for one complete timed restart factor round. -/
noncomputable def quotientRestartFactorRoundTimeBound
    (M : HighBandMinFacMachine) (q : ℕ) (loadBits : List Bool) : ℕ :=
  ((quotientNextWord M loadBits).length + (Computability.encodeNat q).length + 2) +
    M.machine.time (Computability.encodeNat q).length +
    ((2 * (Computability.encodeNat (Nat.minFac q)).length +
        2 * ((Computability.encodeNat q).length + 1) + 4) +
      progNodeCount binaryQuotientProgram *
        ((false :: (Computability.encodeNat q).reverse).length *
            (14 * ((Computability.encodeNat q).length + 1) + 21) +
          7 * ((Computability.encodeNat q).length + 1) + 8))

/-- A clean nonterminal restart port runs the complete next factor round
with an explicit transition-time bound. The load-order word must reverse to
the canonical binary encoding of q, and the persistent cofactor stack must
contain that same encoding.

The endpoint is the actual compiled quotient-program return configuration.
This theorem includes the live restart loader, dividend preparation, the
external minFac runtime, and the timed factor setup/compiled restoring
division. It does not yet include the post-division even/odd/terminal
dispatch suffix. -/
theorem quotientRestartFactorRound_evalsInTime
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
    ∃ finalState : Option Bool,
      Nonempty (StateTransition.EvalsToInTime
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        { l := some (Sum.inr (.inl (true, true)))
          var := state
          stk := S }
        (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel
          (quotientSetupAtDivision M
            (quotientMinFacStacksOver M
              (fun i => quotientPrepareDividendRunStacks M
                (persistentControllerLiftStacks M
                  (persistentLoadInputRunStacks M
                    (persistentStacksOfQuotient M S)
                    (quotientNextWord M loadBits)))
                (Computability.encodeNat q) (Sum.inr i))
              (highBandMinFacHaltConfig M q).stk)
            (Computability.encodeNat (Nat.minFac q))
            ((Computability.encodeNat q).length + 1))
          (quotientConfig binaryQuotientProgram none finalState
            (Prog.exec binaryQuotientProgram
              (quotientControllerSourceStackView M
                (quotientSetupAtDivision M
                  (quotientMinFacStacksOver M
                    (fun i => quotientPrepareDividendRunStacks M
                      (persistentControllerLiftStacks M
                        (persistentLoadInputRunStacks M
                          (persistentStacksOfQuotient M S)
                          (quotientNextWord M loadBits)))
                      (Computability.encodeNat q) (Sum.inr i))
                    (highBandMinFacHaltConfig M q).stk)
                  (Computability.encodeNat (Nat.minFac q))
                  ((Computability.encodeNat q).length + 1)))))))
        (quotientRestartFactorRoundTimeBound M q loadBits))
      ∧ HighBandBinaryQuotientSetupStart M
          (Computability.encodeNat q)
          (Computability.encodeNat (Nat.minFac q))
          (quotientMinFacStacksOver M
            (fun i => quotientPrepareDividendRunStacks M
              (persistentControllerLiftStacks M
                (persistentLoadInputRunStacks M
                  (persistentStacksOfQuotient M S)
                  (quotientNextWord M loadBits)))
              (Computability.encodeNat q) (Sum.inr i))
            (highBandMinFacHaltConfig M q).stk) := by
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
  let c₀ := Turing.initList M.machine.tm
    (List.map M.machine.inputAlphabet.invFun cofactorBits)
  let c₁ := highBandMinFacHaltConfig M q
  let Sret : QuotientControllerGadgetStacks M :=
    quotientMinFacStacksOver M base c₁.stk

  obtain ⟨hPrep, hPrepSteps⟩ :=
    quotientRestartPrepareDividend_evalsTo
      M S state loadBits cofactorBits hQ hNext hCofactor

  have hInput₀ : S₀ (persistentInputStack M) = [] := by
    first
    | exact hMinFac M.machine.tm.k₀
    | simpa [S₀, persistentStacksOfQuotient,
        persistentInputStack, persistentControllerStack,
        persistentControllerStackAlphabet] using hMinFac M.machine.tm.k₀

  have hInputLoaded :
      S₁ (persistentInputStack M) = highBandMinFacQuotientInput M q := by
    show persistentLoadInputRunStacks M S₀ loadWord
      (persistentInputStack M) = _
    rw [persistentLoadInputRunStacks_input]
    have hLO : loadBits.reverse = Computability.encodeNat q := hLoadOrder
    simp [loadWord, hInput₀, quotientNextWord, highBandMinFacQuotientInput]
    have hrev :
        (List.map (fun bit : Bool =>
          (some (M.machine.inputAlphabet.symm bit) :
            Option (M.machine.tm.Γ M.machine.tm.k₀))) loadBits).reverse =
          List.map (some ∘ M.machine.inputAlphabet.symm)
            (Computability.encodeNat q) := by
      first
      | (rw [List.reverse_map, hLO]; rfl)
      | (rw [← List.map_reverse, hLO]; rfl)
    exact hrev

  have hOtherLoaded :
      ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₀ →
        S₁ (.inl k) = [] := by
    intro k hk
    have h0 : S₀ (.inl k) = [] := by
      first
      | exact hMinFac k
      | simpa [S₀, persistentStacksOfQuotient,
          persistentControllerStack, persistentControllerStackAlphabet] using
          hMinFac k
    have hInputNe :
        (.inl k : PersistentControllerStackIndex M) ≠
          persistentInputStack M := by
      intro h
      change Sum.inl k = Sum.inl M.machine.tm.k₀ at h
      injection h with h'
      exact hk h'
    have hNextNe :
        (.inl k : PersistentControllerStackIndex M) ≠
          persistentNextInputStack M := by
      intro h
      cases h
    calc
      S₁ (.inl k) = S₀ (.inl k) :=
        persistentLoadInputRunStacks_preserves M S₀ loadWord
          (.inl k) hInputNe hNextNe
      _ = [] := h0

  have hPreparedMinFac :
      ∀ k : M.machine.tm.K,
        SPrepared (.inl k) = (c₀.stk k).map some := by
    intro k
    show quotientPrepareDividendRunStacks M SLoaded cofactorBits
      (Sum.inl k) = List.map some (c₀.stk k)
    rw [quotientPrepareDividendRunStacks_preserves_minFac M
      SLoaded cofactorBits k]
    by_cases hk : k = M.machine.tm.k₀
    · subst k
      change S₁ (Sum.inl M.machine.tm.k₀) =
        List.map some (c₀.stk M.machine.tm.k₀)
      rw [hInputLoaded]
      rw [show c₀.stk M.machine.tm.k₀ =
        List.map M.machine.inputAlphabet.invFun cofactorBits from
          quotientInitList_input M.machine.tm _]
      rfl
    · have hEmpty : S₁ (.inl k) = [] := hOtherLoaded k hk
      have hInit : c₀.stk k = [] :=
        quotientInitList_other M.machine.tm
          (List.map M.machine.inputAlphabet.invFun cofactorBits) k hk
      change S₁ (.inl k) = List.map some (c₀.stk k)
      rw [hEmpty, hInit]
      rfl

  let prepEnd : Turing.TM2.Cfg
      (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M)
      (QuotientLiftGlobalState M) :=
    { l := some (Sum.inl M.machine.tm.main)
      var := Sum.inl M.machine.tm.initialState
      stk := SPrepared }

  have hMainCfg :
      prepEnd = quotientMinFacCfgOver M base c₀ := by
    apply tm2Cfg_ext
    · rfl
    · rfl
    · intro k
      cases k with
      | inl k =>
          simpa [quotientMinFacCfgOver, quotientMinFacStacksOver] using
            hPreparedMinFac k
      | inr i =>
          rfl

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

  have hMinFacTime := quotientMinFacCall_evals_in_time_over M base q
  let hMinFacRun :
      StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        (quotientMinFacCfgOver M base c₀)
        (some (quotientMinFacCfgOver M base c₁)) :=
    ⟨hMinFacTime.steps, hMinFacTime.evals_in_steps⟩

  obtain ⟨hMinFacStart, hMinFacStartSteps⟩ :=
    evalsTo_cast_start hMinFacRun hMainCfg.symm
  obtain ⟨hMinFacEnd, hMinFacEndSteps⟩ :=
    evalsTo_cast_end hMinFacStart hReturnCfg

  have hLoadedNext : SLoaded (nextInputBuffer M) = [] := by
    change cast (congrArg List
      (persistentControllerStackAlphabet M (.inr (false, false))))
      (S₁ (.inr (false, false))) = []
    have hn : S₁ (.inr (false, false)) = [] :=
      persistentLoadInputRunStacks_next M S₀ loadWord
    rw [hn]
    first | rfl | simp

  have hNextPrepared :
      SPrepared (nextInputBuffer M) = [] := by
    calc
      SPrepared (nextInputBuffer M) = SLoaded (nextInputBuffer M) := by
        exact HighBandBinaryQuotientTM2MinFacCall.quotientPrepareDividendRunStacks_preserves M SLoaded
          cofactorBits (nextInputBuffer M)
          (by intro h; cases h)
          (by intro h; cases h)
          (by intro h; cases h)
      _ = [] := hLoadedNext

  have hFactorFits : factorBits.length ≤ cofactorBits.length := by
    dsimp [factorBits, cofactorBits]
    rw [highBand_minFac_machine_encode_length M (Nat.minFac q),
      highBand_minFac_machine_encode_length M q]
    exact Nat.size_le_size (Nat.minFac_le hq)

  have hFactorPositive :
      0 < highBandBinaryValueLSB factorBits := by
    rw [highBandBinaryValueLSB_encodeNat]
    exact Nat.minFac_pos q

  have hNextSret : Sret (nextInputBuffer M) = [] := by
    change base (.inl (false, false)) = []
    exact hNextPrepared

  have hFactorOutput :
      Sret (quotientFactorOutputStack M) =
        quotientFactorOutputWord M factorBits := by
    calc
      Sret (quotientFactorOutputStack M) =
          (c₁.stk M.machine.tm.k₁).map some := rfl
      _ = (highBandMinFacOutput M q).map some := by
        rw [highBand_minFac_halt_output_stack]
      _ = quotientFactorOutputWord M factorBits := by
        dsimp [factorBits]
        exact (quotientFactorOutputWord_encodeNat M q).symm

  have hDividend :
      Sret (quotientStack M quotientDividendNRIndex) =
        false :: cofactorBits.reverse := by
    change SPrepared (quotientStack M quotientDividendNRIndex) =
      false :: cofactorBits.reverse
    have h :=
      quotientPrepareDividendRunStacks_dividend M SLoaded cofactorBits
    rw [show SLoaded (quotientStack M quotientDividendNRIndex) = [] by
      simp [SLoaded]] at h
    change quotientPrepareDividendRunStacks M SLoaded cofactorBits
        (quotientStack M quotientDividendNRIndex) = false :: cofactorBits.reverse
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
        List.replicate (cofactorBits.length + 1) true := by
    change SPrepared (quotientStack M quotientDividendWidthIndex) =
      List.replicate (cofactorBits.length + 1) true
    have h :=
      quotientPrepareDividendRunStacks_width M SLoaded cofactorBits
    rw [show SLoaded (quotientStack M quotientDividendWidthIndex) = [] by
      simp [SLoaded]] at h
    change quotientPrepareDividendRunStacks M SLoaded cofactorBits
        (quotientStack M quotientDividendWidthIndex) =
      List.replicate (cofactorBits.length + 1) true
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
          M SLoaded cofactorBits i hiNR hiW
      _ = [] := by simp [SLoaded]

  have hSetup :
      HighBandBinaryQuotientSetupStart M cofactorBits factorBits Sret := by
    refine
      { factorFits := hFactorFits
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

  obtain ⟨finalState, hFactorNonempty⟩ :=
    quotientSetupAndDivision_evalsInTime
      M Sret (Sum.inl M.machine.tm.initialState)
      cofactorBits factorBits hSetup
  obtain ⟨hFactorTime⟩ := hFactorNonempty

  let hFactorRun :
      StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        minFacReturn
        (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel
          (quotientSetupAtDivision M Sret factorBits (cofactorBits.length + 1))
          (quotientConfig binaryQuotientProgram none finalState
            (Prog.exec binaryQuotientProgram
              (quotientControllerSourceStackView M
                (quotientSetupAtDivision M Sret factorBits
                  (cofactorBits.length + 1))))))) :=
    ⟨hFactorTime.steps, hFactorTime.evals_in_steps⟩

  let hPrepMinFac := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr (.inl (true, true)))
      var := state
      stk := S }
    prepEnd
    (some minFacReturn)
    hPrep hMinFacEnd

  let hAll := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    { l := some (Sum.inr (.inl (true, true)))
      var := state
      stk := S }
    minFacReturn
    (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel
      (quotientSetupAtDivision M Sret factorBits (cofactorBits.length + 1))
      (quotientConfig binaryQuotientProgram none finalState
        (Prog.exec binaryQuotientProgram
          (quotientControllerSourceStackView M
            (quotientSetupAtDivision M Sret factorBits
              (cofactorBits.length + 1)))))))
    hPrepMinFac hFactorRun

  let prepCost := (quotientNextWord M loadBits).length +
    cofactorBits.length + 2
  let minFacCost := M.machine.time cofactorBits.length
  let factorCost :=
    (2 * factorBits.length + 2 * (cofactorBits.length + 1) + 4) +
      progNodeCount binaryQuotientProgram *
        ((false :: cofactorBits.reverse).length *
            (14 * (cofactorBits.length + 1) + 21) +
          7 * (cofactorBits.length + 1) + 8)

  have hPrepCastSteps : hPrep.steps = prepCost := by
    simpa [prepCost, cofactorBits] using hPrepSteps
  have hMinFacCost : hMinFacTime.steps ≤ minFacCost := by
    simpa [minFacCost, cofactorBits] using hMinFacTime.steps_le_m
  have hFactorCost : hFactorTime.steps ≤ factorCost := by
    simpa [factorCost, cofactorBits, factorBits] using hFactorTime.steps_le_m

  have hAllSteps :
      hAll.steps =
        hFactorRun.steps + (hMinFacEnd.steps + hPrep.steps) := by
    rfl

  have hAllBound :
      hAll.steps ≤ prepCost + minFacCost + factorCost := by
    rw [hAllSteps, hMinFacEndSteps, hMinFacStartSteps, hPrepCastSteps]
    calc
      hFactorRun.steps + (hMinFacTime.steps + prepCost) ≤
          factorCost + (minFacCost + prepCost) :=
        Nat.add_le_add hFactorCost
          (Nat.add_le_add hMinFacCost (le_of_eq rfl))
      _ = prepCost + minFacCost + factorCost := by omega

  have hFinalBound :
      prepCost + minFacCost + factorCost =
        quotientRestartFactorRoundTimeBound M q loadBits := by
    simp [quotientRestartFactorRoundTimeBound, prepCost, minFacCost,
      factorCost, cofactorBits, factorBits]

  refine ⟨finalState, ?_, hSetup⟩
  rw [hFinalBound] at hAllBound
  exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩

end HighBandBinaryQuotientTM2RestartFactorRoundTime
end ThreeTen
end DirichletDivisor
