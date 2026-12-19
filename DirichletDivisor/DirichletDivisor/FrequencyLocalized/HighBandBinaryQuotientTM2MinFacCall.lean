module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2FactorRound
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientFactorFit

@[expose] public section

/-!
# Run the actual minFac call across a prepared quotient wrapper

The factor-round theorem begins at the minFac-return port. This module proves
that the combined TM2 table can reach that port from the dividend-preparation
entry while preserving the already-prepared quotient stacks.

The key technical point is that the original minFac subroutine must be lifted
over an arbitrary live wrapper-stack family. The earlier empty-wrapper lift
is not sufficient here, because the dividend and width stacks must survive
the minFac call unchanged.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2MinFacCall

open Computability
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientExec
open HighBandBinaryQuotientTM2FactorRound
open HighBandBinaryQuotientTM2SetupSourceInput
open HighBandBinaryQuotientTM2PostDivisionArithmetic
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2Compiler

/-- The auxiliary (non-minFac) part of the combined quotient/minFac stack
family. -/
abbrev QuotientAuxStackFamily (M : HighBandMinFacMachine) :=
  ∀ i : HighBandMinFacQuotientAuxIndex,
    List (HighBandMinFacQuotientAuxAlphabet M i)

/-- Lift an arbitrary original minFac stack family over a live quotient
wrapper. The minFac symbols are wrapped in some; every auxiliary wrapper
stack is copied verbatim. -/
def quotientMinFacStacksOver
    (M : HighBandMinFacMachine)
    (base : QuotientAuxStackFamily M)
    (S : ∀ k : M.machine.tm.K, List (M.machine.tm.Γ k)) :
    QuotientControllerGadgetStacks M
  | .inl k => (S k).map some
  | .inr i => base i

/-- A minFac configuration embedded in the combined program while retaining
the arbitrary live quotient/controller stack family base. -/
def quotientMinFacCfgOver
    (M : HighBandMinFacMachine)
    (base : QuotientAuxStackFamily M)
    (c : M.machine.tm.Cfg) :
    Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) where
  l := match c.l with
    | none => some (Sum.inr quotientControllerMinFacReturnLabel)
    | some label => some (Sum.inl label)
  var := Sum.inl c.var
  stk := quotientMinFacStacksOver M base c.stk

/-- Updating an embedded minFac stack commutes with retaining the live
auxiliary wrapper stacks. -/
theorem quotientMinFacStacksOver_update
    (M : HighBandMinFacMachine)
    (base : QuotientAuxStackFamily M)
    (S : ∀ k : M.machine.tm.K, List (M.machine.tm.Γ k))
    (k : M.machine.tm.K) (xs : List (M.machine.tm.Γ k)) :
    Function.update (quotientMinFacStacksOver M base S)
      (Sum.inl k) (xs.map some) =
      quotientMinFacStacksOver M base (Function.update S k xs) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  funext j
  cases j with
  | inl j =>
      by_cases h : j = k
      · subst j
        simp [quotientMinFacStacksOver, Function.update]
      · simp [quotientMinFacStacksOver, Function.update, h]
  | inr i =>
      simp [quotientMinFacStacksOver, Function.update]

/-- One lifted minFac statement step is exactly the embedding of the original
statement step, even when the wrapper-owned stacks are nonempty. -/
theorem quotientMinFacStmt_stepAux_over
    (M : HighBandMinFacMachine)
    (base : QuotientAuxStackFamily M)
    (q : Turing.TM2.Stmt M.machine.tm.Γ M.machine.tm.Λ M.machine.tm.σ)
    (s : M.machine.tm.σ)
    (S : ∀ k : M.machine.tm.K, List (M.machine.tm.Γ k)) :
    Turing.TM2.stepAux
        (highBandLiftStmt M HighBandMinFacQuotientAuxIndex
          (HighBandMinFacQuotientAuxAlphabet M) QuotientLiftLabel
          (QuotientLiftLocalState M) quotientControllerMinFacReturnLabel q)
        (Sum.inl s)
        (quotientMinFacStacksOver M base S) =
      quotientMinFacCfgOver M base
        (Turing.TM2.stepAux q s S) := by
  induction q generalizing s S with
  | push k f q ih =>
      simp only [highBandLiftStmt.eq_1, Turing.TM2.stepAux.eq_1]
      change Turing.TM2.stepAux
          (highBandLiftStmt M HighBandMinFacQuotientAuxIndex
            (HighBandMinFacQuotientAuxAlphabet M) QuotientLiftLabel
            (QuotientLiftLocalState M) quotientControllerMinFacReturnLabel q)
          (Sum.inl s)
          (Function.update (quotientMinFacStacksOver M base S)
            (Sum.inl k) ((f s :: S k).map some)) =
        quotientMinFacCfgOver M base
          (Turing.TM2.stepAux q s (Function.update S k (f s :: S k)))
      rw [quotientMinFacStacksOver_update M base S k (f s :: S k)]
      exact ih s (Function.update S k (f s :: S k))
  | peek k f q ih =>
      simp only [highBandLiftStmt.eq_2, Turing.TM2.stepAux.eq_2]
      have hhead :
          Option.join
              ((quotientMinFacStacksOver M base S (Sum.inl k)).head?) =
            (S k).head? := by
        change Option.join (((S k).map some).head?) = (S k).head?
        cases S k <;> rfl
      rw [hhead]
      exact ih (f s (S k).head?) S
  | pop k f q ih =>
      simp only [highBandLiftStmt.eq_3, Turing.TM2.stepAux.eq_3]
      have hhead :
          Option.join
              ((quotientMinFacStacksOver M base S (Sum.inl k)).head?) =
            (S k).head? := by
        change Option.join (((S k).map some).head?) = (S k).head?
        cases S k <;> rfl
      have htail :
          (quotientMinFacStacksOver M base S (Sum.inl k)).tail =
            (S k).tail.map some := by
        change ((S k).map some).tail = (S k).tail.map some
        simp
      rw [hhead, htail]
      rw [quotientMinFacStacksOver_update M base S k (S k).tail]
      exact ih (f s (S k).head?) (Function.update S k (S k).tail)
  | load f q ih =>
      simp only [highBandLiftStmt.eq_4, Turing.TM2.stepAux.eq_4]
      exact ih (f s) S
  | branch f qt qf iht ihf =>
      simp only [highBandLiftStmt.eq_5, Turing.TM2.stepAux.eq_5]
      cases hf : f s <;> simp [iht, ihf]
  | goto f =>
      simp [highBandLiftStmt, Turing.TM2.stepAux, quotientMinFacCfgOver]
  | halt =>
      simp [highBandLiftStmt, Turing.TM2.stepAux, quotientMinFacCfgOver]

/-- A machine step at an original minFac label is simulated over any live
wrapper stack family. -/
theorem quotientMinFac_step_original_over
    (M : HighBandMinFacMachine)
    (base : QuotientAuxStackFamily M)
    (c : M.machine.tm.Cfg) (label : M.machine.tm.Λ)
    (hc : c.l = some label) :
    Turing.TM2.step (highBandMinFacQuotientProgram M)
        (quotientMinFacCfgOver M base c) =
      some (quotientMinFacCfgOver M base
        (Turing.TM2.stepAux (M.machine.tm.m label) c.var c.stk)) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  letI : DecidableEq (HighBandMinFacQuotientStackIndex M) := inferInstance
  cases c with
  | mk l s S =>
      cases l with
      | none =>
          simp at hc
      | some label' =>
          cases hc
          change some (Turing.TM2.stepAux
              (highBandMinFacQuotientProgram M (Sum.inl label))
              (Sum.inl s) (quotientMinFacStacksOver M base S)) =
            some (quotientMinFacCfgOver M base
              (Turing.TM2.stepAux (M.machine.tm.m label) s S))
          rw [highBandMinFacQuotientProgram_minFac]
          exact congrArg some
            (quotientMinFacStmt_stepAux_over M base
              (M.machine.tm.m label) s S)

/-- The complete original minFac execution lifts into the combined table over
an arbitrary live auxiliary wrapper. The number of TM2 transitions is
unchanged; this is the untimed reachability form used by the factor-round
composition. -/
theorem quotientMinFac_iterate_minFac_over
    (M : HighBandMinFacMachine)
    (base : QuotientAuxStackFamily M)
    (c₀ : M.machine.tm.Cfg) :
    ∀ n (c₁ : M.machine.tm.Cfg),
      (fun c => c.bind (Turing.TM2.step M.machine.tm.m))^[n]
          (some c₀) = some c₁ →
      (fun c => c.bind
        (Turing.TM2.step (highBandMinFacQuotientProgram M)))^[n]
          (some (quotientMinFacCfgOver M base c₀)) =
        some (quotientMinFacCfgOver M base c₁) := by
  let lift := quotientMinFacCfgOver M base
  let oldNext :
      Option M.machine.tm.Cfg → Option M.machine.tm.Cfg :=
    fun c => c.bind (Turing.TM2.step M.machine.tm.m)
  let newNext :
      Option (Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) →
      Option (Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) :=
    fun c => c.bind (Turing.TM2.step
      (highBandMinFacQuotientProgram M))
  intro n
  induction n with
  | zero =>
      intro c₁ h
      simp only [Function.iterate_zero_apply] at h ⊢
      cases Option.some.inj h
      rfl
  | succ n ih =>
      intro c₁ h
      change oldNext^[Nat.succ n] (some c₀) = some c₁ at h
      change newNext^[Nat.succ n] (some (lift c₀)) = some (lift c₁)
      rw [Function.iterate_succ_apply'] at h ⊢
      have hh : Option.bind (oldNext^[n] (some c₀))
          (Turing.TM2.step M.machine.tm.m) = some c₁ := h
      obtain ⟨o, hmid⟩ : ∃ o, oldNext^[n] (some c₀) = o := ⟨_, rfl⟩
      rw [hmid] at hh
      cases o with
      | none =>
          first
            | cases hh
            | exact Option.noConfusion hh
            | exact absurd hh (by intro h; cases h)
      | some cmid =>
          have hOldStep :
              Turing.TM2.step M.machine.tm.m cmid = some c₁ := hh
          have hprefix : newNext^[n] (some (lift c₀)) = some (lift cmid) :=
            ih cmid hmid
          have hLiftStep : Turing.TM2.step
              (highBandMinFacQuotientProgram M) (lift cmid) =
                some (lift c₁) := by
            cases cmid with
            | mk l s S =>
                cases l with
                | none =>
                    simp [Turing.TM2.step] at hOldStep
                | some label =>
                    have hOldCalc :
                        Turing.TM2.step M.machine.tm.m
                            ⟨some label, s, S⟩ =
                          some (Turing.TM2.stepAux (M.machine.tm.m label) s S) := rfl
                    have hEq :
                        Turing.TM2.stepAux (M.machine.tm.m label) s S = c₁ :=
                      Option.some.inj (hOldCalc.symm.trans hOldStep)
                    rw [← hEq]
                    exact quotientMinFac_step_original_over M base
                      ⟨some label, s, S⟩ label rfl
          calc
            newNext (newNext^[n] (some (lift c₀))) =
                newNext (some (lift cmid)) := by rw [hprefix]
            _ = some (lift c₁) := by simpa [newNext] using hLiftStep

/-- Convert a finite iterate witness into the reflexive-transitive closure
used by Turing.TM2.Reaches. -/
private theorem quotientMinFac_reaches_of_iterate
    (M : HighBandMinFacMachine)
    (n : ℕ)
    (c₀ c₁ : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M))
    (hIter :
      (fun c => c.bind
        (Turing.TM2.step (highBandMinFacQuotientProgram M)))^[n]
          (some c₀) = some c₁) :
    Turing.TM2.Reaches (highBandMinFacQuotientProgram M) c₀ c₁ := by
  let next : Option
      (Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) →
      Option
      (Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) :=
    fun c => c.bind (Turing.TM2.step
      (highBandMinFacQuotientProgram M))
  change Relation.ReflTransGen
      (fun a b =>
        b ∈ Turing.TM2.step (highBandMinFacQuotientProgram M) a)
      c₀ c₁
  induction n generalizing c₀ c₁ with
  | zero =>
      simp only [Function.iterate_zero_apply] at hIter
      cases Option.some.inj hIter
      exact Relation.ReflTransGen.refl
  | succ n ih =>
      rw [Function.iterate_succ_apply'] at hIter
      cases hmid : next^[n] (some c₀) with
      | none =>
          simp [next, hmid] at hIter
      | some mid =>
          have hLast :
              Turing.TM2.step (highBandMinFacQuotientProgram M) mid =
                some c₁ := by
            simpa [next, hmid] using hIter
          have hPrefix :
              Turing.TM2.Reaches (highBandMinFacQuotientProgram M) c₀ mid :=
            ih c₀ mid hmid
          have hEdge :
              c₁ ∈ Turing.TM2.step (highBandMinFacQuotientProgram M) mid := by
            rw [hLast]
            simp
          exact hPrefix.trans (Relation.ReflTransGen.single hEdge)

/-- Lift the actual, contract-provided minFac run to the combined table while
preserving arbitrary quotient/controller stacks. -/
theorem quotientMinFacCall_reaches_over
    (M : HighBandMinFacMachine)
    (base : QuotientAuxStackFamily M)
    (n : ℕ) :
    Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
      (quotientMinFacCfgOver M base
        (Turing.initList M.machine.tm
          (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n))))
      (quotientMinFacCfgOver M base (highBandMinFacHaltConfig M n)) := by
  let c₀ := Turing.initList M.machine.tm
    (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n))
  let c₁ := highBandMinFacHaltConfig M n
  have hRun := highBand_minFac_machine_outputs M n
  change StateTransition.EvalsToInTime
    (Turing.TM2.step M.machine.tm.m) c₀ (some c₁)
    (M.machine.time (Computability.encodeNat n).length) at hRun
  have hIter :=
    quotientMinFac_iterate_minFac_over M base c₀
      hRun.steps c₁ hRun.evals_in_steps
  exact quotientMinFac_reaches_of_iterate M hRun.steps
    (quotientMinFacCfgOver M base c₀)
    (quotientMinFacCfgOver M base c₁) hIter

/-- The live-wrapper lift preserves the actual single-call minFac time
bound, with exactly the same number of TM2 transitions as the supplied
external minFac machine. The auxiliary cofactor and accumulator stacks are
arbitrary and are retained throughout the run. -/
def quotientMinFacCall_evals_in_time_over
    (M : HighBandMinFacMachine)
    (base : QuotientAuxStackFamily M)
    (n : ℕ) :
    StateTransition.EvalsToInTime
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      (quotientMinFacCfgOver M base
        (Turing.initList M.machine.tm
          (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n))))
      (some (quotientMinFacCfgOver M base (highBandMinFacHaltConfig M n)))
      (M.machine.time (Computability.encodeNat n).length) := by
  let c₀ := Turing.initList M.machine.tm
    (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n))
  let c₁ := highBandMinFacHaltConfig M n
  have hRun := highBand_minFac_machine_outputs M n
  change StateTransition.EvalsToInTime
    (Turing.TM2.step M.machine.tm.m) c₀ (some c₁)
    (M.machine.time (Computability.encodeNat n).length) at hRun
  refine ⟨⟨hRun.steps, ?_⟩, hRun.steps_le_m⟩
  exact quotientMinFac_iterate_minFac_over M base c₀
    hRun.steps c₁ hRun.evals_in_steps

/-- Dividend preparation changes only the persistent cofactor, the quotient
dividend stack, and its width-marker stack. -/
theorem quotientPrepareDividendPushStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hC : k ≠ persistentCofactor M)
    (hNR : k ≠ quotientStack M quotientDividendNRIndex)
    (hW : k ≠ quotientStack M quotientDividendWidthIndex) :
    quotientPrepareDividendPushStacks M S bit bits k = S k := by
  classical
  simp [quotientPrepareDividendPushStacks, Function.update_apply,
    hC, hNR, hW]

/-- The terminal dividend-preparation transition has the same three-stack
footprint as the repeated bit transition. -/
theorem quotientPrepareDividendDoneStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (k : HighBandMinFacQuotientStackIndex M)
    (hC : k ≠ persistentCofactor M)
    (hNR : k ≠ quotientStack M quotientDividendNRIndex)
    (hW : k ≠ quotientStack M quotientDividendWidthIndex) :
    quotientPrepareDividendDoneStacks M S k = S k := by
  classical
  simp [quotientPrepareDividendDoneStacks, Function.update_apply,
    hC, hNR, hW]

/-- The complete dividend-preparation stack snapshot preserves every stack
outside its three designated resources. -/
theorem quotientPrepareDividendRunStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hC : k ≠ persistentCofactor M)
    (hNR : k ≠ quotientStack M quotientDividendNRIndex)
    (hW : k ≠ quotientStack M quotientDividendWidthIndex) :
    quotientPrepareDividendRunStacks M S bits k = S k := by
  classical
  induction bits generalizing S with
  | nil =>
      exact quotientPrepareDividendDoneStacks_preserves M S k hC hNR hW
  | cons bit bits ih =>
      change quotientPrepareDividendRunStacks M
          (quotientPrepareDividendPushStacks M S bit bits) bits k = S k
      rw [ih]
      exact quotientPrepareDividendPushStacks_preserves M S bit bits k hC hNR hW

/-- Every original minFac stack is untouched by dividend preparation. -/
theorem quotientPrepareDividendRunStacks_preserves_minFac
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool)
    (k : M.machine.tm.K) :
    quotientPrepareDividendRunStacks M S bits (Sum.inl k) = S (Sum.inl k) := by
  apply quotientPrepareDividendRunStacks_preserves M S bits
  · intro h
    cases h
  · intro h
    cases h
  · intro h
    cases h

/-- A quotient stack not used for the dividend or width markers is untouched
by dividend preparation. -/
theorem quotientPrepareDividendRunStacks_preserves_quotientStack
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool)
    (i : Fin nStacks)
    (hiNR : i ≠ quotientDividendNRIndex)
    (hiW : i ≠ quotientDividendWidthIndex) :
    quotientPrepareDividendRunStacks M S bits (quotientStack M i) =
      S (quotientStack M i) := by
  apply quotientPrepareDividendRunStacks_preserves M S bits
  · exact quotientStack_ne_persistentCofactor M i
  · exact quotientSourceStack_ne M i quotientDividendNRIndex hiNR
  · exact quotientSourceStack_ne M i quotientDividendWidthIndex hiW

/-- The dividend-preparation loop also works when entered directly from the
persistent controller's embedded minFac state. Its first pop resets the
local state before any subsequent loop iterations inspect it. -/
theorem quotientPrepareDividend_reaches_from_global_state
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (bits : List Bool)
    (hCofactor :
      S (persistentCofactor M) = quotientCofactorWord M bits) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientPrepareDividendLabel)
        var := state
        stk := S }
      { l := some (Sum.inl M.machine.tm.main)
        var := Sum.inl M.machine.tm.initialState
        stk := quotientPrepareDividendRunStacks M S bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  cases bits with
  | nil =>
      have hStep :=
        quotientPrepareDividendStmt_empty_step M S none hCofactor
      have hStep' :
          Turing.TM2.stepAux (quotientPrepareDividendStmt M) state S =
            { l := some (Sum.inl M.machine.tm.main)
              var := Sum.inl M.machine.tm.initialState
              stk := quotientPrepareDividendRunStacks M S [] } := by
        simpa [quotientPrepareDividendStmt, Turing.TM2.stepAux,
          quotientPrepareDividendRunStacks] using hStep
      have hedge :
          ({ l := some (Sum.inl M.machine.tm.main)
             var := Sum.inl M.machine.tm.initialState
             stk := quotientPrepareDividendRunStacks M S [] } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientPrepareDividendLabel)
              var := state
              stk := S } := by
        change
          ({ l := some (Sum.inl M.machine.tm.main)
             var := Sum.inl M.machine.tm.initialState
             stk := quotientPrepareDividendRunStacks M S [] } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux (quotientPrepareDividendStmt M) state S)
        rw [hStep']
        rfl
      exact Relation.ReflTransGen.single hedge
  | cons bit bits =>
      let S' := quotientPrepareDividendPushStacks M S bit bits
      have hCofactor' :
          S' (persistentCofactor M) = quotientCofactorWord M bits := by
        simpa [S'] using
          quotientPrepareDividendPushStacks_cofactor M S bit bits
      have hStep :=
        quotientPrepareDividendStmt_present_step M S none bit bits hCofactor
      have hStep' :
          Turing.TM2.stepAux (quotientPrepareDividendStmt M) state S =
            { l := some (Sum.inr quotientPrepareDividendLabel)
              var := quotientEmbedState M (some bit)
              stk := S' } := by
        simpa [quotientPrepareDividendStmt, Turing.TM2.stepAux, S'] using hStep
      have hedge :
          ({ l := some (Sum.inr quotientPrepareDividendLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientPrepareDividendLabel)
              var := state
              stk := S } := by
        change
          ({ l := some (Sum.inr quotientPrepareDividendLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux (quotientPrepareDividendStmt M) state S)
        rw [hStep']
        rfl
      have hrest :=
        quotientPrepareDividend_reaches M S' (some bit) bits hCofactor'
      exact Relation.ReflTransGen.head hedge hrest

/-- The exact stack-family input before dividend preparation: the embedded
minFac machine is initialized on n, while the persistent cofactor and all
other auxiliary resources are supplied by base. -/
def quotientMinFacInitialStacks
    (M : HighBandMinFacMachine)
    (n : ℕ) (base : QuotientAuxStackFamily M) :
    QuotientControllerGadgetStacks M :=
  quotientMinFacStacksOver M base
    (Turing.initList M.machine.tm
      (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n))).stk

/-- Extensionality for TM2 configurations, including their dependent stack
family. -/
private theorem quotientMinFacCfg_ext
    {K : Type*} [DecidableEq K]
    {Γ : K → Type*} {Λ σ : Type*}
    {a b : Turing.TM2.Cfg Γ Λ σ}
    (hl : a.l = b.l) (hv : a.var = b.var)
    (hs : ∀ k, a.stk k = b.stk k) : a = b := by
  cases a with
  | mk al av astk =>
      cases b with
      | mk bl bv bstk =>
          cases hl
          cases hv
          have hstk : astk = bstk := funext hs
          cases hstk
          rfl

/-- A canonical binary encoding has the expected low-bit-first integer
value. -/
theorem highBandBinaryValueLSB_encodeNat (n : ℕ) :
    highBandBinaryValueLSB (Computability.encodeNat n) = n := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
      by_cases hn0 : n = 0
      · subst n
        simp [Computability.encodeNat, Computability.encodeNum,
          highBandBinaryValueLSB]
      · let b : Bool := decide (n % 2 = 1)
        let m : ℕ := n / 2
        have hrem : n % 2 = b.toNat := by
          by_cases hp : n % 2 = 1
          · simp [b, hp]
          · have h0 : n % 2 = 0 := by omega
            simp [b, h0]
        have hn : n = 2 * m + b.toNat := by
          dsimp [m]
          have hmod := Nat.mod_add_div n 2
          omega
        have hm : m < n := by
          dsimp [m]
          omega
        have henc : Computability.encodeNat n = b :: Computability.encodeNat m := by
          rw [hn, highBand_encodeNat_two_mul_add]
          by_cases hzero : b = false ∧ m = 0
          · have hnzero : n = 0 := by
              rw [hn]
              simp [hzero]
            exact (hn0 hnzero).elim
          · simp [hzero]
        rw [henc, highBandBinaryValueLSB]
        rw [ih m hm]
        omega

/-- Conditions at the dividend-preparation entry. base may already contain
an arbitrary accumulated factor list; only the next-input buffer, persistent
cofactor, and quotient work stacks are constrained here. -/
structure QuotientMinFacCallStart
    (M : HighBandMinFacMachine) (n : ℕ)
    (base : QuotientAuxStackFamily M) : Prop where
  nextInputEmpty : base (Sum.inl (false, false)) = []
  persistentCofactor :
    base (Sum.inl (true, false)) =
      quotientCofactorWord M (Computability.encodeNat n)
  quotientStacksEmpty :
    ∀ i : Fin nStacks, base (Sum.inr i) = []

/-- Starting at dividend preparation with the real minFac input loaded, the
combined program runs dividend preparation, executes the actual minFac TM2
call over the live quotient stacks, and reaches the minFac-return port with a
stack family satisfying HighBandBinaryQuotientSetupStart. -/
theorem quotientMinFacCall_reaches_setupStart
    (M : HighBandMinFacMachine)
    (n : ℕ) (hn : 0 < n)
    (base : QuotientAuxStackFamily M)
    (hbase : QuotientMinFacCallStart M n base) :
    ∃ Sret : QuotientControllerGadgetStacks M,
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientPrepareDividendLabel)
          var := Sum.inl M.machine.tm.initialState
          stk := quotientMinFacInitialStacks M n base }
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := Sum.inl M.machine.tm.initialState
          stk := Sret }
      ∧ HighBandBinaryQuotientSetupStart
          M (Computability.encodeNat n)
            (Computability.encodeNat (Nat.minFac n)) Sret
      ∧ Sret (persistentCofactor M) = []
      ∧ (∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₁ →
          Sret (Sum.inl k) = [])
      ∧ Sret (factorAccumulator M) = base (.inl (false, true)) := by
  classical
  let cofactorBits := Computability.encodeNat n
  let factorBits := Computability.encodeNat (Nat.minFac n)
  let c₀ := Turing.initList M.machine.tm
    (List.map M.machine.inputAlphabet.invFun cofactorBits)
  let S₀ := quotientMinFacInitialStacks M n base
  let S₁ := quotientPrepareDividendRunStacks M S₀ cofactorBits
  let base₁ : QuotientAuxStackFamily M := fun i => S₁ (Sum.inr i)
  let c₁ := highBandMinFacHaltConfig M n
  let Sret := quotientMinFacStacksOver M base₁ c₁.stk

  have hCofactor : S₀ (persistentCofactor M) =
      quotientCofactorWord M cofactorBits := by
    first
      | exact hbase.persistentCofactor
      | simpa [S₀, quotientMinFacInitialStacks, quotientMinFacStacksOver,
          cofactorBits, persistentCofactor] using hbase.persistentCofactor

  have hPrep :=
    quotientPrepareDividend_reaches_from_global_state
      M S₀ (Sum.inl M.machine.tm.initialState) cofactorBits hCofactor

  have hInputStacks :
      ∀ k : M.machine.tm.K,
        S₁ (Sum.inl k) = (c₀.stk k).map some := by
    intro k
    calc
      S₁ (Sum.inl k) = S₀ (Sum.inl k) :=
        quotientPrepareDividendRunStacks_preserves_minFac M S₀ cofactorBits k
      _ = (c₀.stk k).map some := rfl

  have hMainCfg :
      ({ l := some (Sum.inl M.machine.tm.main)
         var := Sum.inl M.machine.tm.initialState
         stk := S₁ } :
        Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) =
      quotientMinFacCfgOver M base₁ c₀ := by
    apply quotientMinFacCfg_ext
    · rfl
    · rfl
    · intro k
      cases k with
      | inl k =>
          simpa [quotientMinFacCfgOver, quotientMinFacStacksOver] using
            hInputStacks k
      | inr i =>
          rfl

  have hMinFac :=
    quotientMinFacCall_reaches_over M base₁ n

  have hPreparedToReturn :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inl M.machine.tm.main)
          var := Sum.inl M.machine.tm.initialState
          stk := S₁ }
        { l := some (Sum.inr quotientControllerMinFacReturnLabel)
          var := Sum.inl M.machine.tm.initialState
          stk := Sret } := by
    rw [hMainCfg]
    first
      | exact hMinFac
      | simpa [Sret, c₁, c₀, cofactorBits, quotientMinFacCfgOver] using hMinFac
      | simpa [Sret, c₁, c₀, cofactorBits, quotientMinFacCfgOver,
          highBandMinFacHaltConfig] using hMinFac

  have hWhole := hPrep.trans hPreparedToReturn

  have hFactorFits :
      factorBits.length ≤ cofactorBits.length := by
    dsimp [factorBits, cofactorBits]
    rw [highBand_minFac_machine_encode_length M (Nat.minFac n),
      highBand_minFac_machine_encode_length M n]
    exact Nat.size_le_size (Nat.minFac_le hn)

  have hFactorPositive :
      0 < highBandBinaryValueLSB factorBits := by
    rw [highBandBinaryValueLSB_encodeNat]
    exact Nat.minFac_pos n

  have hNext :
      Sret (nextInputBuffer M) = [] := by
    change S₁ (nextInputBuffer M) = []
    have h1 : S₁ (nextInputBuffer M) = S₀ (nextInputBuffer M) := by
      apply quotientPrepareDividendRunStacks_preserves M S₀ cofactorBits
      · intro h
        cases h
      · intro h
        cases h
      · intro h
        cases h
    have h2 : S₀ (nextInputBuffer M) = [] := by
      first
        | exact hbase.nextInputEmpty
        | (show base (Sum.inl (false, false)) = []
           exact hbase.nextInputEmpty)
    exact h1.trans h2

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
        false :: cofactorBits.reverse := by
    change S₁ (quotientStack M quotientDividendNRIndex) =
      false :: cofactorBits.reverse
    have h := quotientPrepareDividendRunStacks_dividend M S₀ cofactorBits
    rw [show S₀ (quotientStack M quotientDividendNRIndex) = [] by
      change base (Sum.inr quotientDividendNRIndex) = []
      exact hbase.quotientStacksEmpty quotientDividendNRIndex] at h
    first
      | exact h.trans (congrArg (List.cons false) (List.append_nil _))
      | (rw [List.append_nil] at h; exact h)
      | simpa [S₁, quotientDividendWord, cofactorBits] using h
      | (convert h using 3; simp)

  have hWidth :
      Sret (quotientStack M quotientDividendWidthIndex) =
        List.replicate (cofactorBits.length + 1) true := by
    change S₁ (quotientStack M quotientDividendWidthIndex) =
      List.replicate (cofactorBits.length + 1) true
    have h := quotientPrepareDividendRunStacks_width M S₀ cofactorBits
    rw [show S₀ (quotientStack M quotientDividendWidthIndex) = [] by
      change base (Sum.inr quotientDividendWidthIndex) = []
      exact hbase.quotientStacksEmpty quotientDividendWidthIndex] at h
    first
      | exact h.trans (List.append_nil _)
      | exact h
      | (rw [List.append_nil] at h; exact h)
      | simpa [S₁, quotientWidthWord] using h
      | (convert h using 2; simp [quotientWidthWord])

  have hScratch :
      ∀ i : Fin nStacks,
        i ≠ quotientDividendNRIndex →
        i ≠ quotientDividendWidthIndex →
        Sret (quotientStack M i) = [] := by
    intro i hiNR hiW
    change S₁ (quotientStack M i) = []
    calc
      S₁ (quotientStack M i) =
          S₀ (quotientStack M i) :=
        quotientPrepareDividendRunStacks_preserves_quotientStack
          M S₀ cofactorBits i hiNR hiW
      _ = [] := by
        change base (Sum.inr i) = []
        exact hbase.quotientStacksEmpty i

  have hSetup : HighBandBinaryQuotientSetupStart M cofactorBits factorBits Sret := by
    refine
      { factorFits := hFactorFits
        factorPositive := hFactorPositive
        nextInputEmpty := hNext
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

  have hPersistentCofactorEmpty :
      Sret (persistentCofactor M) = [] := by
    change S₁ (persistentCofactor M) = []
    exact quotientPrepareDividendRunStacks_cofactor M S₀ cofactorBits

  have hOtherMinFac :
      ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₁ →
        Sret (Sum.inl k) = [] := by
    intro k hk
    change (c₁.stk k).map some = []
    rw [highBand_minFac_halt_other_stack_empty M n k hk]
    rfl

  have hAccumulatorInitial :
      S₀ (factorAccumulator M) = base (.inl (false, true)) := by
    simp [S₀, quotientMinFacInitialStacks, quotientMinFacStacksOver,
      factorAccumulator]
  have hAccumulatorPrepared :
      S₁ (factorAccumulator M) = S₀ (factorAccumulator M) := by
    exact quotientPrepareDividendRunStacks_preserves M S₀ cofactorBits
      (factorAccumulator M)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
  have hAccumulatorReturn :
      Sret (factorAccumulator M) = S₁ (factorAccumulator M) := by
    rfl
  have hAccumulator :
      Sret (factorAccumulator M) = base (.inl (false, true)) := by
    rw [hAccumulatorReturn, hAccumulatorPrepared, hAccumulatorInitial]

  exact ⟨Sret, hWhole, hSetup, hPersistentCofactorEmpty,
    hOtherMinFac, hAccumulator⟩

/-- Arithmetic inputs for the factor-round theorem are supplied by the actual
minFac function: minFac n divides n, is positive, and the quotient is positive
for every positive n. -/
theorem quotientMinFacCall_factorRound_arithmetic
    (n : ℕ) (hn : 0 < n) :
    Nat.minFac n ∣ n
      ∧ 0 < Nat.minFac n
      ∧ 0 < n / Nat.minFac n
      ∧ Nat.minFac n ≤ n := by
  exact ⟨Nat.minFac_dvd n, Nat.minFac_pos n,
    Nat.div_pos (Nat.minFac_le hn) (Nat.minFac_pos n),
    Nat.minFac_le hn⟩

/-- One complete executable factor round from the dividend-preparation
entry. The theorem runs the supplied minFac TM2 call over the prepared
wrapper, constructs the exact minFac-return setup contract, and then composes
the quotient/division/controller trace. The final control location is either
halt (the remaining cofactor is one) or the persistent restart phase (the
remaining cofactor is greater than one). -/
theorem quotientMinFacCall_reaches_factorRound
    (M : HighBandMinFacMachine)
    (n : ℕ) (hn : 0 < n)
    (base : QuotientAuxStackFamily M)
    (hbase : QuotientMinFacCallStart M n base) :
    ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientPrepareDividendLabel)
          var := Sum.inl M.machine.tm.initialState
          stk := quotientMinFacInitialStacks M n base }
        final
      ∧ (final.l = none ∨
        final.l = some (Sum.inr (.inl (true, true)))) := by
  obtain ⟨Sret, hCall, hStart, _hCofactorEmpty, _hOtherMinFac,
    _hAccumulator⟩ :=
    quotientMinFacCall_reaches_setupStart M n hn base hbase
  have hdiv :
      highBandBinaryValueLSB (Computability.encodeNat (Nat.minFac n)) ∣
        highBandBinaryValueLSB (Computability.encodeNat n) := by
    rw [highBandBinaryValueLSB_encodeNat,
      highBandBinaryValueLSB_encodeNat]
    exact Nat.minFac_dvd n
  have hquotientPos :
      0 < highBandBinaryValueLSB (Computability.encodeNat n) /
        highBandBinaryValueLSB (Computability.encodeNat (Nat.minFac n)) := by
    rw [highBandBinaryValueLSB_encodeNat,
      highBandBinaryValueLSB_encodeNat]
    exact Nat.div_pos (Nat.minFac_le hn) (Nat.minFac_pos n)
  have hRound :=
    quotientFactorRound_reaches_postdivision_of_dvd
      M Sret (Sum.inl M.machine.tm.initialState)
      (Computability.encodeNat n)
      (Computability.encodeNat (Nat.minFac n))
      hStart hdiv hquotientPos
  rcases hRound with hterminal | heven | hodd
  · rcases hterminal with ⟨final, hrun, hhalt⟩
    exact ⟨final, hCall.trans hrun, Or.inl hhalt⟩
  · rcases heven with ⟨tail, hrun⟩
    exact ⟨_, hCall.trans hrun, Or.inr rfl⟩
  · rcases hodd with ⟨bit, tail, hrun⟩
    exact ⟨_, hCall.trans hrun, Or.inr rfl⟩

end HighBandBinaryQuotientTM2MinFacCall
end ThreeTen
end DirichletDivisor
