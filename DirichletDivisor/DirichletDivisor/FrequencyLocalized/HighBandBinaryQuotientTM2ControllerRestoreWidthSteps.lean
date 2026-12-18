module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerAlignRun

@[expose] public section

/-!
# Width-marker restoration: local stack and transition lemmas

This phase moves each saved marker from sNT back to sW. The loop trace and
its arbitrary-length reachability theorem live in the companion Trace module.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- One nonempty restoration iteration: pop the stash and push a width marker. -/
noncomputable def quotientRestoreWidthPushStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (stashTail : List Bool) :
    QuotientControllerGadgetStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  let S₁ := Function.update S (quotientAlignStashStack M) stashTail
  exact Function.update S₁ (quotientAlignWidthStack M)
    (true :: S₁ (quotientAlignWidthStack M))

theorem quotientRestoreWidthPushStacks_stash
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (stashTail : List Bool) :
    quotientRestoreWidthPushStacks M S stashTail
      (quotientAlignStashStack M) = stashTail := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientRestoreWidthPushStacks]
  exact Function.update_of_ne (quotientAlign_stash_ne_width M) _ _

theorem quotientRestoreWidthPushStacks_width
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (stashTail : List Bool) :
    quotientRestoreWidthPushStacks M S stashTail
      (quotientAlignWidthStack M) =
        true :: S (quotientAlignWidthStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientRestoreWidthPushStacks]
  exact (Function.update_self _ _ _).trans
    (congrArg (List.cons true)
      (Function.update_of_ne (quotientAlign_width_ne_stash M) _ _))

private theorem restoreWidthStepAux_branch_true {K : Type*} [DecidableEq K]
    {Γ : K → Type*} {Λ σ : Type*}
    (p : σ → Bool) (q₁ q₂ : Turing.TM2.Stmt Γ Λ σ)
    (v : σ) (S : ∀ k, List (Γ k)) (hp : p v = true) :
    Turing.TM2.stepAux (Turing.TM2.Stmt.branch p q₁ q₂) v S =
      Turing.TM2.stepAux q₁ v S := by
  show cond (p v) _ _ = _
  first
    | (rw [hp]; rfl)
    | rw [hp]

private theorem restoreWidthStepAux_branch_false {K : Type*} [DecidableEq K]
    {Γ : K → Type*} {Λ σ : Type*}
    (p : σ → Bool) (q₁ q₂ : Turing.TM2.Stmt Γ Λ σ)
    (v : σ) (S : ∀ k, List (Γ k)) (hp : p v = false) :
    Turing.TM2.stepAux (Turing.TM2.Stmt.branch p q₁ q₂) v S =
      Turing.TM2.stepAux q₂ v S := by
  show cond (p v) _ _ = _
  first
    | (rw [hp]; rfl)
    | rw [hp]

/-- Pop a true stash marker, restore it on sW, and stay in the loop. -/
theorem quotientRestoreWidthStmt_present_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (state : Option Bool)
    (stashTail : List Bool)
    (hStash : S (quotientAlignStashStack M) = true :: stashTail) :
    Turing.TM2.stepAux
      (quotientRestoreWidthStmt M) (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientRestoreWidthLabel)
        var := quotientEmbedState M (some true)
        stk := quotientRestoreWidthPushStacks M S stashTail } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hh : (S (quotientAlignStashStack M)).head? = some true :=
    (congrArg List.head? hStash).trans rfl
  have ht : (S (quotientAlignStashStack M)).tail = stashTail :=
    (congrArg List.tail hStash).trans rfl
  unfold quotientRestoreWidthStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M (some true))
    hh ht rfl).trans ?_
  refine (restoreWidthStepAux_branch_true _ _ _ _ _ ?_).trans ?_
  · rfl
  rfl

/-- An empty stash finishes restoration and dispatches to divisor transfer. -/
theorem quotientRestoreWidthStmt_empty_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (state : Option Bool)
    (hStash : S (quotientAlignStashStack M) = []) :
    Turing.TM2.stepAux
      (quotientRestoreWidthStmt M) (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientTransferDivisorLabel)
        var := quotientEmbedState M none
        stk := S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hh : (S (quotientAlignStashStack M)).head? = none := by
    simp [hStash]
  have ht : (S (quotientAlignStashStack M)).tail = [] := by
    simp [hStash]
  unfold quotientRestoreWidthStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M none)
    hh ht rfl).trans ?_
  refine (restoreWidthStepAux_branch_false _ _ _ _ _ ?_).trans ?_
  · rfl
  have hS : Function.update S (quotientAlignStashStack M) [] = S :=
    (congrArg (Function.update S (quotientAlignStashStack M)) hStash.symm).trans
      (Function.update_eq_self _ _)
  exact congrArg
    (fun T => (⟨some (Sum.inr quotientTransferDivisorLabel),
      quotientEmbedState M none, T⟩ :
      Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M) (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M))) hS

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
