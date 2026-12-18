module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerAlignStacks

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-!
# Divisor alignment local transitions

One-step TM2 equations for matched markers, zero padding, and alignment completion.
-/

private theorem alignStepAux_branch_true {K : Type*} [DecidableEq K] {Γ : K → Type*}
    {Λ σ : Type*} (p : σ → Bool) (q₁ q₂ : Turing.TM2.Stmt Γ Λ σ) (v : σ)
    (S : ∀ k, List (Γ k)) (hp : p v = true) :
    Turing.TM2.stepAux (Turing.TM2.Stmt.branch p q₁ q₂) v S =
      Turing.TM2.stepAux q₁ v S := by
  show cond (p v) _ _ = _
  first
    | (rw [hp]; rfl)
    | rw [hp]

/-- Branching on a false predicate. -/
private theorem alignStepAux_branch_false {K : Type*} [DecidableEq K] {Γ : K → Type*}
    {Λ σ : Type*} (p : σ → Bool) (q₁ q₂ : Turing.TM2.Stmt Γ Λ σ) (v : σ)
    (S : ∀ k, List (Γ k)) (hp : p v = false) :
    Turing.TM2.stepAux (Turing.TM2.Stmt.branch p q₁ q₂) v S =
      Turing.TM2.stepAux q₂ v S := by
  show cond (p v) _ _ = _
  first
    | (rw [hp]; rfl)
    | rw [hp]

/-- The matched-marker transition: consume one marker from each input and
stash one marker on sNT. -/
theorem quotientAlignDivisorStmt_matched_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (state : Option Bool)
    (widthTail countTail : List Bool)
    (hWidth : S (quotientAlignWidthStack M) = true :: widthTail)
    (hCount : S (quotientAlignCountStack M) = true :: countTail) :
    Turing.TM2.stepAux
      (quotientAlignDivisorStmt M) (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M (some true)
        stk := quotientAlignMatchedStacks M S widthTail countTail } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hWh : (S (quotientAlignWidthStack M)).head? = some true :=
    (congrArg List.head? hWidth).trans rfl
  have hWt : (S (quotientAlignWidthStack M)).tail = widthTail :=
    (congrArg List.tail hWidth).trans rfl
  have e1 : (Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M) = S (quotientAlignCountStack M) :=
    Function.update_of_ne (quotientAlign_count_ne_width M) _ _
  have hCh : ((Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M)).head? = some true :=
    (congrArg List.head? e1).trans ((congrArg List.head? hCount).trans rfl)
  have hCt : ((Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M)).tail = countTail :=
    (congrArg List.tail e1).trans ((congrArg List.tail hCount).trans rfl)
  unfold quotientAlignDivisorStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M (some true))
    hWh hWt rfl).trans ?_
  refine (alignStepAux_branch_true _ _ _ _ _ ?_).trans ?_
  · rfl
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M (some true))
    hCh hCt rfl).trans ?_
  refine (alignStepAux_branch_true _ _ _ _ _ ?_).trans ?_
  · rfl
  rfl

/-- The padding transition: consume one width marker, find no factor marker,
push a zero onto sD, and stash the width marker on sNT. -/
theorem quotientAlignDivisorStmt_pad_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (state : Option Bool)
    (widthTail : List Bool)
    (hWidth : S (quotientAlignWidthStack M) = true :: widthTail)
    (hCount : S (quotientAlignCountStack M) = []) :
    Turing.TM2.stepAux
      (quotientAlignDivisorStmt M) (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M none
        stk := quotientAlignPadStacks M S widthTail } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hWh : (S (quotientAlignWidthStack M)).head? = some true :=
    (congrArg List.head? hWidth).trans rfl
  have hWt : (S (quotientAlignWidthStack M)).tail = widthTail :=
    (congrArg List.tail hWidth).trans rfl
  have e1 : (Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M) = S (quotientAlignCountStack M) :=
    Function.update_of_ne (quotientAlign_count_ne_width M) _ _
  have hCh : ((Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M)).head? = none :=
    (congrArg List.head? e1).trans (by simp [hCount])
  have hCt : ((Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M)).tail = [] :=
    (congrArg List.tail e1).trans (by simp [hCount])
  unfold quotientAlignDivisorStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M (some true))
    hWh hWt rfl).trans ?_
  refine (alignStepAux_branch_true _ _ _ _ _ ?_).trans ?_
  · rfl
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M none)
    hCh hCt rfl).trans ?_
  refine (alignStepAux_branch_false _ _ _ _ _ ?_).trans ?_
  · rfl
  rfl

/-- Once both marker stacks are empty, alignment advances to width restore. -/
theorem quotientAlignDivisorStmt_done_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (state : Option Bool)
    (hWidth : S (quotientAlignWidthStack M) = [])
    (hCount : S (quotientAlignCountStack M) = []) :
    Turing.TM2.stepAux
      (quotientAlignDivisorStmt M) (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientRestoreWidthLabel)
        var := quotientEmbedState M none
        stk := quotientAlignFinishStacks M S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hWh : (S (quotientAlignWidthStack M)).head? = none := by simp [hWidth]
  have hWt : (S (quotientAlignWidthStack M)).tail = [] := by simp [hWidth]
  have e1 : (Function.update S (quotientAlignWidthStack M) [])
      (quotientAlignCountStack M) = S (quotientAlignCountStack M) :=
    Function.update_of_ne (quotientAlign_count_ne_width M) _ _
  have hCh : ((Function.update S (quotientAlignWidthStack M) [])
      (quotientAlignCountStack M)).head? = none :=
    (congrArg List.head? e1).trans (by simp [hCount])
  have hCt : ((Function.update S (quotientAlignWidthStack M) [])
      (quotientAlignCountStack M)).tail = [] :=
    (congrArg List.tail e1).trans (by simp [hCount])
  unfold quotientAlignDivisorStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M none)
    hWh hWt rfl).trans ?_
  refine (alignStepAux_branch_false _ _ _ _ _ ?_).trans ?_
  · rfl
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M none)
    hCh hCt rfl).trans ?_
  refine (alignStepAux_branch_false _ _ _ _ _ ?_).trans ?_
  · rfl
  rfl

/-- The recursive stack snapshot, structural in the width count. -/
end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
