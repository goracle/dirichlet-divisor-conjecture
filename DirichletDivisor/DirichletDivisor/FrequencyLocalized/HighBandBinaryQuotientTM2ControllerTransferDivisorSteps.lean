module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerRestoreWidthRun

@[expose] public section

/-!
# Divisor transfer: local stack and transition lemmas

The loop pops the factor's MSB-first buffer on sQ and pushes each bit onto
sD, yielding the required LSB-first divisor word. The recursive trace is
kept in the companion Trace module.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

abbrev quotientTransferQStack (M : HighBandMinFacMachine) :=
  quotientStack M quotientFactorQIndex

abbrev quotientTransferDStack (M : HighBandMinFacMachine) :=
  quotientAlignDivisorStack M

private theorem quotientTransfer_q_ne_divisor
    (M : HighBandMinFacMachine) :
    quotientTransferQStack M ≠ quotientTransferDStack M := by
  intro h
  have hidx := quotientStack_injective M h
  exact (by decide : quotientFactorQIndex ≠ quotientAlignDivisorIndex) hidx

/-- Stack snapshot after popping one buffered factor bit and pushing it on sD. -/
noncomputable def quotientTransferDivisorPushStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    QuotientControllerGadgetStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  let S₁ := Function.update S (quotientTransferQStack M) bits
  exact Function.update S₁ (quotientTransferDStack M)
    (bit :: S₁ (quotientTransferDStack M))

/-- The q-buffer loses exactly the popped bit. -/
theorem quotientTransferDivisorPushStacks_q
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientTransferDivisorPushStacks M S bit bits
      (quotientTransferQStack M) = bits := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientTransferDivisorPushStacks]
  exact Function.update_of_ne (Ne.symm (quotientTransfer_q_ne_divisor M)) _ _

/-- The popped factor bit is prepended to the divisor stack. -/
theorem quotientTransferDivisorPushStacks_divisor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientTransferDivisorPushStacks M S bit bits
      (quotientTransferDStack M) =
        bit :: S (quotientTransferDStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientTransferDivisorPushStacks]
  exact (Function.update_self _ _ _).trans
    (congrArg (List.cons bit)
      (Function.update_of_ne (Ne.symm (quotientTransfer_q_ne_divisor M)) _ _))

/-- The exhausted-buffer snapshot makes sQ explicitly empty. -/
noncomputable def quotientTransferDivisorDoneStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    QuotientControllerGadgetStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  exact Function.update S (quotientTransferQStack M) []

theorem quotientTransferDivisorDoneStacks_q
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientTransferDivisorDoneStacks M S
      (quotientTransferQStack M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientTransferDivisorDoneStacks]
  exact Function.update_self _ _ _

theorem quotientTransferDivisorDoneStacks_divisor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientTransferDivisorDoneStacks M S
      (quotientTransferDStack M) =
        S (quotientTransferDStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientTransferDivisorDoneStacks]
  exact Function.update_of_ne (Ne.symm (quotientTransfer_q_ne_divisor M)) _ _

private theorem transferDivisorStepAux_branch_true {K : Type*} [DecidableEq K]
    {Γ : K → Type*} {Λ σ : Type*}
    (p : σ → Bool) (q₁ q₂ : Turing.TM2.Stmt Γ Λ σ)
    (v : σ) (S : ∀ k, List (Γ k)) (hp : p v = true) :
    Turing.TM2.stepAux (Turing.TM2.Stmt.branch p q₁ q₂) v S =
      Turing.TM2.stepAux q₁ v S := by
  show cond (p v) _ _ = _
  first
    | (rw [hp]; rfl)
    | rw [hp]

private theorem transferDivisorStepAux_branch_false {K : Type*} [DecidableEq K]
    {Γ : K → Type*} {Λ σ : Type*}
    (p : σ → Bool) (q₁ q₂ : Turing.TM2.Stmt Γ Λ σ)
    (v : σ) (S : ∀ k, List (Γ k)) (hp : p v = false) :
    Turing.TM2.stepAux (Turing.TM2.Stmt.branch p q₁ q₂) v S =
      Turing.TM2.stepAux q₂ v S := by
  show cond (p v) _ _ = _
  first
    | (rw [hp]; rfl)
    | rw [hp]

/-- Consume one MSB-first factor bit and push it onto the LSB-first divisor. -/
theorem quotientTransferDivisorStmt_present_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (state : Option Bool)
    (bit : Bool) (bits : List Bool)
    (hQ : S (quotientTransferQStack M) = bit :: bits) :
    Turing.TM2.stepAux
      (quotientTransferDivisorStmt M) (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientTransferDivisorLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientTransferDivisorPushStacks M S bit bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hh : (S (quotientTransferQStack M)).head? = some bit :=
    (congrArg List.head? hQ).trans rfl
  have ht : (S (quotientTransferQStack M)).tail = bits :=
    (congrArg List.tail hQ).trans rfl
  unfold quotientTransferDivisorStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _
    (quotientEmbedState M (some bit)) hh ht rfl).trans ?_
  refine (transferDivisorStepAux_branch_true _ _ _ _ _ ?_).trans ?_
  · rfl
  rfl

/-- An exhausted sQ buffer dispatches to the quotient syntax-tree root. -/
theorem quotientTransferDivisorStmt_empty_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (state : Option Bool)
    (hQ : S (quotientTransferQStack M) = []) :
    Turing.TM2.stepAux
      (quotientTransferDivisorStmt M) (quotientEmbedState M state) S =
      { l := some (Sum.inr
          (quotientProgramNodeLabel (progNodeEntry binaryQuotientProgram)))
        var := quotientEmbedState M none
        stk := quotientTransferDivisorDoneStacks M S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hh : (S (quotientTransferQStack M)).head? = none := by
    simp [hQ]
  have ht : (S (quotientTransferQStack M)).tail = [] := by
    simp [hQ]
  unfold quotientTransferDivisorStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _
    (quotientEmbedState M none) hh ht rfl).trans ?_
  refine (transferDivisorStepAux_branch_false _ _ _ _ _ ?_).trans ?_
  · rfl
  rfl

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
