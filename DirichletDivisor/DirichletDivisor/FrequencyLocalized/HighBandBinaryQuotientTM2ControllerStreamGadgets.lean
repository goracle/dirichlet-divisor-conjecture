module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerGadgets

@[expose] public section

/-!
# Streaming-loop transition facts for the binary quotient controller

The controller-gadget module owns the statement itself. This file isolates
the one-bit streaming transition and its stack-local consequences, keeping
the nested pop/push execution proof out of the already-large gadget module.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

abbrev QuotientControllerStreamStacks (M : HighBandMinFacMachine) :=
  ∀ k : HighBandMinFacQuotientStackIndex M,
    List (QuotientLiftGlobalAlphabet M k)

private theorem quotientStreamOut_ne_nextInput
    (M : HighBandMinFacMachine) :
    quotientStack M ⟨sOUT, by decide⟩ ≠ nextInputBuffer M := by
  simp [quotientStack, nextInputBuffer]

private theorem quotientStreamOut_ne_scratch
    (M : HighBandMinFacMachine) :
    quotientStack M ⟨sOUT, by decide⟩ ≠
      quotientStack M ⟨sQ, by decide⟩ := by
  intro h
  have hidx := quotientStack_injective M h
  exact (by decide :
    (⟨sOUT, by decide⟩ : Fin nStacks) ≠ ⟨sQ, by decide⟩) hidx

private theorem quotientStreamNext_ne_scratch
    (M : HighBandMinFacMachine) :
    nextInputBuffer M ≠ quotientStack M ⟨sQ, by decide⟩ := by
  simp [nextInputBuffer, quotientStack]

/-- Stack family after one nonempty output bit has been streamed. The popped
bit is pushed onto both transfer stacks; all prior contents of those stacks
are retained underneath it. -/
noncomputable def quotientPrepareNextInputLoopPushStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool) :
    QuotientControllerStreamStacks M := by
  classical
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let scratch : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sQ, by decide⟩
  let S₁ := Function.update S out bits
  let S₂ := Function.update S₁ next
    (some (M.machine.inputAlphabet.invFun bit) :: S₁ next)
  exact Function.update S₂ scratch (bit :: S₂ scratch)

/-- The streaming transition leaves the unconsumed output suffix on sOUT. -/
@[simp] theorem quotientPrepareNextInputLoopPushStacks_out
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientPrepareNextInputLoopPushStacks M S bit bits
      (quotientStack M ⟨sOUT, by decide⟩) = bits := by
  classical
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let scratch : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sQ, by decide⟩
  let S₁ := Function.update S out bits
  let S₂ := Function.update S₁ next
    (some (M.machine.inputAlphabet.invFun bit) :: S₁ next)
  have houtNext : out ≠ next :=
    quotientStreamOut_ne_nextInput M
  have houtScratch : out ≠ scratch :=
    quotientStreamOut_ne_scratch M
  change Function.update S₂ scratch (bit :: S₂ scratch) out = bits
  rw [Function.update_of_ne houtScratch]
  have hS₂out : S₂ out = bits := by
    dsimp [S₂]
    rw [Function.update_of_ne houtNext]
    change Function.update S out bits out = bits
    rw [Function.update_self]
  rw [hS₂out]

/-- The new input symbol is placed on top of the existing next-input buffer. -/
@[simp] theorem quotientPrepareNextInputLoopPushStacks_next
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientPrepareNextInputLoopPushStacks M S bit bits
      (nextInputBuffer M) =
        some (M.machine.inputAlphabet.invFun bit) ::
          S (nextInputBuffer M) := by
  classical
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let scratch : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sQ, by decide⟩
  let S₁ := Function.update S out bits
  let S₂ := Function.update S₁ next
    (some (M.machine.inputAlphabet.invFun bit) :: S₁ next)
  have houtNext : out ≠ next :=
    quotientStreamOut_ne_nextInput M
  have hnextScratch : next ≠ scratch :=
    quotientStreamNext_ne_scratch M
  change Function.update S₂ scratch (bit :: S₂ scratch) next =
    some (M.machine.inputAlphabet.invFun bit) :: S next
  rw [Function.update_of_ne hnextScratch]
  have hS₁next : S₁ next = S next := by
    dsimp [S₁]
    exact Function.update_of_ne (Ne.symm houtNext) bits S
  change S₂ next =
    some (M.machine.inputAlphabet.invFun bit) :: S next
  dsimp [S₂]
  rw [Function.update_self, hS₁next]

/-- The new Boolean is placed on top of the quotient scratch stack. -/
@[simp] theorem quotientPrepareNextInputLoopPushStacks_scratch
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientPrepareNextInputLoopPushStacks M S bit bits
      (quotientStack M ⟨sQ, by decide⟩) =
        bit :: S (quotientStack M ⟨sQ, by decide⟩) := by
  classical
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let scratch : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sQ, by decide⟩
  let S₁ := Function.update S out bits
  let S₂ := Function.update S₁ next
    (some (M.machine.inputAlphabet.invFun bit) :: S₁ next)
  have houtScratch : out ≠ scratch :=
    quotientStreamOut_ne_scratch M
  have hnextScratch : next ≠ scratch :=
    quotientStreamNext_ne_scratch M
  change Function.update S₂ scratch (bit :: S₂ scratch) scratch =
    bit :: S scratch
  rw [Function.update_self]
  have hS₂scratch : S₂ scratch = S scratch := by
    dsimp [S₂]
    rw [Function.update_of_ne (Ne.symm hnextScratch)]
    have hS₁scratch : S₁ scratch = S scratch := by
      dsimp [S₁]
      exact Function.update_of_ne (Ne.symm houtScratch) bits S
    rw [hS₁scratch]
  rw [hS₂scratch]

/-- One nonempty streaming-loop step consumes the output head, prepends its
input-alphabet representative to nextInputBuffer, copies the Boolean to sQ,
and returns to the streaming-loop label. Destination stacks may already
contain earlier streamed bits. -/
theorem quotientPrepareNextInputLoopStmt_present_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool)
    (hOut :
      S (quotientStack M ⟨sOUT, by decide⟩) = bit :: bits) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputLoopStmt M)
      (quotientEmbedState M (some bit)) S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientPrepareNextInputLoopPushStacks M S bit bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let scratch : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sQ, by decide⟩
  let S₁ := Function.update S out bits
  let S₂ := Function.update S₁ next
    (some (M.machine.inputAlphabet.invFun bit) :: S₁ next)
  let S₃ := Function.update S₂ scratch (bit :: S₂ scratch)
  have houtNext : out ≠ next :=
    quotientStreamOut_ne_nextInput M
  have houtScratch : out ≠ scratch :=
    quotientStreamOut_ne_scratch M
  have hnextScratch : next ≠ scratch :=
    quotientStreamNext_ne_scratch M
  have hS₁out : S₁ out = bits := by
    dsimp [S₁]
    rw [Function.update_self]
  have hS₁next : S₁ next = S next := by
    dsimp [S₁]
    exact Function.update_of_ne (Ne.symm houtNext) bits S
  have hS₁scratch : S₁ scratch = S scratch := by
    dsimp [S₁]
    exact Function.update_of_ne (Ne.symm houtScratch) bits S
  have hS₂out : S₂ out = bits := by
    dsimp [S₂]
    rw [Function.update_of_ne houtNext]
    exact hS₁out
  have hS₂scratch : S₂ scratch = S scratch := by
    dsimp [S₂]
    rw [Function.update_of_ne (Ne.symm hnextScratch)]
    exact hS₁scratch
  have hhead : (S out).head? = some bit := by
    rw [hOut]
    rfl
  have htail : (S out).tail = bits := by
    rw [hOut]
    rfl
  change
    Turing.TM2.stepAux
      (quotientPrepareNextInputLoopStmt M)
      (quotientEmbedState M (some bit)) S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := S₃ }
  simp only [quotientPrepareNextInputLoopStmt, out,
    Turing.TM2.stepAux.eq_1, Turing.TM2.stepAux.eq_3,
    Turing.TM2.stepAux.eq_5, Turing.TM2.stepAux.eq_6,
    hhead, htail]
  simp only [Turing.TM2.stepAux]
  simp [out, next, scratch, quotientEmbedState, S₁, S₂, S₃,
    hS₁out, hS₁next, hS₁scratch, hS₂out, hS₂scratch,
    houtNext, houtScratch, hnextScratch, Function.update_apply]

/-- An exhausted output stack exits the streaming loop and starts cofactor
reconstruction. The pop of an empty stack is the identity update at sOUT. -/
theorem quotientPrepareNextInputLoopStmt_empty_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (hOut :
      S (quotientStack M ⟨sOUT, by decide⟩) = []) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputLoopStmt M)
      (quotientEmbedState M none) S =
      { l := some (Sum.inr quotientRestoreCofactorLabel)
        var := quotientEmbedState M none
        stk := Function.update S
          (quotientStack M ⟨sOUT, by decide⟩) [] } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  have hhead : (S out).head? = none := by
    rw [hOut]
    rfl
  have htail : (S out).tail = [] := by
    rw [hOut]
    rfl
  simp only [quotientPrepareNextInputLoopStmt, out,
    Turing.TM2.stepAux.eq_1, Turing.TM2.stepAux.eq_3,
    Turing.TM2.stepAux.eq_5, Turing.TM2.stepAux.eq_6,
    hhead, htail]
  simp only [Turing.TM2.stepAux]
  rfl

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
