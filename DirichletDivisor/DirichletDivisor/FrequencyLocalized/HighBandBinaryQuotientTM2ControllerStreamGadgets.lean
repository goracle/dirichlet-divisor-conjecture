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

/-- Stable finite indices for the two quotient stacks used by the
streaming loop. Reusing these definitions avoids generating distinct proof
terms for the same dependent stack index in update snapshots and theorem
statements. -/
abbrev quotientStreamOutIndex : Fin nStacks :=
  ⟨sOUT, by decide⟩

abbrev quotientStreamScratchIndex : Fin nStacks :=
  ⟨sQ, by decide⟩

/-- These are written as the sum constructors rather than through
quotientStack, so the Boolean alphabet reduces directly in dependent goals. -/
abbrev quotientStreamOutStack (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientStackIndex M :=
  Sum.inr (Sum.inr quotientStreamOutIndex)

abbrev quotientStreamScratchStack (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientStackIndex M :=
  Sum.inr (Sum.inr quotientStreamScratchIndex)

private theorem quotientStreamOut_ne_nextInput
    (M : HighBandMinFacMachine) :
    quotientStreamOutStack M ≠ nextInputBuffer M := by
  simp [quotientStreamOutStack, quotientStreamOutIndex, nextInputBuffer]

private theorem quotientStreamOut_ne_scratch
    (M : HighBandMinFacMachine) :
    quotientStreamOutStack M ≠
      quotientStreamScratchStack M := by
  intro h
  have h₁ :
      Sum.inr quotientStreamOutIndex =
        Sum.inr quotientStreamScratchIndex := by
    injection h
  have hidx : quotientStreamOutIndex = quotientStreamScratchIndex := by
    injection h₁
  exact (by decide :
    quotientStreamOutIndex ≠ quotientStreamScratchIndex) hidx

private theorem quotientStreamNext_ne_scratch
    (M : HighBandMinFacMachine) :
    nextInputBuffer M ≠ quotientStreamScratchStack M := by
  simp [nextInputBuffer, quotientStreamScratchStack, quotientStreamScratchIndex]

/-- Updating a dependent stack family at its queried index returns
the supplied stack. -/
private theorem quotientStream_update_same
    {ι : Type} [DecidableEq ι] {A : ι → Type}
    (S : ∀ i, List (A i)) (i : ι) (xs : List (A i)) :
    Function.update S i xs i = xs := by
  classical
  simp [Function.update]

/-- Updating a dependent stack family away from the queried index leaves
that stack unchanged. -/
private theorem quotientStream_update_ne
    {ι : Type} [DecidableEq ι] {A : ι → Type}
    (S : ∀ i, List (A i)) (i j : ι) (xs : List (A i))
    (h : i ≠ j) :
    Function.update S i xs j = S j := by
  exact Function.update_of_ne (Ne.symm h) xs S

/-- Stack family after one nonempty output bit has been streamed. The popped
bit is pushed onto both transfer stacks; all prior contents of those stacks
are retained underneath it. -/
noncomputable def quotientPrepareNextInputLoopPushStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool) :
    QuotientControllerStreamStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStreamOutStack M
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let scratch : HighBandMinFacQuotientStackIndex M :=
    quotientStreamScratchStack M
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
      (quotientStreamOutStack M) = bits := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out := quotientStreamOutStack M
  let next := nextInputBuffer M
  let scratch := quotientStreamScratchStack M
  let S₁ := Function.update S out bits
  let pushed := some (M.machine.inputAlphabet.invFun bit) :: S₁ next
  let S₂ := Function.update S₁ next pushed
  let S₃ := Function.update S₂ scratch (bit :: S₂ scratch)
  change S₃ out = bits
  change Function.update S₂ scratch (bit :: S₂ scratch) out = bits
  rw [quotientStream_update_ne S₂ scratch out _
    (Ne.symm (quotientStreamOut_ne_scratch M))]
  change Function.update S₁ next pushed out = bits
  rw [quotientStream_update_ne S₁ next out pushed
    (Ne.symm (quotientStreamOut_ne_nextInput M))]
  change Function.update S out bits out = bits
  exact quotientStream_update_same S out bits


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
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out := quotientStreamOutStack M
  let next := nextInputBuffer M
  let scratch := quotientStreamScratchStack M
  let S₁ := Function.update S out bits
  let pushed := some (M.machine.inputAlphabet.invFun bit) :: S₁ next
  let S₂ := Function.update S₁ next pushed
  let S₃ := Function.update S₂ scratch (bit :: S₂ scratch)
  change S₃ next = some (M.machine.inputAlphabet.invFun bit) :: S next
  rw [quotientStream_update_ne S₂ scratch next _
    (Ne.symm (quotientStreamNext_ne_scratch M))]
  change Function.update S₁ next pushed =
    some (M.machine.inputAlphabet.invFun bit) :: S next
  rw [quotientStream_update_same S₁ next pushed]
  change some (M.machine.inputAlphabet.invFun bit) :: S₁ next =
    some (M.machine.inputAlphabet.invFun bit) :: S next
  exact congrArg
    (fun xs => some (M.machine.inputAlphabet.invFun bit) :: xs)
    (quotientStream_update_ne S out next bits
      (quotientStreamOut_ne_nextInput M))


/-- The new Boolean is placed on top of the quotient scratch stack. -/
@[simp] theorem quotientPrepareNextInputLoopPushStacks_scratch
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientPrepareNextInputLoopPushStacks M S bit bits
      (quotientStreamScratchStack M) =
        bit :: S (quotientStreamScratchStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out := quotientStreamOutStack M
  let next := nextInputBuffer M
  let scratch := quotientStreamScratchStack M
  let S₁ := Function.update S out bits
  let pushed := some (M.machine.inputAlphabet.invFun bit) :: S₁ next
  let S₂ := Function.update S₁ next pushed
  let S₃ := Function.update S₂ scratch (bit :: S₂ scratch)
  change S₃ scratch = bit :: S scratch
  rw [quotientStream_update_same S₂ scratch (bit :: S₂ scratch)]
  change bit :: S₂ scratch = bit :: S scratch
  change bit :: Function.update S₁ next pushed scratch =
    bit :: S scratch
  rw [quotientStream_update_ne S₁ next scratch pushed
    (quotientStreamNext_ne_scratch M)]
  change bit :: Function.update S out bits scratch =
    bit :: S scratch
  exact congrArg (fun xs => bit :: xs)
    (quotientStream_update_ne S out scratch bits
      (quotientStreamOut_ne_scratch M))


/-- One nonempty streaming-loop step consumes the output head, prepends its
input-alphabet representative to nextInputBuffer, copies the Boolean to sQ,
and returns to the streaming-loop label. Destination stacks may already
contain earlier streamed bits. -/
theorem quotientPrepareNextInputLoopStmt_present_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bit : Bool) (bits : List Bool)
    (hOut :
      S (quotientStreamOutStack M) = bit :: bits) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputLoopStmt M)
      (quotientEmbedState M (some bit)) S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientPrepareNextInputLoopPushStacks M S bit bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStreamOutStack M
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let scratch : HighBandMinFacQuotientStackIndex M :=
    quotientStreamScratchStack M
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
  have hS₁out : S₁ out = bits :=
    quotientStream_update_same S out bits
  have hS₁next : S₁ next = S next :=
    Function.update_of_ne (Ne.symm houtNext) bits S
  have hS₁scratch : S₁ scratch = S scratch :=
    Function.update_of_ne (Ne.symm houtScratch) bits S
  have hS₂out : S₂ out = bits := by
    dsimp [S₂]
    exact quotientStream_update_ne S₁ next out _ (Ne.symm houtNext)
  have hS₂next : S₂ next =
      some (M.machine.inputAlphabet.invFun bit) :: S₁ next := by
    dsimp [S₂]
    exact quotientStream_update_same S₁ next _
  have hS₂scratch : S₂ scratch = S scratch := by
    dsimp [S₂]
    rw [Function.update_of_ne (Ne.symm hnextScratch)]
    exact hS₁scratch
  have hS₃out : S₃ out = bits := by
    dsimp [S₃]
    exact quotientStream_update_ne S₂ scratch out _ (Ne.symm houtScratch)
  have hS₃next : S₃ next =
      some (M.machine.inputAlphabet.invFun bit) :: S₁ next := by
    dsimp [S₃]
    exact quotientStream_update_ne S₂ scratch next _ (Ne.symm hnextScratch)
  have hS₃scratch : S₃ scratch =
      bit :: S scratch := by
    dsimp [S₃]
    rw [quotientStream_update_same S₂ scratch _]
    exact congrArg (fun xs => bit :: xs) hS₂scratch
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
    hS₁out, hS₁next, hS₁scratch, hS₂out, hS₂next,
    hS₂scratch, hS₃out, hS₃next, hS₃scratch,
    houtNext, houtScratch, hnextScratch, Function.update_apply]

/-- An exhausted output stack exits the streaming loop and starts cofactor
reconstruction. The pop of an empty stack is the identity update at sOUT. -/
theorem quotientPrepareNextInputLoopStmt_empty_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (hOut :
      S (quotientStreamOutStack M) = []) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputLoopStmt M)
      (quotientEmbedState M none) S =
      { l := some (Sum.inr quotientRestoreCofactorLabel)
        var := quotientEmbedState M none
        stk := Function.update S
          (quotientStreamOutStack M) [] } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hhead :
      (S (quotientStreamOutStack M)).head? = none := by
    rw [hOut]
    rfl
  have htail :
      (S (quotientStreamOutStack M)).tail = [] := by
    rw [hOut]
    rfl
  simp only [quotientPrepareNextInputLoopStmt,
    Turing.TM2.stepAux.eq_1, Turing.TM2.stepAux.eq_3,
    Turing.TM2.stepAux.eq_5, Turing.TM2.stepAux.eq_6,
    hhead, htail]
  simp only [Turing.TM2.stepAux]
  rfl

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
