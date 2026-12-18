module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2Lift
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientPersistentLayout

@[expose] public section

/-!
# TM2 controller gadgets for the persistent binary quotient wrapper

This module owns the concrete wrapper subroutines and their local transition
semantics. The enclosing controller file is kept for label dispatch and
composition of the finite statement table.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- A halted minFac invocation must enter the factor-save phase. -/
def quotientControllerMinFacReturnLabel : QuotientLiftLabel :=
  .inl (true, false)

/-- A completed quotient invocation begins the output-transfer phase. -/
def quotientControllerDivisionReturnLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 4)

/-- One dividend-preparation transition. The persistent cofactor is
stored LSB-first. Each pop pushes that bit onto the quotient dividend stack,
reversing the word to MSB-first, and pushes one width marker. On exhaustion,
a leading zero and its marker are added, so the divisor will fit the
restoring-division routine's strict half-width bound. -/
def quotientPrepareDividendStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop (persistentCofactor M)
    (fun _ head =>
      quotientEmbedState M
        (head.bind (fun symbol => symbol.map M.machine.inputAlphabet)))
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push
        (quotientStack M ⟨sNR, by decide⟩)
        (fun state =>
          match state with
          | Sum.inr (.inr (some bit)) => bit
          | _ => false)
        (Turing.TM2.Stmt.push
          (quotientStack M ⟨sW, by decide⟩)
          (fun _ => true)
          (Turing.TM2.Stmt.goto
            (fun _ => Sum.inr quotientPrepareDividendLabel))))
      (Turing.TM2.Stmt.push
        (quotientStack M ⟨sNR, by decide⟩)
        (fun _ => false)
        (Turing.TM2.Stmt.push
          (quotientStack M ⟨sW, by decide⟩)
          (fun _ => true)
          (Turing.TM2.Stmt.load
            (fun _ => Sum.inl M.machine.tm.initialState)
            (Turing.TM2.Stmt.goto
              (fun _ => Sum.inl M.machine.tm.main))))))

/-- Save each minFac output bit to the factor accumulator and to the
quotient's temporary MSB-first divisor buffer. The original output is
LSB-first, so pushing its popped bits onto sQ reverses it. -/
def quotientSaveFactorStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop (Sum.inl M.machine.tm.k₁)
    (fun _ head =>
      quotientEmbedState M
        (head.bind (fun symbol => symbol.map M.machine.outputAlphabet)))
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push (factorAccumulator M)
        (fun state =>
          match state with
          | Sum.inr (.inr (some bit)) =>
              some (some (M.machine.outputAlphabet.invFun bit))
          | _ => none)
        (Turing.TM2.Stmt.push
          (quotientStack M ⟨sQ, by decide⟩)
          (fun state =>
            match state with
            | Sum.inr (.inr (some bit)) => bit
            | _ => false)
          (Turing.TM2.Stmt.push
            (quotientStack M ⟨sCNT, by decide⟩)
            (fun _ => true)
            (Turing.TM2.Stmt.goto
              (fun _ => Sum.inr quotientControllerMinFacReturnLabel)))))
      (Turing.TM2.Stmt.push (factorAccumulator M)
        (fun _ => none)
        (Turing.TM2.Stmt.goto
          (fun _ => Sum.inr quotientAlignDivisorLabel))))

/-- Consume one dividend-width marker and one factor-length marker. Matched
positions are counted on sNT; excess width is padded by a zero on sD. The
overflow branch is unreachable when minFac's factor is at most the cofactor. -/
def quotientAlignDivisorStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sW, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.pop
        (quotientStack M ⟨sCNT, by decide⟩)
        (fun _ head => quotientEmbedState M head)
        (Turing.TM2.Stmt.branch
          (fun state =>
            match state with
            | Sum.inr (.inr (some _)) => true
            | _ => false)
          (Turing.TM2.Stmt.push
            (quotientStack M ⟨sNT, by decide⟩)
            (fun _ => true)
            (Turing.TM2.Stmt.goto
              (fun _ => Sum.inr quotientAlignDivisorLabel)))
          (Turing.TM2.Stmt.push
            (quotientStack M ⟨sD, by decide⟩)
            (fun _ => false)
            (Turing.TM2.Stmt.push
              (quotientStack M ⟨sNT, by decide⟩)
              (fun _ => true)
              (Turing.TM2.Stmt.goto
                (fun _ => Sum.inr quotientAlignDivisorLabel))))))
      (Turing.TM2.Stmt.pop
        (quotientStack M ⟨sCNT, by decide⟩)
        (fun _ head => quotientEmbedState M head)
        (Turing.TM2.Stmt.branch
          (fun state =>
            match state with
            | Sum.inr (.inr (some _)) => true
            | _ => false)
          Turing.TM2.Stmt.halt
          (Turing.TM2.Stmt.goto
            (fun _ => Sum.inr quotientRestoreWidthLabel)))))

/-- Put back the width markers stashed during alignment. This leaves sNT
empty, as required by the quotient routine's initial-stack contract. -/
def quotientRestoreWidthStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sNT, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push
        (quotientStack M ⟨sW, by decide⟩)
        (fun _ => true)
        (Turing.TM2.Stmt.goto
          (fun _ => Sum.inr quotientRestoreWidthLabel)))
      (Turing.TM2.Stmt.load
        (fun _ => quotientEmbedState M none)
        (Turing.TM2.Stmt.goto
          (fun _ => Sum.inr quotientTransferDivisorLabel))))

/-- Transfer the buffered MSB-first factor bits onto sD. Stack pushes reverse
them, yielding the LSB-first padded divisor expected by binaryQuotientProgram.
The last transition enters the quotient syntax-tree root with a clean state. -/
def quotientTransferDivisorStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sQ, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push
        (quotientStack M ⟨sD, by decide⟩)
        (fun state =>
          match state with
          | Sum.inr (.inr (some bit)) => bit
          | _ => false)
        (Turing.TM2.Stmt.goto
          (fun _ => Sum.inr quotientTransferDivisorLabel)))
      (Turing.TM2.Stmt.load
        (fun _ => quotientEmbedState M none)
        (Turing.TM2.Stmt.goto
          (fun _ =>
            Sum.inr (quotientProgramNodeLabel
              (progNodeEntry binaryQuotientProgram))))))

/-- Inspect the first LSB-first output bit. For canonical positive
binary encodings, q = 1 exactly when this bit is true and sOUT is then empty.
The impossible empty-output case halts without entering a false restart. -/
def quotientPrepareNextInputStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sOUT, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.branch
        (fun state =>
          match state with
          | Sum.inr (.inr (some true)) => true
          | _ => false)
        (Turing.TM2.Stmt.push (nextInputBuffer M)
          (fun _ => some (M.machine.inputAlphabet.invFun true))
          (Turing.TM2.Stmt.push
            (quotientStack M ⟨sQ, by decide⟩)
            (fun _ => true)
            (Turing.TM2.Stmt.pop
              (quotientStack M ⟨sOUT, by decide⟩)
              (fun _ head => quotientEmbedState M head)
              (Turing.TM2.Stmt.branch
                (fun state =>
                  match state with
                  | Sum.inr (.inr (some _)) => true
                  | _ => false)
                (Turing.TM2.Stmt.push (nextInputBuffer M)
                  (fun state =>
                    match state with
                    | Sum.inr (.inr (some bit)) =>
                        some (M.machine.inputAlphabet.invFun bit)
                    | _ => none)
                  (Turing.TM2.Stmt.push
                    (quotientStack M ⟨sQ, by decide⟩)
                    (fun state =>
                      match state with
                      | Sum.inr (.inr (some bit)) => bit
                      | _ => false)
                    (Turing.TM2.Stmt.goto
                      (fun _ => Sum.inr quotientPrepareNextInputLoopLabel))))
                (Turing.TM2.Stmt.goto
                  (fun _ => Sum.inr quotientTerminalClearDividendLabel))))))
        (Turing.TM2.Stmt.push (nextInputBuffer M)
          (fun _ => some (M.machine.inputAlphabet.invFun false))
          (Turing.TM2.Stmt.push
            (quotientStack M ⟨sQ, by decide⟩)
            (fun _ => false)
            (Turing.TM2.Stmt.goto
              (fun _ => Sum.inr quotientPrepareNextInputLoopLabel)))))
      Turing.TM2.Stmt.halt)

/-- The post-division dispatcher overwrites its incoming local state
with the popped output bit before inspecting it. Consequently its complete
TM2 statement transition is independent of the state at the return port. -/
theorem quotientPrepareNextInputStmt_stepAux_state_irrelevant
    (M : HighBandMinFacMachine)
    (state₁ state₂ : QuotientLiftGlobalState M)
    (S : ∀ k : HighBandMinFacQuotientStackIndex M,
      List (QuotientLiftGlobalAlphabet M k)) :
    Turing.TM2.stepAux (quotientPrepareNextInputStmt M) state₁ S =
      Turing.TM2.stepAux (quotientPrepareNextInputStmt M) state₂ S := by
  rfl

/-- The quotient-one branch has a concrete one-step stack semantics. For
canonical output [true], the dispatcher consumes that bit, temporarily writes
it to both transfer buffers, observes the second pop as empty, and jumps to
terminal cleanup. -/
theorem quotientPrepareNextInputStmt_one_step
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandMinFacQuotientStackIndex M,
      List (QuotientLiftGlobalAlphabet M k))
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = [true])
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputStmt M)
      (quotientEmbedState M (some true)) S =
      { l := some (Sum.inr quotientTerminalClearDividendLabel)
        var := quotientEmbedState M none
        stk :=
          Function.update
            (Function.update
              (Function.update
                (Function.update S
                  (quotientStack M ⟨sOUT, by decide⟩) [])
                (nextInputBuffer M)
                [some (M.machine.inputAlphabet.invFun true)])
              (quotientStack M ⟨sQ, by decide⟩) [true])
            (quotientStack M ⟨sOUT, by decide⟩) [] } := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let q : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sQ, by decide⟩
  let S₁ := Function.update S out []
  let S₂ := Function.update S₁ next
    [some (M.machine.inputAlphabet.invFun true)]
  let S₃ := Function.update S₂ q [true]
  let S₄ := Function.update S₃ out []
  have hOut' : S out = [true] := hOut
  have hhead : (S out).head? = some true := by
    rw [hOut']
    rfl
  have htail : (S out).tail = [] := by
    rw [hOut']
    rfl
  have houtNext : out ≠ next := by
    simp [out, next, quotientStack, nextInputBuffer]
  have houtQ : out ≠ q := by
    intro h
    have hidx := quotientStack_injective M h
    exact (by decide :
      (⟨sOUT, by decide⟩ : Fin nStacks) ≠ ⟨sQ, by decide⟩) hidx
  have hnextQ : next ≠ q := by
    simp [next, q, quotientStack, nextInputBuffer]
  have hS₁out : S₁ out = [] := by
    simp [S₁]
  have hS₁next : S₁ next = [] := by
    dsimp [S₁]
    rw [Function.update_of_ne (Ne.symm houtNext)]
    exact hNext
  have hS₁q : S₁ q = [] := by
    dsimp [S₁]
    rw [Function.update_of_ne (Ne.symm houtQ)]
    exact hQ
  have hS₂out : S₂ out = [] := by
    dsimp [S₂]
    rw [Function.update_of_ne houtNext]
    exact hS₁out
  have hS₂q : S₂ q = [] := by
    dsimp [S₂]
    rw [Function.update_of_ne (Ne.symm hnextQ)]
    exact hS₁q
  have hS₃out : S₃ out = [] := by
    dsimp [S₃]
    rw [Function.update_of_ne houtQ]
    exact hS₂out
  have hSecondStack :
      (Function.update S₂ q (true :: S₂ q)) out = [] := by
    rw [hS₂q]
    exact hS₃out
  change
    Turing.TM2.stepAux
      (quotientPrepareNextInputStmt M)
      (quotientEmbedState M (some true)) S =
      { l := some (Sum.inr quotientTerminalClearDividendLabel)
        var := quotientEmbedState M none
        stk := S₄ }
  simp only [quotientPrepareNextInputStmt, out,
    Turing.TM2.stepAux.eq_1, Turing.TM2.stepAux.eq_3,
    Turing.TM2.stepAux.eq_5, Turing.TM2.stepAux.eq_6,
    hhead, htail]
  simp only [Turing.TM2.stepAux]
  simp [out, next, q, quotientEmbedState, S₁, S₂, S₃, S₄,
    Turing.TM2.stepAux.eq_1, Turing.TM2.stepAux.eq_3,
    Turing.TM2.stepAux.eq_5, Turing.TM2.stepAux.eq_6,
    hhead, htail, hS₁next, hS₁q, hS₂q, hS₃out, hSecondStack,
    houtNext, houtQ, hnextQ, Function.update_apply]
  refine ⟨rfl, ?_⟩
  show Function.update (Function.update S₂ q (true :: S₂ q)) out [] =
    Function.update S₃ out []
  rw [hS₂q]
  all_goals rfl

/-- A positive even quotient starts with a false LSB. The dispatcher
consumes that bit, copies it to both MSB-first transfer stacks, and enters
the streaming loop without inspecting a second output bit. -/
theorem quotientPrepareNextInputStmt_even_step
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandMinFacQuotientStackIndex M,
      List (QuotientLiftGlobalAlphabet M k))
    (bits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = false :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputStmt M)
      (quotientEmbedState M (some false)) S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some false)
        stk :=
          Function.update
            (Function.update
              (Function.update S
                (quotientStack M ⟨sOUT, by decide⟩) bits)
              (nextInputBuffer M)
              [some (M.machine.inputAlphabet.invFun false)])
            (quotientStack M ⟨sQ, by decide⟩) [false] } := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let q : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sQ, by decide⟩
  let S₁ := Function.update S out bits
  let S₂ := Function.update S₁ next
    [some (M.machine.inputAlphabet.invFun false)]
  let S₃ := Function.update S₂ q [false]
  have hOut' : S out = false :: bits := hOut
  have hhead : (S out).head? = some false := by
    rw [hOut']
    rfl
  have htail : (S out).tail = bits := by
    rw [hOut']
    rfl
  have houtNext : out ≠ next := by
    simp [out, next, quotientStack, nextInputBuffer]
  have houtQ : out ≠ q := by
    intro h
    have hidx := quotientStack_injective M h
    exact (by decide :
      (⟨sOUT, by decide⟩ : Fin nStacks) ≠ ⟨sQ, by decide⟩) hidx
  have hnextQ : next ≠ q := by
    simp [next, q, quotientStack, nextInputBuffer]
  have hS₁next : S₁ next = [] :=
    (Function.update_of_ne (Ne.symm houtNext) bits S).trans hNext
  have hS₁q : S₁ q = [] :=
    (Function.update_of_ne (Ne.symm houtQ) bits S).trans hQ
  have hS₂q : S₂ q = [] :=
    (Function.update_of_ne (Ne.symm hnextQ) _ S₁).trans hS₁q
  change
    Turing.TM2.stepAux
      (quotientPrepareNextInputStmt M)
      (quotientEmbedState M (some false)) S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some false)
        stk := S₃ }
  simp only [quotientPrepareNextInputStmt, out,
    Turing.TM2.stepAux.eq_1, Turing.TM2.stepAux.eq_3,
    Turing.TM2.stepAux.eq_5, Turing.TM2.stepAux.eq_6,
    hhead, htail]
  simp only [Turing.TM2.stepAux]
  simp [out, next, q, quotientEmbedState, S₁, S₂, S₃,
    hS₁next, hS₁q, hS₂q,
    houtNext, houtQ, hnextQ, Function.update_apply]
  show Function.update S₂ q (false :: S₂ q) = S₃
  rw [hS₂q]
  all_goals rfl

/-- Stream the remaining canonical quotient bits. The next-input buffer
becomes MSB-first, while sQ is kept as a second MSB-first copy for rebuilding
the persistent LSB-first cofactor. -/
def quotientPrepareNextInputLoopStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sOUT, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push (nextInputBuffer M)
        (fun state =>
          match state with
          | Sum.inr (.inr (some bit)) =>
              some (M.machine.inputAlphabet.invFun bit)
          | _ => none)
        (Turing.TM2.Stmt.push
          (quotientStack M ⟨sQ, by decide⟩)
          (fun state =>
            match state with
            | Sum.inr (.inr (some bit)) => bit
            | _ => false)
          (Turing.TM2.Stmt.goto
            (fun _ => Sum.inr quotientPrepareNextInputLoopLabel))))
      (Turing.TM2.Stmt.goto
        (fun _ => Sum.inr quotientRestoreCofactorLabel)))

/-- sQ now contains the quotient in MSB-first order. Popping it and pushing
onto persistentCofactor restores the LSB-first representation consumed by
the dividend-preparation phase. -/
def quotientRestoreCofactorStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sQ, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push (persistentCofactor M)
        (fun state =>
          match state with
          | Sum.inr (.inr (some bit)) =>
              some (M.machine.inputAlphabet.invFun bit)
          | _ => none)
        (Turing.TM2.Stmt.goto
          (fun _ => Sum.inr quotientRestoreCofactorLabel)))
      (Turing.TM2.Stmt.goto
        (fun _ => Sum.inr quotientClearDividendLabel)))

/-- Repeatedly pop one quotient work stack. An absent head advances to the
next cleanup phase; a present head loops after consuming that symbol. -/
def quotientClearStackStmt (M : HighBandMinFacMachine)
    (i : Fin nStacks) (loopLabel : QuotientLiftLabel)
    (nextLabel : QuotientLiftGlobalLabel M) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop (quotientStack M i)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.goto
        (fun _ => Sum.inr loopLabel))
      (Turing.TM2.Stmt.goto
        (fun _ => nextLabel)))

/-- Clear the persistent next-input buffer on the quotient-one terminal path.
The pop callback records only presence, since the original input symbol is
irrelevant; when the buffer is empty the machine halts with factorAccumulator
as its sole nonempty designated output stack. -/
def quotientClearNextInputBufferStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop (nextInputBuffer M)
    (fun _ head => quotientEmbedState M (head.map (fun _ => true)))
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.goto
        (fun _ => Sum.inr quotientTerminalClearNextInputLabel))
      (Turing.TM2.Stmt.load
        (fun _ => Sum.inr (.inl (.inr none)))
        Turing.TM2.Stmt.halt))

/-!
## Odd nonterminal dispatcher snapshots

The nested odd-quotient branch is deliberately represented as a sequence of
small stack-family snapshots. Each definition is one primitive TM2 update:
consume the first true output bit, write it to the next-input and scratch
stacks, consume the second output bit, and copy it to both stacks. The
execution theorem will be assembled from local update lemmas over these
snapshots rather than one giant expansion of all nested updates.
-/

abbrev QuotientControllerGadgetStacks (M : HighBandMinFacMachine) :=
  ∀ k : HighBandMinFacQuotientStackIndex M,
    List (QuotientLiftGlobalAlphabet M k)

/-- Stack state after consuming the initial true output bit. -/
def quotientOddAfterFirstPop (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bit : Bool) (bits : List Bool) :
    QuotientControllerGadgetStacks M :=
  Function.update S (quotientStack M ⟨sOUT, by decide⟩) (bit :: bits)

/-- Stack state after copying the first output bit to the transfer buffer. -/
def quotientOddAfterFirstBufferPush (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bit : Bool) (bits : List Bool) :
    QuotientControllerGadgetStacks M :=
  Function.update (quotientOddAfterFirstPop M S bit bits)
    (nextInputBuffer M)
    (some (M.machine.inputAlphabet.invFun true) ::
      quotientOddAfterFirstPop M S bit bits (nextInputBuffer M))

/-- Stack state after copying the first output bit to the scratch quotient stack. -/
def quotientOddAfterFirstScratchPush (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bit : Bool) (bits : List Bool) :
    QuotientControllerGadgetStacks M :=
  Function.update (quotientOddAfterFirstBufferPush M S bit bits)
    (quotientStack M ⟨sQ, by decide⟩)
    (true :: quotientOddAfterFirstBufferPush M S bit bits
      (quotientStack M ⟨sQ, by decide⟩))

/-- Stack state after consuming the second output bit. -/
def quotientOddAfterSecondPop (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bit : Bool) (bits : List Bool) :
    QuotientControllerGadgetStacks M :=
  Function.update (quotientOddAfterFirstScratchPush M S bit bits)
    (quotientStack M ⟨sOUT, by decide⟩) bits

/-- Stack state after copying the second output bit to the transfer buffer. -/
def quotientOddAfterSecondBufferPush (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bit : Bool) (bits : List Bool) :
    QuotientControllerGadgetStacks M :=
  Function.update (quotientOddAfterSecondPop M S bit bits)
    (nextInputBuffer M)
    (some (M.machine.inputAlphabet.invFun bit) ::
      quotientOddAfterSecondPop M S bit bits (nextInputBuffer M))

/-- Final odd-nonterminal dispatch snapshot after copying the second bit to
both transfer stacks. -/
def quotientOddAfterSecondScratchPush (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bit : Bool) (bits : List Bool) :
    QuotientControllerGadgetStacks M :=
  Function.update (quotientOddAfterSecondBufferPush M S bit bits)
    (quotientStack M ⟨sQ, by decide⟩)
    (bit :: quotientOddAfterSecondBufferPush M S bit bits
      (quotientStack M ⟨sQ, by decide⟩))


/-! ### Local stack facts for the odd nonterminal path

These statements isolate the six updates used by the dispatcher. They are
intentionally small: each theorem describes one stack at one snapshot, so
the later TM2 transition proof does not need to normalize a giant nested
dependent Function.update expression.
-/

theorem quotientOdd_out_ne_next (M : HighBandMinFacMachine) :
    quotientStack M ⟨sOUT, by decide⟩ ≠ nextInputBuffer M := by
  simp [quotientStack, nextInputBuffer]

theorem quotientOdd_next_ne_scratch (M : HighBandMinFacMachine) :
    nextInputBuffer M ≠ quotientStack M ⟨sQ, by decide⟩ := by
  simp [quotientStack, nextInputBuffer]

theorem quotientOdd_out_ne_scratch (M : HighBandMinFacMachine) :
    quotientStack M ⟨sOUT, by decide⟩ ≠ quotientStack M ⟨sQ, by decide⟩ := by
  intro h
  have hidx := quotientStack_injective M h
  exact (by decide : (⟨sOUT, by decide⟩ : Fin nStacks) ≠ ⟨sQ, by decide⟩) hidx

theorem quotientOddAfterFirstPop_output
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientOddAfterFirstPop M S bit bits
      (quotientStack M ⟨sOUT, by decide⟩) = bit :: bits := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  rfl

theorem quotientOddAfterFirstPop_buffer
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hNext : S (nextInputBuffer M) = []) :
    quotientOddAfterFirstPop M S bit bits
      (nextInputBuffer M) = [] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterFirstPop
  exact (Function.update_of_ne (Ne.symm (quotientOdd_out_ne_next M)) _ _).trans hNext

theorem quotientOddAfterFirstPop_scratch
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    quotientOddAfterFirstPop M S bit bits
      (quotientStack M ⟨sQ, by decide⟩) = [] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterFirstPop
  exact (Function.update_of_ne (Ne.symm (quotientOdd_out_ne_scratch M)) _ _).trans hQ

theorem quotientOddAfterFirstBufferPush_output
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientOddAfterFirstBufferPush M S bit bits
      (quotientStack M ⟨sOUT, by decide⟩) = bit :: bits := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterFirstBufferPush
  exact (Function.update_of_ne (quotientOdd_out_ne_next M) _ _).trans
    (quotientOddAfterFirstPop_output M S bit bits)

theorem quotientOddAfterFirstBufferPush_buffer
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hNext : S (nextInputBuffer M) = []) :
    quotientOddAfterFirstBufferPush M S bit bits
      (nextInputBuffer M) = [some (M.machine.inputAlphabet.invFun true)] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  show some (M.machine.inputAlphabet.invFun true) :: quotientOddAfterFirstPop M S bit bits (nextInputBuffer M) = [some (M.machine.inputAlphabet.invFun true)]
  rw [quotientOddAfterFirstPop_buffer M S bit bits hNext] <;> rfl

theorem quotientOddAfterFirstBufferPush_scratch
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    quotientOddAfterFirstBufferPush M S bit bits
      (quotientStack M ⟨sQ, by decide⟩) = [] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterFirstBufferPush
  exact (Function.update_of_ne (Ne.symm (quotientOdd_next_ne_scratch M)) _ _).trans
    (quotientOddAfterFirstPop_scratch M S bit bits hQ)

theorem quotientOddAfterFirstScratchPush_output
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientOddAfterFirstScratchPush M S bit bits
      (quotientStack M ⟨sOUT, by decide⟩) = bit :: bits := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterFirstScratchPush
  exact (Function.update_of_ne (quotientOdd_out_ne_scratch M) _ _).trans
    (quotientOddAfterFirstBufferPush_output M S bit bits)

theorem quotientOddAfterFirstScratchPush_buffer
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hNext : S (nextInputBuffer M) = []) :
    quotientOddAfterFirstScratchPush M S bit bits
      (nextInputBuffer M) = [some (M.machine.inputAlphabet.invFun true)] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterFirstScratchPush
  exact (Function.update_of_ne (quotientOdd_next_ne_scratch M) _ _).trans
    (quotientOddAfterFirstBufferPush_buffer M S bit bits hNext)

theorem quotientOddAfterFirstScratchPush_scratch
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    quotientOddAfterFirstScratchPush M S bit bits
      (quotientStack M ⟨sQ, by decide⟩) = [true] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  show true :: quotientOddAfterFirstBufferPush M S bit bits (quotientStack M ⟨sQ, by decide⟩) = [true]
  rw [quotientOddAfterFirstBufferPush_scratch M S bit bits hQ] <;> rfl

theorem quotientOddAfterSecondPop_output
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientOddAfterSecondPop M S bit bits
      (quotientStack M ⟨sOUT, by decide⟩) = bits := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  rfl

theorem quotientOddAfterSecondPop_buffer
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hNext : S (nextInputBuffer M) = []) :
    quotientOddAfterSecondPop M S bit bits
      (nextInputBuffer M) = [some (M.machine.inputAlphabet.invFun true)] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterSecondPop
  exact (Function.update_of_ne (Ne.symm (quotientOdd_out_ne_next M)) _ _).trans
    (quotientOddAfterFirstScratchPush_buffer M S bit bits hNext)

theorem quotientOddAfterSecondPop_scratch
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    quotientOddAfterSecondPop M S bit bits
      (quotientStack M ⟨sQ, by decide⟩) = [true] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterSecondPop
  exact (Function.update_of_ne (Ne.symm (quotientOdd_out_ne_scratch M)) _ _).trans
    (quotientOddAfterFirstScratchPush_scratch M S bit bits hQ)

theorem quotientOddAfterSecondBufferPush_output
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientOddAfterSecondBufferPush M S bit bits
      (quotientStack M ⟨sOUT, by decide⟩) = bits := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterSecondBufferPush
  exact (Function.update_of_ne (quotientOdd_out_ne_next M) _ _).trans
    (quotientOddAfterSecondPop_output M S bit bits)

theorem quotientOddAfterSecondBufferPush_buffer
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hNext : S (nextInputBuffer M) = []) :
    quotientOddAfterSecondBufferPush M S bit bits
      (nextInputBuffer M) = [some (M.machine.inputAlphabet.invFun bit),
          some (M.machine.inputAlphabet.invFun true)] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  show some (M.machine.inputAlphabet.invFun bit) :: quotientOddAfterSecondPop M S bit bits (nextInputBuffer M) = [some (M.machine.inputAlphabet.invFun bit), some (M.machine.inputAlphabet.invFun true)]
  rw [quotientOddAfterSecondPop_buffer M S bit bits hNext] <;> rfl

theorem quotientOddAfterSecondBufferPush_scratch
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    quotientOddAfterSecondBufferPush M S bit bits
      (quotientStack M ⟨sQ, by decide⟩) = [true] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterSecondBufferPush
  exact (Function.update_of_ne (Ne.symm (quotientOdd_next_ne_scratch M)) _ _).trans
    (quotientOddAfterSecondPop_scratch M S bit bits hQ)

theorem quotientOddAfterSecondScratchPush_output
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientOddAfterSecondScratchPush M S bit bits
      (quotientStack M ⟨sOUT, by decide⟩) = bits := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterSecondScratchPush
  exact (Function.update_of_ne (quotientOdd_out_ne_scratch M) _ _).trans
    (quotientOddAfterSecondBufferPush_output M S bit bits)

theorem quotientOddAfterSecondScratchPush_scratch
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    quotientOddAfterSecondScratchPush M S bit bits
      (quotientStack M ⟨sQ, by decide⟩) = [bit, true] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  show bit :: quotientOddAfterSecondBufferPush M S bit bits (quotientStack M ⟨sQ, by decide⟩) = [bit, true]
  rw [quotientOddAfterSecondBufferPush_scratch M S bit bits hQ] <;> rfl

theorem quotientOddAfterSecondScratchPush_buffer
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (hNext : S (nextInputBuffer M) = []) :
    quotientOddAfterSecondScratchPush M S bit bits
      (nextInputBuffer M) = [some (M.machine.inputAlphabet.invFun bit),
          some (M.machine.inputAlphabet.invFun true)] := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientOddAfterSecondScratchPush
  exact (Function.update_of_ne (quotientOdd_next_ne_scratch M) _ _).trans
    (quotientOddAfterSecondBufferPush_buffer M S bit bits hNext)


end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
