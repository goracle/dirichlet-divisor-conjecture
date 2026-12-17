module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientPersistentLayout

@[expose] public section

/-!
# Finite-control compiler for the quotient source language

Each syntax-tree occurrence receives its own finite label. Sequential
composition is wired by directing the first child to the second; a loop pops
one controller bit, dispatches to the matching body, and directs both body
exits back to the loop label. A read uses the same pop-and-dispatch pattern,
with a third branch for an empty stack.

The resulting TM2 table has finite labels (the syntax tree's node type),
sixteen Boolean stacks, and finite internal state Option Bool. No unbounded
continuation stack or dynamic program counter is introduced.

This module constructs the finite-control statement table and proves its
label type is finite. The full multi-step simulation theorem and its timed
lifting into the persistent minFac controller remain subsequent obligations.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2Compiler

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog

/-- A finite label for every occurrence in the syntax tree of a source
program. The outer Sum constructor marks the current node; inner constructors
identify its child occurrences. -/
def ProgNode : Prog → Type
  | .skip => Unit
  | .push _ _ => Unit
  | .read _ pt pf pe =>
      Unit ⊕ (ProgNode pt ⊕ (ProgNode pf ⊕ ProgNode pe))
  | .seq p q => Unit ⊕ (ProgNode p ⊕ ProgNode q)
  | .loop _ pt pf => Unit ⊕ (ProgNode pt ⊕ ProgNode pf)

/-- Entry label of a source-program syntax tree. -/
def progNodeEntry : (p : Prog) → ProgNode p
  | .skip => ()
  | .push _ _ => ()
  | .read _ _ _ _ => Sum.inl ()
  | .seq _ _ => Sum.inl ()
  | .loop _ _ _ => Sum.inl ()

/-- Every syntax-tree label type is finite. -/
theorem progNode_finite : ∀ p : Prog, Finite (ProgNode p) := by
  intro p
  induction p with
  | skip =>
      change Finite Unit
      infer_instance
  | push k b =>
      change Finite Unit
      infer_instance
  | read k pt pf pe hpt hpf hpe =>
      change Finite (Unit ⊕ (ProgNode pt ⊕ (ProgNode pf ⊕ ProgNode pe)))
      letI : Finite (ProgNode pt) := hpt
      letI : Finite (ProgNode pf) := hpf
      letI : Finite (ProgNode pe) := hpe
      infer_instance
  | seq p q hp hq =>
      change Finite (Unit ⊕ (ProgNode p ⊕ ProgNode q))
      letI : Finite (ProgNode p) := hp
      letI : Finite (ProgNode q) := hq
      infer_instance
  | loop k pt pf hpt hpf =>
      change Finite (Unit ⊕ (ProgNode pt ⊕ ProgNode pf))
      letI : Finite (ProgNode pt) := hpt
      letI : Finite (ProgNode pf) := hpf
      infer_instance

/-- Finiteness of the labels in explicit typeclass form. -/
noncomputable def progNodeFintype (p : Prog) : Fintype (ProgNode p) := by
  letI : Finite (ProgNode p) := progNode_finite p
  exact Fintype.ofFinite (ProgNode p)

/-- The proposition-level form of the source program's finite stack
footprint. -/
def StackIndicesBelow (n : ℕ) : Prog → Prop
  | .skip => True
  | .push k _ => k < n
  | .read k pt pf pe =>
      k < n ∧ StackIndicesBelow n pt ∧
        StackIndicesBelow n pf ∧ StackIndicesBelow n pe
  | .seq p q => StackIndicesBelow n p ∧ StackIndicesBelow n q
  | .loop k pt pf =>
      k < n ∧ StackIndicesBelow n pt ∧ StackIndicesBelow n pf

/-- The Boolean stack-footprint checker is equivalent to the proposition
used by the compiler. -/
theorem stackIndicesBelow_iff (n : ℕ) (p : Prog) :
    p.StacksBelow n = true ↔ StackIndicesBelow n p := by
  induction p with
  | skip =>
      simp [Prog.StacksBelow, StackIndicesBelow]
  | push k b =>
      simp [Prog.StacksBelow, StackIndicesBelow]
  | read k pt pf pe hpt hpf hpe =>
      simp [Prog.StacksBelow, StackIndicesBelow, hpt, hpf, hpe, and_assoc]
  | seq p q hp hq =>
      simp [Prog.StacksBelow, StackIndicesBelow, hp, hq, and_assoc]
  | loop k pt pf hpt hpf =>
      simp [Prog.StacksBelow, StackIndicesBelow, hpt, hpf, and_assoc]

/-- The sixteen Boolean stack alphabet used by the quotient program. -/
abbrev QuotientGamma := fun _ : Fin nStacks => Bool

/-- TM2 statements over the reserved quotient stack alphabet. -/
abbrev QuotientStmt (Λ : Type) :=
  Turing.TM2.Stmt QuotientGamma Λ (Option Bool)

/-- Continue at a label, or reset the finite local state and halt. -/
def jumpStmt {Λ : Type} (target : Option Λ) : QuotientStmt Λ :=
  match target with
  | some label => Turing.TM2.Stmt.goto (fun _ => label)
  | none =>
      Turing.TM2.Stmt.load (fun _ => none) Turing.TM2.Stmt.halt

/-- Pop one Boolean stack and dispatch on the popped symbol. -/
def popDispatch {Λ : Type} (stack : Fin nStacks)
    (onTrue onFalse onEmpty : Option Λ) : QuotientStmt Λ :=
  Turing.TM2.Stmt.pop stack (fun _ head => head)
    (Turing.TM2.Stmt.branch
      (fun s => s = some true)
      (jumpStmt onTrue)
      (Turing.TM2.Stmt.branch
        (fun s => s.isSome)
        (jumpStmt onFalse)
        (jumpStmt onEmpty)))

/-- Compile one syntax subtree into statements indexed by its embedded
syntax-tree labels. The embed map places this subtree in the complete
program's label type; exit is its statically determined continuation. -/
noncomputable def compileAt (whole : Prog) :
    (p : Prog) →
    (embed : ProgNode p → ProgNode whole) →
    (exit : Option (ProgNode whole)) →
    StackIndicesBelow nStacks p →
    ProgNode p →
    QuotientStmt (ProgNode whole)
  | p, embed, exit, h, node =>
      match p with
      | .skip =>
          jumpStmt exit
      | .push k b =>
          Turing.TM2.Stmt.push ⟨k, h⟩ (fun _ => b) (jumpStmt exit)
      | .read k pt pf pe =>
          have hk : k < nStacks := h.1
          have hpt : StackIndicesBelow nStacks pt := h.2.1
          have hpf : StackIndicesBelow nStacks pf := h.2.2.1
          have hpe : StackIndicesBelow nStacks pe := h.2.2.2
          match node with
          | Sum.inl () =>
              popDispatch ⟨k, hk⟩
                (some (embed (Sum.inr (Sum.inl (progNodeEntry pt)))))
                (some (embed (Sum.inr (Sum.inr (Sum.inl (progNodeEntry pf))))))
                (some (embed (Sum.inr (Sum.inr (Sum.inr (progNodeEntry pe))))))
          | Sum.inr (Sum.inl child) =>
              compileAt whole pt
                (fun x => embed (Sum.inr (Sum.inl x))) exit hpt child
          | Sum.inr (Sum.inr (Sum.inl child)) =>
              compileAt whole pf
                (fun x => embed (Sum.inr (Sum.inr (Sum.inl x)))) exit hpf child
          | Sum.inr (Sum.inr (Sum.inr child)) =>
              compileAt whole pe
                (fun x => embed (Sum.inr (Sum.inr (Sum.inr x)))) exit hpe child
      | .seq p q =>
          have hp : StackIndicesBelow nStacks p := h.1
          have hq : StackIndicesBelow nStacks q := h.2
          match node with
          | Sum.inl () =>
              jumpStmt (some (embed
                (Sum.inr (Sum.inl (progNodeEntry p)))))
          | Sum.inr (Sum.inl child) =>
              compileAt whole p
                (fun x => embed (Sum.inr (Sum.inl x)))
                (some (embed (Sum.inr (Sum.inr (progNodeEntry q)))))
                hp child
          | Sum.inr (Sum.inr child) =>
              compileAt whole q
                (fun x => embed (Sum.inr (Sum.inr x))) exit hq child
      | .loop k pt pf =>
          have hk : k < nStacks := h.1
          have hpt : StackIndicesBelow nStacks pt := h.2.1
          have hpf : StackIndicesBelow nStacks pf := h.2.2
          match node with
          | Sum.inl () =>
              popDispatch ⟨k, hk⟩
                (some (embed (Sum.inr (Sum.inl (progNodeEntry pt)))))
                (some (embed (Sum.inr (Sum.inr (progNodeEntry pf)))))
                exit
          | Sum.inr (Sum.inl child) =>
              compileAt whole pt
                (fun x => embed (Sum.inr (Sum.inl x)))
                (some (embed (Sum.inl ()))) hpt child
          | Sum.inr (Sum.inr child) =>
              compileAt whole pf
                (fun x => embed (Sum.inr (Sum.inr x)))
                (some (embed (Sum.inl ()))) hpf child
termination_by p => sizeOf p
decreasing_by all_goals simp_wf <;> omega

/-- The concrete finite-control TM2 statement table for the complete
binary quotient source program. Its labels are the finite syntax-tree
occurrences, and all sixteen source stacks map to Fin 16. -/
noncomputable def binaryQuotientTM2Program :
    ProgNode binaryQuotientProgram →
      QuotientStmt (ProgNode binaryQuotientProgram) :=
  compileAt binaryQuotientProgram binaryQuotientProgram
    (fun x => x) none
    ((stackIndicesBelow_iff nStacks binaryQuotientProgram).1
      binaryQuotientProgram_stacks)

/-! ### Finite-machine package -/

/-- The compiled quotient control table as a genuine finite-alphabet TM2.
The public input is the MSB-first dividend stack and the public output is
the canonical LSB-first quotient stack. Width markers and divisor bits are
prepared on their reserved auxiliary stacks by the surrounding wrapper. -/
noncomputable def binaryQuotientFinTM2 : Turing.FinTM2 := by
  letI : DecidableEq (Fin nStacks) := inferInstance
  letI : Fintype (Fin nStacks) := inferInstance
  letI : Fintype (ProgNode binaryQuotientProgram) :=
    progNodeFintype binaryQuotientProgram
  letI : Fintype (Option Bool) := inferInstance
  letI : Fintype Bool := inferInstance
  exact
    { K := Fin nStacks
      kDecidableEq := inferInstance
      kFin := inferInstance
      k₀ := ⟨sNR, by decide⟩
      k₁ := ⟨sOUT, by decide⟩
      Γ := QuotientGamma
      Λ := ProgNode binaryQuotientProgram
      main := progNodeEntry binaryQuotientProgram
      ΛFin := inferInstance
      σ := Option Bool
      initialState := none
      σFin := inferInstance
      Γk₀Fin := inferInstance
      m := binaryQuotientTM2Program }

/-- Every stack alphabet in the compiled quotient machine is finite. -/
theorem binaryQuotientFinTM2_finiteAlphabets :
    ∀ k, Finite ((binaryQuotientFinTM2).Γ k) := by
  intro k
  change Finite Bool
  exact Finite.of_fintype Bool

/-- The compiled quotient control table has a finite label type. -/
theorem binaryQuotientTM2Program_finiteLabels :
    Finite (ProgNode binaryQuotientProgram) :=
  progNode_finite binaryQuotientProgram

/-- The internal TM2 memory is finite. -/
theorem quotientLocalState_finite : Finite (Option Bool) :=
  Finite.of_fintype (Option Bool)

/-- The quotient stack index and symbol alphabets are finite. -/
theorem quotientStacks_finite :
    Finite (Fin nStacks) ∧ Finite Bool :=
  ⟨Finite.of_fintype (Fin nStacks), Finite.of_fintype Bool⟩

/-- At a source skip node, the compiler jumps to the statically supplied
continuation, or resets state and halts when the continuation is absent. -/
theorem compileAt_skip
    (whole : Prog) (embed : ProgNode Prog.skip → ProgNode whole)
    (exit : Option (ProgNode whole))
    (hskip : StackIndicesBelow nStacks Prog.skip) :
    compileAt whole Prog.skip embed exit hskip (progNodeEntry Prog.skip) =
      jumpStmt exit := by
  simp [compileAt]

/-- At a source push node, the generated statement pushes the same bit
to the same finite stack and then jumps to its continuation. -/
theorem compileAt_push
    (whole : Prog) (k : ℕ) (b : Bool)
    (embed : ProgNode (Prog.push k b) → ProgNode whole)
    (exit : Option (ProgNode whole))
    (hk : StackIndicesBelow nStacks (Prog.push k b)) :
    compileAt whole (Prog.push k b) embed exit hk
      (progNodeEntry (Prog.push k b)) =
        Turing.TM2.Stmt.push ⟨k, hk⟩ (fun _ => b) (jumpStmt exit) := by
  simp [compileAt]

end HighBandBinaryQuotientTM2Compiler
end ThreeTen
end DirichletDivisor
