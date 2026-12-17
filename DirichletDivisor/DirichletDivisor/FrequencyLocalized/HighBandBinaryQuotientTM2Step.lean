module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2Compiler

@[expose] public section

/-!
# One-step semantics of the binary quotient TM2 compiler

This file identifies the exact TM2 configuration after executing the
statement at the entry label of any source-program subtree. In particular,
a source read/loop controller pop and its three-way dispatch are one TM2
transition, because the nested statement is interpreted by TM2.stepAux.
The recursive multi-step simulation and its time bound are separate goals.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2Step

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Compiler

/-- Restrict the source stack family to the sixteen reserved Boolean stacks. -/
def quotientStackView (S : Stacks) : Fin nStacks → List Bool :=
  fun i => S i.val

/-- Restrict a source-stack update to the finite quotient stack family. -/
theorem quotientStackView_update
    (S : Stacks) (k : ℕ) (hk : k < nStacks) (xs : List Bool) :
    quotientStackView (Function.update S k xs) =
      Function.update (quotientStackView S) ⟨k, hk⟩ xs := by
  funext i
  by_cases hi : i = ⟨k, hk⟩
  · subst i
    simp [quotientStackView, Function.update_self]
  · have hiv : i.val ≠ k := by
      intro hval
      exact hi (Fin.ext hval)
    simp [quotientStackView, Function.update_apply, hi, hiv]

/-- A source stack family represented on the TM2 quotient-stack indices. -/
def quotientConfig (whole : Prog)
    (label : Option (ProgNode whole)) (state : Option Bool) (S : Stacks) :
    Turing.TM2.Cfg QuotientGamma (ProgNode whole) (Option Bool) :=
  ⟨label, state, quotientStackView S⟩

/-- A terminal continuation resets the finite local state; an ordinary
continuation preserves it. -/
def quotientJumpState {Λ : Type} (exit : Option Λ) (state : Option Bool) :
    Option Bool :=
  exit.elim none (fun _ => state)

/-- The exact configuration reached by the statement at a subtree's entry
label, expressed directly in terms of its source stack state. -/
def compileAtEntryConfig (whole : Prog) (p : Prog)
    (embed : ProgNode p → ProgNode whole)
    (exit : Option (ProgNode whole)) (state : Option Bool) (S : Stacks) :
    Turing.TM2.Cfg QuotientGamma (ProgNode whole) (Option Bool) :=
  match p with
  | .skip =>
      quotientConfig whole exit (quotientJumpState exit state) S
  | .push k b =>
      quotientConfig whole exit (quotientJumpState exit state)
        (Function.update S k (b :: S k))
  | .read k pt pf pe =>
      match S k with
      | true :: _ =>
          quotientConfig whole
            (some (embed (Sum.inr (Sum.inl (progNodeEntry pt)))))
            (some true) (Function.update S k (S k).tail)
      | false :: _ =>
          quotientConfig whole
            (some (embed (Sum.inr (Sum.inr (Sum.inl (progNodeEntry pf))))))
            (some false) (Function.update S k (S k).tail)
      | [] =>
          quotientConfig whole
            (some (embed (Sum.inr (Sum.inr (Sum.inr (progNodeEntry pe))))))
            none (Function.update S k (S k).tail)
  | .seq p q =>
      quotientConfig whole
        (some (embed (Sum.inr (Sum.inl (progNodeEntry p)))))
        state S
  | .loop k pt pf =>
      match S k with
      | true :: _ =>
          quotientConfig whole
            (some (embed (Sum.inr (Sum.inl (progNodeEntry pt)))))
            (some true) (Function.update S k (S k).tail)
      | false :: _ =>
          quotientConfig whole
            (some (embed (Sum.inr (Sum.inr (progNodeEntry pf)))))
            (some false) (Function.update S k (S k).tail)
      | [] =>
          quotientConfig whole exit none (Function.update S k (S k).tail)

/-- Executing the compiled statement at a subtree's entry label performs
exactly the corresponding source operation and transfers control to the
selected child/continuation label. -/
theorem compileAt_entry_step
    (whole p : Prog)
    (embed : ProgNode p → ProgNode whole)
    (exit : Option (ProgNode whole))
    (h : StackIndicesBelow nStacks p)
    (state : Option Bool) (S : Stacks) :
    Turing.TM2.stepAux
      (compileAt whole p embed exit h (progNodeEntry p))
      state (quotientStackView S) =
      compileAtEntryConfig whole p embed exit state S := by
  cases p with
  | skip =>
      rw [compileAt_skip whole embed exit h]
      cases exit <;>
        simp [progNodeEntry, compileAtEntryConfig,
          quotientConfig, quotientJumpState, quotientStackView,
          jumpStmt, Turing.TM2.stepAux]
  | push k b =>
      have hk : k < nStacks := h
      have hview := quotientStackView_update S k hk (b :: S k)
      rw [compileAt_push whole k b embed exit h]
      cases exit <;>
        simp [progNodeEntry, compileAtEntryConfig,
          quotientConfig, quotientJumpState, quotientStackView,
          jumpStmt, Turing.TM2.stepAux, hview]
  | read k pt pf pe =>
      have hk : k < nStacks := h.1
      cases hs : S k with
      | nil =>
          simp [compileAt, progNodeEntry, compileAtEntryConfig,
            quotientConfig, quotientStackView, quotientStackView_update,
            popDispatch, jumpStmt, Turing.TM2.stepAux, hk, hs]
      | cons b tl =>
          cases b <;>
            simp [compileAt, progNodeEntry, compileAtEntryConfig,
              quotientConfig, quotientStackView, quotientStackView_update,
              popDispatch, jumpStmt, Turing.TM2.stepAux, hk, hs]
  | seq p q =>
      simp [compileAt, progNodeEntry, compileAtEntryConfig,
        quotientConfig, quotientStackView, jumpStmt, Turing.TM2.stepAux]
  | loop k pt pf =>
      have hk : k < nStacks := h.1
      cases hs : S k with
      | nil =>
          cases exit <;>
            simp [compileAt, progNodeEntry, compileAtEntryConfig,
              quotientConfig, quotientStackView, quotientStackView_update,
              popDispatch, jumpStmt, quotientJumpState,
              Turing.TM2.stepAux, hk, hs]
      | cons b tl =>
          cases b <;>
            simp [compileAt, progNodeEntry, compileAtEntryConfig,
              quotientConfig, quotientStackView, quotientStackView_update,
              popDispatch, jumpStmt, Turing.TM2.stepAux, hk, hs]

/-- At the fixed quotient program's root, the one-step statement is
precisely the root case of compileAt_entry_step. -/
theorem binaryQuotientTM2Program_entry_step
    (state : Option Bool) (S : Stacks) :
    Turing.TM2.stepAux
      (binaryQuotientTM2Program (progNodeEntry binaryQuotientProgram))
      state (quotientStackView S) =
      compileAtEntryConfig binaryQuotientProgram binaryQuotientProgram
        (fun x => x) none state S := by
  exact compileAt_entry_step binaryQuotientProgram binaryQuotientProgram
    (fun x => x) none
    ((stackIndicesBelow_iff nStacks binaryQuotientProgram).1
      binaryQuotientProgram_stacks)
    state S

/-! ### Configuration-level transition -/

/-- The root transition of the quotient program, stated with the actual
TM2 configuration type. This removes the `stepAux` layer from the interface
used by later machine compositions. -/
theorem binaryQuotientTM2Program_root_transition
    (state : Option Bool) (S : Stacks) :
    Turing.TM2.step binaryQuotientTM2Program
      (quotientConfig binaryQuotientProgram
        (some (progNodeEntry binaryQuotientProgram)) state S) =
      some (compileAtEntryConfig binaryQuotientProgram
        binaryQuotientProgram (fun x => x) none state S) := by
  simp [Turing.TM2.step, quotientConfig,
    binaryQuotientTM2Program_entry_step]

/-- The same root transition through the `m` field of the packaged finite
machine. This is the interface to use when the quotient routine is embedded
as a subroutine in a larger finite TM2. -/
theorem binaryQuotientFinTM2_root_transition
    (state : Option Bool) (S : Stacks) :
    Turing.TM2.step binaryQuotientFinTM2.m
      (quotientConfig binaryQuotientProgram
        (some (progNodeEntry binaryQuotientProgram)) state S) =
      some (compileAtEntryConfig binaryQuotientProgram
        binaryQuotientProgram (fun x => x) none state S) := by
  change Turing.TM2.step binaryQuotientTM2Program
    (quotientConfig binaryQuotientProgram
      (some (progNodeEntry binaryQuotientProgram)) state S) =
    some (compileAtEntryConfig binaryQuotientProgram
      binaryQuotientProgram (fun x => x) none state S)
  exact binaryQuotientTM2Program_root_transition state S

end HighBandBinaryQuotientTM2Step
end ThreeTen
end DirichletDivisor
