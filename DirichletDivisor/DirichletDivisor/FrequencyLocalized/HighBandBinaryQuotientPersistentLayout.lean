module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientStripCost
public import DirichletDivisor.FrequencyLocalized.HighBandMinFacPersistentRestart

@[expose] public section

/-!
# Disjoint finite stack layout for quotient/restart composition

The quotient source program uses sixteen Boolean stacks. The persistent
minimum-factor controller already reserves four wrapper stacks, in addition
to all stacks of the embedded minFac machine. This module places those
resources in one disjoint finite index space: four persistent-controller
stacks plus sixteen quotient stacks.

This is a stack-layout/interface theorem, not yet a TM2 execution compiler.
It establishes that the complete quotient program's sixteen-stack state can
be represented in finite wrapper alphabets without aliasing the restart
controller's buffers or the embedded minFac stacks. The later compiler must
still implement the source instructions and prove its transition simulation.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientPersistentLayout

open HighBandBinaryQuotientProgram

/-- Auxiliary stack indices for the persistent factor controller together
with sixteen disjoint Boolean quotient stacks. -/
abbrev HighBandMinFacQuotientAuxIndex :=
  Sum (Bool × Bool) (Fin nStacks)

/-- Typed alphabets on the combined wrapper stack space. The four existing
persistent-controller alphabets are retained unchanged; each quotient stack
has Boolean alphabet. -/
abbrev HighBandMinFacQuotientAuxAlphabet (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientAuxIndex → Type
  | .inl (false, false) => Option (M.machine.tm.Γ M.machine.tm.k₀)
  | .inl (false, true) =>
      Option (Option (M.machine.tm.Γ M.machine.tm.k₁))
  | .inl (true, false) => Option (M.machine.tm.Γ M.machine.tm.k₀)
  | .inl (true, true) => Option (M.machine.tm.Γ M.machine.tm.k₀)
  | .inr _ => Bool

/-- The persistent minFac wrapper plus its quotient-stack reservation. -/
abbrev HighBandMinFacQuotientStackIndex (M : HighBandMinFacMachine) :=
  HighBandLiftStackIndex M (HighBandMinFacQuotientAuxIndex)

/-- Existing persistent-controller buffers, embedded in the enlarged
auxiliary index space. -/
def nextInputBuffer (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientStackIndex M :=
  Sum.inr (Sum.inl (false, false))

def factorAccumulator (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientStackIndex M :=
  Sum.inr (Sum.inl (false, true))

def persistentCofactor (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientStackIndex M :=
  Sum.inr (Sum.inl (true, false))

def persistentCopyScratch (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientStackIndex M :=
  Sum.inr (Sum.inl (true, true))

/-- The Boolean stack reserved for quotient-source stack i. -/
def quotientStack (M : HighBandMinFacMachine) (i : Fin nStacks) :
    HighBandMinFacQuotientStackIndex M :=
  Sum.inr (Sum.inr i)

/-- Every auxiliary alphabet in the enlarged layout is finite. -/
theorem highBandMinFacQuotientAux_finite
    (M : HighBandMinFacMachine) :
    ∀ i : HighBandMinFacQuotientAuxIndex,
      Finite (HighBandMinFacQuotientAuxAlphabet M i) := by
  letI : Fintype (M.machine.tm.Γ M.machine.tm.k₀) :=
    M.machine.tm.Γk₀Fin
  letI : Finite (M.machine.tm.Γ M.machine.tm.k₁) :=
    M.finiteAlphabets M.machine.tm.k₁
  intro i
  cases i with
  | inl w =>
      cases w with
      | mk a b =>
          cases a <;> cases b <;>
            simp [HighBandMinFacQuotientAuxAlphabet] <;> infer_instance
  | inr i =>
      infer_instance

/-- The enlarged lifted machine still has finite alphabets on every stack,
including all original minFac stacks. -/
theorem highBandMinFacQuotientLift_finite
    (M : HighBandMinFacMachine) :
    ∀ k : HighBandMinFacQuotientStackIndex M,
      Finite
        (highBandLiftAlphabet M HighBandMinFacQuotientAuxIndex
          (HighBandMinFacQuotientAuxAlphabet M) k) :=
  highBandLift_finiteAlphabets M HighBandMinFacQuotientAuxIndex
    (HighBandMinFacQuotientAuxAlphabet M)
    (highBandMinFacQuotientAux_finite M)

/-- Embed the source-program's sixteen Boolean stacks into the reserved
quotient portion of the persistent controller's lifted stack family. The
embedded minFac stacks and all four persistent-controller stacks start empty
in this isolated quotient phase. -/
def liftQuotientStacks (M : HighBandMinFacMachine)
    (S : Stacks) :
    ∀ k : HighBandMinFacQuotientStackIndex M,
      List
        (highBandLiftAlphabet M HighBandMinFacQuotientAuxIndex
          (HighBandMinFacQuotientAuxAlphabet M) k)
  | .inl _ => []
  | .inr (.inl _) => []
  | .inr (.inr i) => S i.val

@[simp] theorem liftQuotientStacks_quotient
    (M : HighBandMinFacMachine) (S : Stacks) (i : Fin nStacks) :
    liftQuotientStacks M S (quotientStack M i) = S i.val :=
  rfl

@[simp] theorem liftQuotientStacks_nextInput
    (M : HighBandMinFacMachine) (S : Stacks) :
    liftQuotientStacks M S (nextInputBuffer M) = [] :=
  rfl

@[simp] theorem liftQuotientStacks_factorAccumulator
    (M : HighBandMinFacMachine) (S : Stacks) :
    liftQuotientStacks M S (factorAccumulator M) = [] :=
  rfl

@[simp] theorem liftQuotientStacks_persistentCofactor
    (M : HighBandMinFacMachine) (S : Stacks) :
    liftQuotientStacks M S (persistentCofactor M) = [] :=
  rfl

@[simp] theorem liftQuotientStacks_persistentCopyScratch
    (M : HighBandMinFacMachine) (S : Stacks) :
    liftQuotientStacks M S (persistentCopyScratch M) = [] :=
  rfl

/-- Updating a reserved quotient stack commutes with embedding the
source-program stack family into the enlarged lifted stack family. This is
the state-update interface needed by a later instruction-by-instruction
TM2 simulation. -/
theorem liftQuotientStacks_update
    (M : HighBandMinFacMachine) (S : Stacks)
    (i : Fin nStacks) (xs : List Bool) :
    Function.update (liftQuotientStacks M S) (quotientStack M i) xs =
      liftQuotientStacks M (Function.update S i.val xs) := by
  funext k
  cases k with
  | inl k =>
      simp [liftQuotientStacks, quotientStack, Function.update_apply]
  | inr w =>
      cases w with
      | inl w =>
          simp [liftQuotientStacks, quotientStack, Function.update_apply]
      | inr j =>
          by_cases hj : j = i
          · subst j
            simp [liftQuotientStacks, quotientStack, Function.update_apply]
          · have hval : j.val ≠ i.val := by
              intro hv
              exact hj (Fin.ext hv)
            simp [liftQuotientStacks, quotientStack,
              Function.update_apply, hj, hval]

/-- The reserved quotient stacks are disjoint from every embedded stack of
the external minFac machine. -/
theorem quotientStack_ne_minFacStack
    (M : HighBandMinFacMachine) (i : Fin nStacks)
    (k : M.machine.tm.K) :
    quotientStack M i ≠ Sum.inl k := by
  intro h
  cases h

/-- Quotient stacks cannot alias any of the four persistent-controller
buffers. -/
theorem quotientStack_ne_nextInput
    (M : HighBandMinFacMachine) (i : Fin nStacks) :
    quotientStack M i ≠ nextInputBuffer M := by
  intro h
  cases h

theorem quotientStack_ne_factorAccumulator
    (M : HighBandMinFacMachine) (i : Fin nStacks) :
    quotientStack M i ≠ factorAccumulator M := by
  intro h
  cases h

theorem quotientStack_ne_persistentCofactor
    (M : HighBandMinFacMachine) (i : Fin nStacks) :
    quotientStack M i ≠ persistentCofactor M := by
  intro h
  cases h

theorem quotientStack_ne_persistentCopyScratch
    (M : HighBandMinFacMachine) (i : Fin nStacks) :
    quotientStack M i ≠ persistentCopyScratch M := by
  intro h
  cases h

/-- The sixteen reserved quotient stack indices are pairwise distinct. -/
theorem quotientStack_injective (M : HighBandMinFacMachine) :
    Function.Injective (quotientStack M) := by
  intro i j h
  change Sum.inr (Sum.inr i) = Sum.inr (Sum.inr j) at h
  injection h with h
  injection h with h
  exact h

/-- The complete quotient source program fits inside the reserved Fin 16
stack range. -/
theorem binaryQuotientProgram_stack_footprint :
    binaryQuotientProgram.StacksBelow nStacks = true :=
  binaryQuotientProgram_stacks

/-- Every natural-number stack index referenced by the quotient source
program has a corresponding reserved finite stack. -/
theorem binaryQuotientProgram_stack_index_reserved
    (M : HighBandMinFacMachine) (i : ℕ) (hi : i < nStacks) :
    quotientStack M ⟨i, hi⟩ =
      Sum.inr (Sum.inr ⟨i, hi⟩) :=
  rfl

end HighBandBinaryQuotientPersistentLayout
end ThreeTen
end DirichletDivisor
