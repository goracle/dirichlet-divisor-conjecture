module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2Step
public import DirichletDivisor.FrequencyLocalized.HighBandMinFacPersistentRestart

@[expose] public section

/-!
# Lift the quotient TM2 into the persistent minFac stack layout

The persistent controller already owns four auxiliary stacks and embeds the
fixed minFac machine. This file lifts each quotient instruction into the
disjoint sixteen-stack region reserved by HighBandBinaryQuotientPersistentLayout.
It also turns the quotient machine's halt into a goto to a wrapper return
label, so the quotient code can be called as a subroutine of one larger TM2.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2Lift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientPersistentLayout

/-- Wrapper labels: the four persistent-controller phases, nineteen finite
quotient setup/return/cleanup phases, and syntax-tree labels of the quotient
subroutine. -/
abbrev QuotientLiftLabel :=
  Sum (Bool × Bool) (Sum (Fin 19) (ProgNode binaryQuotientProgram))

/-- The wrapper phase which streams the persistent cofactor into the
MSB-first quotient dividend stack and creates its matching width markers. -/
def quotientPrepareDividendLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 0)

/-- Align the saved minimum factor to the dividend's fixed quotient width. -/
def quotientAlignDivisorLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 1)

/-- Restore width markers after divisor zero-padding has been counted. -/
def quotientRestoreWidthLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 2)

/-- Move the saved factor bits into the quotient's LSB-first divisor stack. -/
def quotientTransferDivisorLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 3)

/-- Inspect the first canonical quotient bit to detect q = 1. -/
def quotientPrepareNextInputLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 4)

/-- Stream the remaining quotient bits into the next-input buffer. -/
def quotientPrepareNextInputLoopLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 5)

/-- Rebuild the persistent cofactor in LSB-first order from the reversed buffer. -/
def quotientRestoreCofactorLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 6)

/-- Clear retained quotient workspace before the next minFac invocation. -/
def quotientClearDividendLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 7)

def quotientClearWidthLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 8)

def quotientClearDivisorLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 9)

def quotientClearRemainderLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 10)

def quotientClearSeenLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 11)

/-- Terminal cleanup after the quotient has been identified as exactly one. -/
def quotientTerminalClearDividendLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 12)

def quotientTerminalClearWidthLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 13)

def quotientTerminalClearDivisorLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 14)

def quotientTerminalClearRemainderLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 15)

def quotientTerminalClearSeenLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 16)

def quotientTerminalClearBufferLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 17)

def quotientTerminalClearNextInputLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 18)

/-- Embed a source quotient syntax-tree label into the enlarged wrapper
label type. -/
def quotientProgramNodeLabel (node : ProgNode binaryQuotientProgram) :
    QuotientLiftLabel :=
  Sum.inr (Sum.inr node)

/-- Wrapper-local state: either the persistent-controller scratch state or
the quotient routine's one-bit dispatch state. -/
abbrev QuotientLiftLocalState (M : HighBandMinFacMachine) :=
  Sum (HighBandMinFacPersistentLocalState M) (Option Bool)

/-- Complete label type after embedding the external minFac table. -/
abbrev QuotientLiftGlobalLabel (M : HighBandMinFacMachine) :=
  HighBandLiftLabel M QuotientLiftLabel

/-- Complete finite internal-state type after embedding minFac. -/
abbrev QuotientLiftGlobalState (M : HighBandMinFacMachine) :=
  HighBandLiftState M (QuotientLiftLocalState M)

/-- Complete stack alphabet for the embedded minFac, persistent buffers,
and the sixteen Boolean quotient stacks. -/
abbrev QuotientLiftGlobalAlphabet (M : HighBandMinFacMachine) :=
  highBandLiftAlphabet M HighBandMinFacQuotientAuxIndex
    (HighBandMinFacQuotientAuxAlphabet M)

/-- Embed a quotient-local state into the quotient side of the combined
wrapper-local state. -/
def quotientEmbedState (M : HighBandMinFacMachine) (s : Option Bool) :
    QuotientLiftGlobalState M :=
  Sum.inr (Sum.inr s)

/-- Project a combined state to the quotient-local component. The fallback
value is used only on states outside the quotient subroutine. -/
def quotientProjectState (M : HighBandMinFacMachine)
    (s : QuotientLiftGlobalState M) : Option Bool :=
  match s with
  | Sum.inl _ => none
  | Sum.inr (.inl _) => none
  | Sum.inr (.inr q) => q

/-- Return state after a quotient subroutine has halted. The persistent
controller's next phase overwrites this scratch state before reading it. -/
def quotientReturnState (M : HighBandMinFacMachine) :
    QuotientLiftGlobalState M := by
  let localState : HighBandMinFacPersistentLocalState M :=
    Sum.inl (none : Option (Option (M.machine.tm.Γ M.machine.tm.k₁)))
  exact Sum.inr (Sum.inl localState)

/-- Place a finite-family quotient stack configuration in the disjoint
quotient region of the enlarged minFac/persistent stack layout. -/
def quotientLiftStacks (M : HighBandMinFacMachine)
    (S : Fin nStacks → List Bool) :
    ∀ k : HighBandMinFacQuotientStackIndex M,
      List (QuotientLiftGlobalAlphabet M k)
  | .inl _ => []
  | .inr (.inl _) => []
  | .inr (.inr i) => S i

@[simp] theorem quotientLiftStacks_at_quotient
    (M : HighBandMinFacMachine) (S : Fin nStacks → List Bool)
    (i : Fin nStacks) :
    quotientLiftStacks M S (quotientStack M i) = S i :=
  rfl


/-- Every reserved quotient stack has exactly the Boolean alphabet expected
by the quotient compiler. -/
def quotientLiftStackAlphabet (M : HighBandMinFacMachine)
    (i : Fin nStacks) :
    QuotientLiftGlobalAlphabet M (quotientStack M i) = Bool :=
  rfl

/-- Updating any one quotient stack commutes with the disjoint-sum
embedding into the persistent wrapper's stack family. -/
theorem quotientLiftStacks_update
    (M : HighBandMinFacMachine) (S : Fin nStacks → List Bool)
    (i : Fin nStacks) (xs : List Bool) :
    Function.update (quotientLiftStacks M S) (quotientStack M i) xs =
      quotientLiftStacks M (Function.update S i xs) := by
  funext k
  cases k with
  | inl k =>
      simp [quotientLiftStacks, quotientStack, Function.update]
  | inr w =>
      cases w with
      | inl w =>
          simp [quotientLiftStacks, quotientStack, Function.update]
      | inr j =>
          by_cases hj : j = i
          · subst j
            simp [quotientLiftStacks, quotientStack, Function.update]
          · simp [quotientLiftStacks, quotientStack, Function.update, hj]

/-- Configuration embedding for the quotient subroutine. Nonterminal labels
and quotient state remain in the quotient summand. A source halt becomes
the designated wrapper return label and restores a persistent-local state. -/
def quotientLiftCfg (M : HighBandMinFacMachine)
    (returnLabel : QuotientLiftLabel)
    (c : Turing.TM2.Cfg QuotientGamma
      (ProgNode binaryQuotientProgram) (Option Bool)) :
    Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) where
  l := match c.l with
    | none => some (Sum.inr returnLabel)
    | some label => some (Sum.inr (quotientProgramNodeLabel label))
  var := match c.l with
    | none => quotientReturnState M
    | some _ => quotientEmbedState M c.var
  stk := quotientLiftStacks M c.stk

/-- Lift a quotient statement to the combined finite stack/state/label
space. Its halt leaf is changed into a return to the supplied wrapper label. -/
def liftQuotientStmt (M : HighBandMinFacMachine)
    (returnLabel : QuotientLiftLabel) :
    QuotientStmt (ProgNode binaryQuotientProgram) →
      Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)
  | .push k f q =>
      .push (quotientStack M k)
        (fun s =>
          cast (quotientLiftStackAlphabet M k).symm
            (f (quotientProjectState M s)))
        (liftQuotientStmt M returnLabel q)
  | .peek k f q =>
      .peek (quotientStack M k)
        (fun s head =>
          quotientEmbedState M
            (f (quotientProjectState M s)
              (cast (congrArg Option (quotientLiftStackAlphabet M k)) head)))
        (liftQuotientStmt M returnLabel q)
  | .pop k f q =>
      .pop (quotientStack M k)
        (fun s head =>
          quotientEmbedState M
            (f (quotientProjectState M s)
              (cast (congrArg Option (quotientLiftStackAlphabet M k)) head)))
        (liftQuotientStmt M returnLabel q)
  | .load f q =>
      .load (fun s => quotientEmbedState M (f (quotientProjectState M s)))
        (liftQuotientStmt M returnLabel q)
  | .branch f qt qf =>
      .branch (fun s => f (quotientProjectState M s))
        (liftQuotientStmt M returnLabel qt)
        (liftQuotientStmt M returnLabel qf)
  | .goto f =>
      .goto (fun s =>
        Sum.inr (quotientProgramNodeLabel (f (quotientProjectState M s))))
  | .halt =>
      .load (fun _ => quotientReturnState M)
        (.goto (fun _ => Sum.inr returnLabel))

/-- The lifted statement simulates exactly one source TM2 statement
transition. Stack pushes, peeks, pops, loads, branches, and gotos preserve
the quotient embedding; halt is redirected to the wrapper return port. -/
theorem liftQuotientStmt_stepAux
    (M : HighBandMinFacMachine)
    (returnLabel : QuotientLiftLabel)
    (q : QuotientStmt (ProgNode binaryQuotientProgram))
    (state : Option Bool) (S : Fin nStacks → List Bool) :
    Turing.TM2.stepAux
      (liftQuotientStmt M returnLabel q)
      (quotientEmbedState M state) (quotientLiftStacks M S) =
      quotientLiftCfg M returnLabel (Turing.TM2.stepAux q state S) := by
  induction q generalizing state S with
  | push k f q ih =>
      have hAlphabet := quotientLiftStackAlphabet M k
      cases hAlphabet
      simp only [liftQuotientStmt.eq_1, Turing.TM2.stepAux.eq_1]
      change Turing.TM2.stepAux
          (liftQuotientStmt M returnLabel q)
          (quotientEmbedState M state)
          (Function.update (quotientLiftStacks M S) (quotientStack M k)
            (f state :: S k)) =
        quotientLiftCfg M returnLabel
          (Turing.TM2.stepAux q state
            (Function.update S k (f state :: S k)))
      have hstacks := quotientLiftStacks_update
        M S k (f state :: S k)
      have hstep := congrArg
        (Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
          (quotientEmbedState M state)) hstacks
      calc
        Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
            (quotientEmbedState M state)
            (Function.update (quotientLiftStacks M S)
              (quotientStack M k) (f state :: S k)) =
          Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
            (quotientEmbedState M state)
            (quotientLiftStacks M (Function.update S k (f state :: S k))) :=
              hstep
        _ = quotientLiftCfg M returnLabel
            (Turing.TM2.stepAux q state
              (Function.update S k (f state :: S k))) :=
                ih state (Function.update S k (f state :: S k))
  | peek k f q ih =>
      simp only [liftQuotientStmt.eq_2, Turing.TM2.stepAux.eq_2]
      have hhead :
          (quotientLiftStacks M S (quotientStack M k)).head? =
            (S k).head? := by
        rfl
      rw [hhead]
      exact ih (f state (S k).head?) S
  | pop k f q ih =>
      simp only [liftQuotientStmt.eq_3, Turing.TM2.stepAux.eq_3]
      have hhead :
          (quotientLiftStacks M S (quotientStack M k)).head? =
            (S k).head? := by
        rfl
      have htail :
          (quotientLiftStacks M S (quotientStack M k)).tail =
            (S k).tail := by
        rfl
      rw [hhead, htail]
      have hstacks := quotientLiftStacks_update M S k (S k).tail
      have hstep := congrArg
        (Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
          (quotientEmbedState M (f state (S k).head?))) hstacks
      calc
        Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
            (quotientEmbedState M (f state (S k).head?))
            (Function.update (quotientLiftStacks M S)
              (quotientStack M k) (S k).tail) =
          Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
            (quotientEmbedState M (f state (S k).head?))
            (quotientLiftStacks M (Function.update S k (S k).tail)) :=
              hstep
        _ = quotientLiftCfg M returnLabel
            (Turing.TM2.stepAux q (f state (S k).head?)
              (Function.update S k (S k).tail)) :=
                ih (f state (S k).head?)
                  (Function.update S k (S k).tail)
  | load f q ih =>
      simp only [liftQuotientStmt.eq_4, Turing.TM2.stepAux.eq_4]
      exact ih (f state) S
  | branch f qt qf iht ihf =>
      simp only [liftQuotientStmt.eq_5, Turing.TM2.stepAux.eq_5,
        quotientProjectState, quotientEmbedState]
      cases hf : f state
      · exact ihf state S
      · exact iht state S
  | goto f =>
      simp [liftQuotientStmt, Turing.TM2.stepAux,
        quotientLiftCfg, quotientEmbedState, quotientProjectState]
  | halt =>
      simp [liftQuotientStmt, Turing.TM2.stepAux,
        quotientLiftCfg, quotientReturnState]

end HighBandBinaryQuotientTM2Lift
end ThreeTen
end DirichletDivisor
