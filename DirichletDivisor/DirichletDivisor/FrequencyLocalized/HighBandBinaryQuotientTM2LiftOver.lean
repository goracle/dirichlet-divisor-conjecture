module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2Lift

@[expose] public section

/-!
# Quotient-subroutine lifting over preserved wrapper stacks

The basic quotient lift uses empty minFac/controller stacks, which is useful
for an isolated quotient run.  A real factorization round must instead retain
the factor accumulator, persistent cofactor, and all other wrapper stacks.
This file lifts quotient configurations over an arbitrary fixed base stack
family and proves that every quotient instruction preserves that base.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2LiftOver

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2Step

/-- A complete stack family in the combined minFac/controller/quotient
alphabet. -/
abbrev WrapperStacks (M : HighBandMinFacMachine) :=
  ∀ k : HighBandMinFacQuotientStackIndex M,
    List (QuotientLiftGlobalAlphabet M k)

/-- Install a finite quotient stack family into the reserved quotient
region, while retaining every minFac and persistent-controller stack from
the supplied base family. -/
def quotientLiftStacksOver
    (M : HighBandMinFacMachine) (base : WrapperStacks M)
    (S : Fin nStacks → List Bool) : WrapperStacks M
  | .inl k => base (.inl k)
  | .inr (.inl phase) => base (.inr (.inl phase))
  | .inr (.inr i) => S i

@[simp] theorem quotientLiftStacksOver_at_quotient
    (M : HighBandMinFacMachine) (base : WrapperStacks M)
    (S : Fin nStacks → List Bool) (i : Fin nStacks) :
    quotientLiftStacksOver M base S (quotientStack M i) = S i :=
  rfl

@[simp] theorem quotientLiftStacksOver_at_base_minFac
    (M : HighBandMinFacMachine) (base : WrapperStacks M)
    (S : Fin nStacks → List Bool) (k : M.machine.tm.K) :
    quotientLiftStacksOver M base S (.inl k) = base (.inl k) :=
  rfl

@[simp] theorem quotientLiftStacksOver_at_base_controller
    (M : HighBandMinFacMachine) (base : WrapperStacks M)
    (S : Fin nStacks → List Bool) (phase : Bool × Bool) :
    quotientLiftStacksOver M base S (.inr (.inl phase)) =
      base (.inr (.inl phase)) :=
  rfl

/-- Updating a quotient stack commutes with installing the quotient family
over an arbitrary wrapper base. -/
theorem quotientLiftStacksOver_update
    (M : HighBandMinFacMachine) (base : WrapperStacks M)
    (S : Fin nStacks → List Bool) (i : Fin nStacks) (xs : List Bool) :
    Function.update (quotientLiftStacksOver M base S)
      (quotientStack M i) xs =
      quotientLiftStacksOver M base (Function.update S i xs) := by
  funext k
  cases k with
  | inl k =>
      simp [quotientLiftStacksOver, quotientStack, Function.update]
  | inr w =>
      cases w with
      | inl phase =>
          simp [quotientLiftStacksOver, quotientStack, Function.update]
      | inr j =>
          by_cases hj : j = i
          · subst j
            simp [quotientLiftStacksOver, quotientStack, Function.update]
          · simp [quotientLiftStacksOver, quotientStack, Function.update, hj]

/-- A quotient configuration embedded over a wrapper base. Source halt is
redirected to the wrapper return port; all non-quotient stacks retain their
base contents. -/
def quotientLiftCfgOver
    (M : HighBandMinFacMachine) (returnLabel : QuotientLiftLabel)
    (base : WrapperStacks M)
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
  stk := quotientLiftStacksOver M base c.stk

/-- One source quotient statement step is simulated over an arbitrary
preserved wrapper stack family. The theorem is structural in the statement
and covers pushes, peeks, pops, loads, branches, gotos, and halt. -/
theorem liftQuotientStmt_stepAux_over
    (M : HighBandMinFacMachine)
    (returnLabel : QuotientLiftLabel)
    (base : WrapperStacks M)
    (q : QuotientStmt (ProgNode binaryQuotientProgram))
    (state : Option Bool) (S : Fin nStacks → List Bool) :
    Turing.TM2.stepAux
      (liftQuotientStmt M returnLabel q)
      (quotientEmbedState M state)
      (quotientLiftStacksOver M base S) =
      quotientLiftCfgOver M returnLabel base
        (Turing.TM2.stepAux q state S) := by
  induction q generalizing state S with
  | push k f q ih =>
      have hAlphabet := quotientLiftStackAlphabet M k
      cases hAlphabet
      simp only [liftQuotientStmt.eq_1, Turing.TM2.stepAux.eq_1]
      change Turing.TM2.stepAux
          (liftQuotientStmt M returnLabel q)
          (quotientEmbedState M state)
          (Function.update (quotientLiftStacksOver M base S)
            (quotientStack M k) (f state :: S k)) =
        quotientLiftCfgOver M returnLabel base
          (Turing.TM2.stepAux q state
            (Function.update S k (f state :: S k)))
      have hstacks := quotientLiftStacksOver_update
        M base S k (f state :: S k)
      have hstep := congrArg
        (Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
          (quotientEmbedState M state)) hstacks
      calc
        Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
            (quotientEmbedState M state)
            (Function.update (quotientLiftStacksOver M base S)
              (quotientStack M k) (f state :: S k)) =
          Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
            (quotientEmbedState M state)
            (quotientLiftStacksOver M base
              (Function.update S k (f state :: S k))) :=
                hstep
        _ = quotientLiftCfgOver M returnLabel base
            (Turing.TM2.stepAux q state
              (Function.update S k (f state :: S k))) :=
                ih state (Function.update S k (f state :: S k))
  | peek k f q ih =>
      simp only [liftQuotientStmt.eq_2, Turing.TM2.stepAux.eq_2]
      have hhead :
          (quotientLiftStacksOver M base S (quotientStack M k)).head? =
            (S k).head? := by
        rfl
      rw [hhead]
      exact ih (f state (S k).head?) S
  | pop k f q ih =>
      simp only [liftQuotientStmt.eq_3, Turing.TM2.stepAux.eq_3]
      have hhead :
          (quotientLiftStacksOver M base S (quotientStack M k)).head? =
            (S k).head? := by
        rfl
      have htail :
          (quotientLiftStacksOver M base S (quotientStack M k)).tail =
            (S k).tail := by
        rfl
      rw [hhead, htail]
      have hstacks := quotientLiftStacksOver_update
        M base S k (S k).tail
      have hstep := congrArg
        (Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
          (quotientEmbedState M (f state (S k).head?))) hstacks
      calc
        Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
            (quotientEmbedState M (f state (S k).head?))
            (Function.update (quotientLiftStacksOver M base S)
              (quotientStack M k) (S k).tail) =
          Turing.TM2.stepAux (liftQuotientStmt M returnLabel q)
            (quotientEmbedState M (f state (S k).head?))
            (quotientLiftStacksOver M base
              (Function.update S k (S k).tail)) :=
                hstep
        _ = quotientLiftCfgOver M returnLabel base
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
        quotientLiftCfgOver, quotientEmbedState, quotientProjectState]
  | halt =>
      simp [liftQuotientStmt, Turing.TM2.stepAux,
        quotientLiftCfgOver, quotientReturnState]

end HighBandBinaryQuotientTM2LiftOver
end ThreeTen
end DirichletDivisor
