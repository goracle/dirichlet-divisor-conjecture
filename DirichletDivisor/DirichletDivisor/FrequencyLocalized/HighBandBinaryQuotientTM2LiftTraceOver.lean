module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2LiftOver
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerLift
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2CompileTrace

@[expose] public section

/-!
# Multi-step quotient execution over persistent wrapper stacks

This module lifts the complete compiled quotient execution into the combined
minFac/controller table without clearing the factor accumulator, persistent
cofactor, or any other non-quotient stack.  The sixteen quotient stacks are
replaced by the source execution state; all other stacks are inherited from
an arbitrary base configuration.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2LiftTraceOver

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2CompileTrace
open HighBandBinaryQuotientTM2LiftOver

/-- Every standalone quotient transition is a transition of the combined
table when embedded over an arbitrary preserved wrapper stack family. -/
theorem quotientLift_step_mem_over
    (M : HighBandMinFacMachine) (base : WrapperStacks M)
    {c d : Turing.TM2.Cfg QuotientGamma
      (ProgNode binaryQuotientProgram) (Option Bool)}
    (h : d ∈ Turing.TM2.step binaryQuotientTM2Program c) :
    quotientLiftCfgOver M quotientControllerDivisionReturnLabel base d ∈
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base c) := by
  rcases c with ⟨label, state, S⟩
  cases label with
  | none =>
      simp [Turing.TM2.step] at h
  | some node =>
      have hd : d =
          Turing.TM2.stepAux (binaryQuotientTM2Program node) state S := by
        have h' := h
        simp only [Turing.TM2.step, Option.mem_def, Option.some.injEq] at h'
        exact h'.symm
      subst d
      simp [Turing.TM2.step, quotientLiftCfgOver,
        quotientProgramNodeLabel, highBandMinFacQuotientProgram_quotient,
        liftQuotientStmt_stepAux_over]

/-- Reflexive-transitive quotient execution is preserved by the
base-preserving embedding into the combined minFac/quotient table. -/
theorem quotientLift_reaches_over
    (M : HighBandMinFacMachine) (base : WrapperStacks M)
    {c d : Turing.TM2.Cfg QuotientGamma
      (ProgNode binaryQuotientProgram) (Option Bool)}
    (h : Turing.TM2.Reaches binaryQuotientTM2Program c d) :
    Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
      (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base c)
      (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base d) := by
  change Relation.ReflTransGen
    (fun a b => b ∈ Turing.TM2.step binaryQuotientTM2Program a) c d at h
  change Relation.ReflTransGen
    (fun a b => b ∈ Turing.TM2.step (highBandMinFacQuotientProgram M) a)
    (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base c)
    (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base d)
  induction h with
  | refl =>
      exact Relation.ReflTransGen.refl
  | tail hprefix hstep ih =>
      exact Relation.ReflTransGen.tail ih
        (quotientLift_step_mem_over M base hstep)

/-- The complete compiled quotient source program reaches its execution
result inside the combined table while preserving the supplied base stacks.
The source halt transfers to the wrapper's division-return port. -/
theorem binaryQuotientTM2Program_reaches_in_wrapper_over
    (M : HighBandMinFacMachine) (base : WrapperStacks M)
    (state : Option Bool) (S : Stacks) :
    ∃ state',
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state S))
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram none state'
            (Prog.exec binaryQuotientProgram S))) := by
  obtain ⟨state', htrace⟩ :=
    binaryQuotientTM2Program_reaches state S
  exact ⟨state', quotientLift_reaches_over M base htrace⟩

end HighBandBinaryQuotientTM2LiftTraceOver
end ThreeTen
end DirichletDivisor
