module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2CompileTrace
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerLift

@[expose] public section

/-!
# Lift the complete quotient trace into the combined minFac controller

The compiler trace is first proved in the standalone quotient TM2.  This
module transports every edge of that trace through the disjoint-stack
embedding used by the combined minFac/quotient table.  In particular, the
source halt configuration is sent to the wrapper's division-return port.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2LiftTrace

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2CompileTrace

/-- Every standalone quotient transition is a transition of the combined
table after embedding its stacks, state, and labels.  The quotient table entry
in the wrapper is definitionally the corresponding lifted statement. -/
theorem quotientLift_step_mem
    (M : HighBandMinFacMachine)
    {c d : Turing.TM2.Cfg QuotientGamma
      (ProgNode binaryQuotientProgram) (Option Bool)}
    (h : d ∈ Turing.TM2.step binaryQuotientTM2Program c) :
    quotientLiftCfg M quotientControllerDivisionReturnLabel d ∈
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        (quotientLiftCfg M quotientControllerDivisionReturnLabel c) := by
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
      simp [Turing.TM2.step, quotientLiftCfg, quotientProgramNodeLabel,
        highBandMinFacQuotientProgram_quotient, liftQuotientStmt_stepAux]

/-- Reflexive-transitive quotient execution is preserved by the embedding
into the combined minFac/quotient table. -/
theorem quotientLift_reaches
    (M : HighBandMinFacMachine)
    {c d : Turing.TM2.Cfg QuotientGamma
      (ProgNode binaryQuotientProgram) (Option Bool)}
    (h : Turing.TM2.Reaches binaryQuotientTM2Program c d) :
    Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
      (quotientLiftCfg M quotientControllerDivisionReturnLabel c)
      (quotientLiftCfg M quotientControllerDivisionReturnLabel d) := by
  change Relation.ReflTransGen
    (fun a b => b ∈ Turing.TM2.step binaryQuotientTM2Program a) c d at h
  change Relation.ReflTransGen
    (fun a b => b ∈ Turing.TM2.step (highBandMinFacQuotientProgram M) a)
    (quotientLiftCfg M quotientControllerDivisionReturnLabel c)
    (quotientLiftCfg M quotientControllerDivisionReturnLabel d)
  induction h with
  | refl =>
      exact Relation.ReflTransGen.refl
  | tail hprefix hstep ih =>
      exact Relation.ReflTransGen.tail ih (quotientLift_step_mem M hstep)

/-- The entire compiled binary-quotient routine reaches its source-execution
result inside the combined finite TM2 table.  A source halt is represented
by the designated wrapper return label, ready for the controller's
post-division dispatch. -/
theorem binaryQuotientTM2Program_reaches_in_wrapper
    (M : HighBandMinFacMachine)
    (state : Option Bool) (S : Stacks) :
    ∃ state',
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (quotientLiftCfg M quotientControllerDivisionReturnLabel
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state S))
        (quotientLiftCfg M quotientControllerDivisionReturnLabel
          (quotientConfig binaryQuotientProgram none state'
            (Prog.exec binaryQuotientProgram S))) := by
  obtain ⟨state', htrace⟩ :=
    binaryQuotientTM2Program_reaches state S
  exact ⟨state', quotientLift_reaches M htrace⟩

end HighBandBinaryQuotientTM2LiftTrace
end ThreeTen
end DirichletDivisor
