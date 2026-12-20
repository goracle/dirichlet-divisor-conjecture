module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2CompileTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2LiftTraceOver

@[expose] public section

/-!
# Timed quotient execution over live wrapper stacks

The untimed lifting theorem already embeds every source-quotient transition
into the single combined minFac/quotient table while preserving all
non-quotient stacks.  This module lifts the *actual EvalsTo witness* through
that embedding and retains its exact step count.

The result is deliberately stated for an arbitrary live wrapper base.  In
particular, the persistent cofactor, factor accumulator, and every embedded
minFac stack are unchanged by the quotient subroutine.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2CompileTimeLift

open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2LiftTraceOver
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2CompileTime

/-- Iterating the combined transition function for the same number of steps
as a standalone quotient execution produces the embedded endpoint. -/
theorem quotientLift_iterate_over
    (M : HighBandMinFacMachine) (base : WrapperStacks M) :
    ∀ n (c₀ c₁ : Turing.TM2.Cfg QuotientGamma
      (ProgNode binaryQuotientProgram) (Option Bool)),
      (fun c => c.bind (Turing.TM2.step binaryQuotientTM2Program))^[n]
          (some c₀) = some c₁ →
      (fun c => c.bind
        (Turing.TM2.step (highBandMinFacQuotientProgram M)))^[n]
          (some (quotientLiftCfgOver M
            quotientControllerDivisionReturnLabel base c₀)) =
        some (quotientLiftCfgOver M
          quotientControllerDivisionReturnLabel base c₁) := by
  let lift := quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
  let oldNext :
      Option (Turing.TM2.Cfg QuotientGamma
        (ProgNode binaryQuotientProgram) (Option Bool)) →
        Option (Turing.TM2.Cfg QuotientGamma
          (ProgNode binaryQuotientProgram) (Option Bool)) :=
    fun c => c.bind (Turing.TM2.step binaryQuotientTM2Program)
  let newNext :
      Option (Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) →
        Option (Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) :=
    fun c => c.bind (Turing.TM2.step (highBandMinFacQuotientProgram M))
  intro n
  induction n with
  | zero =>
      intro c₀ c₁ h
      simp only [Function.iterate_zero_apply] at h ⊢
      cases Option.some.inj h
      rfl
  | succ n ih =>
      intro c₀ c₁ h
      change oldNext^[Nat.succ n] (some c₀) = some c₁ at h
      change newNext^[Nat.succ n] (some (lift c₀)) = some (lift c₁)
      rw [Function.iterate_succ_apply'] at h ⊢
      have hh : Option.bind (oldNext^[n] (some c₀))
          (Turing.TM2.step binaryQuotientTM2Program) = some c₁ := h
      obtain ⟨o, hmid⟩ : ∃ o, oldNext^[n] (some c₀) = o := ⟨_, rfl⟩
      rw [hmid] at hh
      cases o with
      | none =>
          exact absurd hh (by simp)
      | some cmid =>
          have hOldStep :
              Turing.TM2.step binaryQuotientTM2Program cmid = some c₁ := hh
          have hprefix : newNext^[n] (some (lift c₀)) = some (lift cmid) :=
            ih c₀ cmid hmid
          have hLiftStep :
              Turing.TM2.step (highBandMinFacQuotientProgram M)
                (lift cmid) = some (lift c₁) := by
            have hmem : lift c₁ ∈
                Turing.TM2.step (highBandMinFacQuotientProgram M)
                  (lift cmid) := by
              apply quotientLift_step_mem_over M base
              first
                | exact hOldStep
                | (rw [Option.mem_def]; exact hOldStep)
                | simpa using hOldStep
            simpa using hmem
          simpa [newNext, hLiftStep] using congrArg
            (fun z => z.bind
              (Turing.TM2.step (highBandMinFacQuotientProgram M)))
            hprefix

/-- Lift any exact standalone quotient transition-count witness to the
combined table.  The number of TM2 transitions is preserved *exactly*. -/
noncomputable def quotientLift_evalsTo_over
    (M : HighBandMinFacMachine) (base : WrapperStacks M)
    {c d : Turing.TM2.Cfg QuotientGamma
      (ProgNode binaryQuotientProgram) (Option Bool)}
    (hRun : StateTransition.EvalsTo
      (Turing.TM2.step binaryQuotientTM2Program) c (some d)) :
    StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base c)
      (some (quotientLiftCfgOver M
        quotientControllerDivisionReturnLabel base d)) := by
  refine ⟨hRun.steps, ?_⟩
  change (fun c => c.bind
      (Turing.TM2.step (highBandMinFacQuotientProgram M)))^[hRun.steps]
      (some (quotientLiftCfgOver M
        quotientControllerDivisionReturnLabel base c)) =
    some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base d)
  exact quotientLift_iterate_over M base hRun.steps c d hRun.evals_in_steps

/-- The compiled quotient subroutine, when run over arbitrary live wrapper
stacks, has an exact TM2 time witness equal to its source compiler cost. -/
theorem binaryQuotientTM2Program_evalsTo_in_wrapper_over
    (M : HighBandMinFacMachine) (base : WrapperStacks M)
    (state : Option Bool) (S : Stacks) :
    ∃ state', ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
        (quotientConfig binaryQuotientProgram
          (some (progNodeEntry binaryQuotientProgram)) state S))
      (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
        (quotientConfig binaryQuotientProgram none state'
          (Prog.exec binaryQuotientProgram S)))),
      hRun.steps = compiledCost binaryQuotientProgram S := by
  obtain ⟨state', hRun, hSteps⟩ :=
    binaryQuotientTM2Program_evalsTo state S
  exact ⟨state', quotientLift_evalsTo_over M base hRun, hSteps⟩

end HighBandBinaryQuotientTM2CompileTimeLift
end ThreeTen
end DirichletDivisor
