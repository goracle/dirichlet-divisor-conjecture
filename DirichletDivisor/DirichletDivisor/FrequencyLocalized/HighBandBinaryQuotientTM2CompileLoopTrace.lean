module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2CompileContext

@[expose] public section

/-!
# Loop-trace composition for the compiled quotient TM2

A compiled loop consumes one controller bit, runs the corresponding body,
and expects that body to return to the loop label. The source WF predicate
ensures that the body leaves the remaining controller word unchanged.
This module packages that composition independently of the recursive
body-trace theorem.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2CompileLoopTrace

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2CompileContext
open HighBandBinaryQuotientTM2SourceInvariant

/-- A single deterministic TM2 step gives a reflexive-transitive
reachability witness. -/
theorem quotient_reaches_of_step
    {c d : Turing.TM2.Cfg QuotientGamma
      (ProgNode binaryQuotientProgram) (Option Bool)}
    (h : Turing.TM2.step binaryQuotientTM2Program c = some d) :
    Turing.TM2.Reaches binaryQuotientTM2Program c d := by
  change Relation.ReflTransGen
    (fun a b => b ∈ Turing.TM2.step binaryQuotientTM2Program a) c d
  exact Relation.ReflTransGen.head (by simp [h])
    Relation.ReflTransGen.refl

/-- Compose the two selected body traces with the loop controller. The
body-trace hypotheses are exactly the recursive obligations for the true
and false subtrees; this theorem handles the finite controller word and its
preservation across every body execution. -/
theorem compileLoop_reaches_of_body_traces
    {k : ℕ} {pt pf : Prog}
    {h : StackIndicesBelow nStacks (.loop k pt pf)}
    {embed : ProgNode (.loop k pt pf) → ProgNode binaryQuotientProgram}
    {exit : Option (ProgNode binaryQuotientProgram)}
    (ctx : QuotientCompileContext (.loop k pt pf) h embed exit)
    (hWF : Prog.WF (.loop k pt pf) = true)
    (hTrue :
      ∀ S : Stacks, ∃ state',
        Turing.TM2.Reaches binaryQuotientTM2Program
          (quotientConfig binaryQuotientProgram
            (some (embed (Sum.inr (Sum.inl (progNodeEntry pt)))))
            (some true) S)
          (quotientConfig binaryQuotientProgram
            (some (embed (Sum.inl ())))
            state' (Prog.exec pt S)))
    (hFalse :
      ∀ S : Stacks, ∃ state',
        Turing.TM2.Reaches binaryQuotientTM2Program
          (quotientConfig binaryQuotientProgram
            (some (embed (Sum.inr (Sum.inr (progNodeEntry pf)))))
            (some false) S)
          (quotientConfig binaryQuotientProgram
            (some (embed (Sum.inl ())))
            state' (Prog.exec pf S)))
    (state : Option Bool) (S : Stacks) :
    ∃ state',
      Turing.TM2.Reaches binaryQuotientTM2Program
        (quotientConfig binaryQuotientProgram
          (some (embed (progNodeEntry (.loop k pt pf)))) state S)
        (quotientConfig binaryQuotientProgram exit state'
          (Prog.loopExec k
            (fun bit T => if bit then Prog.exec pt T else Prog.exec pf T)
            (S k) S)) := by
  rcases loop_wf_bodies_do_not_use k pt pf hWF with ⟨hUseTrue, hUseFalse⟩
  have hTrueUnused (T : Stacks) :
      Prog.exec pt T k = T k :=
    exec_stack_eq_of_not_uses pt k T hUseTrue
  have hFalseUnused (T : Stacks) :
      Prog.exec pf T k = T k :=
    exec_stack_eq_of_not_uses pf k T hUseFalse
  have hLoop :
      ∀ (bits : List Bool) (T : Stacks) (v : Option Bool),
        T k = bits →
        ∃ v',
          Turing.TM2.Reaches binaryQuotientTM2Program
            (quotientConfig binaryQuotientProgram
              (some (embed (progNodeEntry (.loop k pt pf)))) v T)
            (quotientConfig binaryQuotientProgram exit v'
              (Prog.loopExec k
                (fun bit U =>
                  if bit then Prog.exec pt U else Prog.exec pf U)
                bits T)) := by
    intro bits
    induction bits with
    | nil =>
        intro T v hT
        have hUpdate : Function.update T k [] = T := by
          funext i
          by_cases hi : i = k
          · subst i
            simp [hT]
          · simp [Function.update_of_ne hi]
        have hStep0 :=
          binaryQuotientTM2Program_context_step ctx v T
        have hStep :
            Turing.TM2.step binaryQuotientTM2Program
              (quotientConfig binaryQuotientProgram
                (some (embed (progNodeEntry (.loop k pt pf)))) v T) =
              some (quotientConfig binaryQuotientProgram exit none T) := by
          rw [hStep0]
          simp [compileAtEntryConfig, hT, hUpdate, quotientConfig]
        exact ⟨none, quotient_reaches_of_step hStep⟩
    | cons bit bits ih =>
        intro T v hT
        let T₁ : Stacks := Function.update T k bits
        have hStep0 :=
          binaryQuotientTM2Program_context_step ctx v T
        cases bit with
        | false =>
            have hStep :
                Turing.TM2.step binaryQuotientTM2Program
                  (quotientConfig binaryQuotientProgram
                    (some (embed (progNodeEntry (.loop k pt pf)))) v T) =
                  some (quotientConfig binaryQuotientProgram
                    (some (embed (Sum.inr (Sum.inr (progNodeEntry pf)))))
                    (some false) T₁) := by
              rw [hStep0]
              simp [compileAtEntryConfig, hT, T₁, quotientConfig,
                quotientStackView_update]
            have hHead := quotient_reaches_of_step hStep
            obtain ⟨v₁, hBody⟩ := hFalse T₁
            have hController : (Prog.exec pf T₁) k = bits := by
              rw [hFalseUnused T₁]
              simp [T₁]
            obtain ⟨v₂, hTail⟩ := ih (Prog.exec pf T₁) v₁ hController
            refine ⟨v₂, ?_⟩
            have hEq :
                Prog.loopExec k
                    (fun b U =>
                      if b then Prog.exec pt U else Prog.exec pf U)
                    (false :: bits) T =
                  Prog.loopExec k
                    (fun b U =>
                      if b then Prog.exec pt U else Prog.exec pf U)
                    bits (Prog.exec pf T₁) := by
              rfl
            rw [hEq]
            exact hHead.trans (hBody.trans hTail)
        | true =>
            have hStep :
                Turing.TM2.step binaryQuotientTM2Program
                  (quotientConfig binaryQuotientProgram
                    (some (embed (progNodeEntry (.loop k pt pf)))) v T) =
                  some (quotientConfig binaryQuotientProgram
                    (some (embed (Sum.inr (Sum.inl (progNodeEntry pt)))))
                    (some true) T₁) := by
              rw [hStep0]
              simp [compileAtEntryConfig, hT, T₁, quotientConfig,
                quotientStackView_update]
            have hHead := quotient_reaches_of_step hStep
            obtain ⟨v₁, hBody⟩ := hTrue T₁
            have hController : (Prog.exec pt T₁) k = bits := by
              rw [hTrueUnused T₁]
              simp [T₁]
            obtain ⟨v₂, hTail⟩ := ih (Prog.exec pt T₁) v₁ hController
            refine ⟨v₂, ?_⟩
            have hEq :
                Prog.loopExec k
                    (fun b U =>
                      if b then Prog.exec pt U else Prog.exec pf U)
                    (true :: bits) T =
                  Prog.loopExec k
                    (fun b U =>
                      if b then Prog.exec pt U else Prog.exec pf U)
                    bits (Prog.exec pt T₁) := by
              rfl
            rw [hEq]
            exact hHead.trans (hBody.trans hTail)
  exact hLoop (S k) S state rfl

end HighBandBinaryQuotientTM2CompileLoopTrace
end ThreeTen
end DirichletDivisor
